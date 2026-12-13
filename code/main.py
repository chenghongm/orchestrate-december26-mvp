"""CLI and programmatic entry point for the Orchestrate MVP."""
import argparse
import csv
import json
import logging
import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

from agent import Planner
from checkpoint import EXTRACTION_FILES, PLANNER_FILES, Checkpoint, ResponseCache, fingerprint
from evidence import Evidence, digest
from local_env import load_local_env
from evaluation.main import Evaluation, report
from logging_config import configure_logging, display_path
from models import Model, interpret
from node_trace import NodeTrace

FIELDS = ("case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale")


LOGGER = logging.getLogger(__name__)
PROGRESS_INTERVAL_SECONDS = 15
RUN_SUMMARY = {"run_summary": True}
DEFAULT_BATCH_SIZE = 50
DEFAULT_CASE_RETRIES = 1
CHECKPOINT_DIR = ".checkpoint"
# Call-level usage across every run in an evaluation directory; --fresh does not clear it.
LEDGER_NAME = "usage_ledger.jsonl"


def rate(numerator, denominator):
    return f"{100 * numerator / denominator:.1f}%" if denominator else "N/A"


# Known API hosts and the provider that operates them. Another host is reported generically,
# without its address, so that private gateway URLs stay out of the submission.
PROVIDERS = {
    "api.openai.com": "OpenAI", "openrouter.ai": "OpenRouter", "api.anthropic.com": "Anthropic",
    "generativelanguage.googleapis.com": "Google", "api.deepseek.com": "DeepSeek",
    "api.mistral.ai": "Mistral AI", "api.groq.com": "Groq", "api.together.xyz": "Together AI",
    "api.fireworks.ai": "Fireworks AI", "localhost": "Local server", "127.0.0.1": "Local server",
}


def provider_name(base_url):
    host = (urlparse(base_url).hostname or "").lower()
    if host in PROVIDERS:
        return PROVIDERS[host]
    if host.endswith(".openai.azure.com"):
        return "Azure OpenAI"
    return "OpenAI-compatible endpoint (custom host)"


def price(name):
    value = os.getenv(name)
    try:
        return float(value) if value and value.strip() else None
    except ValueError:
        raise ValueError(f"{name} must be a number of USD per million tokens.") from None


def add_usage(total, usage):
    for key in ("calls", "input_tokens", "output_tokens"):
        total[key] += (usage or {}).get(key, 0) or 0
    return total


def reused_usage(saved, traces, extraction_usage):
    """Recorded model usage of results reused from the checkpoint rather than produced by this process."""
    total = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "results": 0, "unrecorded": 0}
    interpretations = set()
    for trace in traces:
        if trace.get("case_id") not in saved:
            continue
        total["results"] += 1
        usage = trace.get("model_usage")
        if not usage:
            total["unrecorded"] += 1
            continue
        add_usage(total, usage.get("plan"))
        shared = usage.get("interpretation") or {}
        if shared.get("id") and shared["id"] not in interpretations:
            interpretations.add(shared["id"])
            add_usage(total, shared)
    add_usage(total, extraction_usage)
    total["results"] += extraction_usage.get("results", 0)
    total["unrecorded"] += extraction_usage.get("unrecorded", 0)
    return total


def ledger_totals(ledger):
    """All calls recorded in the ledger: completed and failed, from every run, including discarded work."""
    totals = {"calls": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0, "runs": set(), "since": None}
    if ledger is None or not ledger.is_file():
        return None
    with ledger.open(encoding="utf-8") as file:
        for line in file:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            totals["runs"].add(entry.get("run"))
            totals["since"] = min(filter(None, (totals["since"], entry.get("timestamp_utc"))), default=None)
            if entry.get("failed"):
                totals["failed"] += 1
                continue
            totals["calls"] += 1
            totals["input_tokens"] += entry.get("input_tokens", 0) or 0
            totals["output_tokens"] += entry.get("output_tokens", 0) or 0
    return totals


def stage_totals(ledger, run_id):
    """This run's ledger lines grouped by the stage label each call carried, with slot-wait and HTTP times."""
    stages = defaultdict(lambda: {"calls": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0,
                                  "reasoning_tokens": 0, "cached_input_tokens": 0, "wait_ms": [], "http_ms": []})
    if ledger is None or not ledger.is_file():
        return {}
    with ledger.open(encoding="utf-8") as file:
        for line in file:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if not isinstance(entry, dict) or entry.get("run") != run_id:
                continue
            totals = stages[entry.get("stage") or "unlabelled"]
            for key in ("wait_ms", "http_ms"):
                if isinstance(entry.get(key), (int, float)):
                    totals[key].append(entry[key])
            if entry.get("failed"):
                totals["failed"] += 1
                continue
            totals["calls"] += 1
            for key in ("input_tokens", "output_tokens", "reasoning_tokens", "cached_input_tokens"):
                totals[key] += entry.get(key, 0) or 0
    return dict(stages)


def seconds(values, quantile=None):
    if not values:
        return "n/a"
    ordered = sorted(values)
    value = (sum(ordered) / len(ordered) if quantile is None
             else ordered[min(len(ordered) - 1, int(quantile * len(ordered)))])
    return f"{value / 1000:.1f}"


def concurrency_note(model):
    """Configured concurrency per pool and any fallback steps taken after HTTP 429 responses."""
    parts = []
    for slots in (getattr(model, "slots", None), getattr(model, "vision_slots", None)):
        if slots is None or not hasattr(slots, "configured"):
            continue
        steps = " -> ".join(str(n) for n in [slots.configured, *(new for _, new in slots.events)])
        parts.append(f"{slots.name} {steps}" + (" (lowered after HTTP 429)" if slots.events else ""))
    return f"Concurrency: {'; '.join(parts)}\n\n" if parts else ""


def usage_report(path, model, count, reused=None, ledger=None, caches=()):
    reused = reused or {"calls": 0, "input_tokens": 0, "output_tokens": 0, "results": 0, "unrecorded": 0}
    now_in = sum(x.get("prompt_tokens", 0) for x in model.usage)
    now_out = sum(x.get("completion_tokens", 0) for x in model.usage)
    prompts, completions = now_in + reused["input_tokens"], now_out + reused["output_tokens"]
    calls = len(model.usage) + reused["calls"]
    input_price, output_price = price("ORCHESTRATE_INPUT_USD_PER_MILLION"), price("ORCHESTRATE_OUTPUT_USD_PER_MILLION")
    priced = input_price is not None and output_price is not None

    def cost(tokens_in, tokens_out):
        return (tokens_in * input_price + tokens_out * output_price) / 1e6

    availability = ("Not configured. Local fallback; missing " + ", ".join(model.missing_settings)
                    if model.missing_settings else
                    "Disabled during run: " + model.disabled if model.disabled else "Configured")
    if model.configured:
        provider = f"Provider: {provider_name(model.url)}\n\nModel: {model.name}\n\n"
    else:
        provider = "Provider: None (local rules)\n\nModel: None\n\n"
    if priced:
        total = cost(prompts, completions)
        pricing = (f"Pricing basis: ${input_price:g} per million input tokens; "
                   f"${output_price:g} per million output tokens.\n\n"
                   f"Cost formula: (input tokens x ${input_price:g} + output tokens x ${output_price:g}) / 1,000,000. "
                   "Cached-input discounts are not applied, so this is an upper estimate.\n\n")
        estimate = f"${total:.6f} (${total / count:.6f} per request)"
    else:
        pricing = "Pricing basis: Unavailable (set ORCHESTRATE_INPUT_USD_PER_MILLION and ORCHESTRATE_OUTPUT_USD_PER_MILLION).\n\n"
        estimate = "Unavailable."
    breakdown = ""
    if reused["results"]:
        def part(label, n, tin, tout):
            money = f", ${cost(tin, tout):.6f}" if priced else ""
            return f"- {label}: {n} calls, {tin} input + {tout} output tokens{money}\n"
        breakdown = ("The totals below cover the results in this output: this process's calls plus the usage "
                     "recorded with each result reused from the checkpoint of an earlier run. They exclude work that "
                     "produced no reused result, such as calls before an interruption or results later discarded; "
                     "see the call ledger below for those.\n\n"
                     + part("This process", len(model.usage), now_in, now_out)
                     + part(f"Reused from checkpoint ({reused['results']} results)", reused["calls"],
                            reused["input_tokens"], reused["output_tokens"]) + "\n")
        if reused["unrecorded"]:
            breakdown += (f"{reused['unrecorded']} reused result(s) were saved before usage was recorded, so the "
                          "totals understate their cost.\n\n")
    history = ""
    if (recorded := ledger_totals(ledger)) is not None:
        spent = f", ${cost(recorded['input_tokens'], recorded['output_tokens']):.6f}" if priced else ""
        history = (f"\n## All recorded calls in this evaluation directory\n\n"
                   f"{len(recorded['runs'])} run(s) since {recorded['since']}, including interrupted and discarded "
                   f"work: {recorded['calls']} completed calls, {recorded['failed']} failed calls, "
                   f"{recorded['input_tokens']} input + {recorded['output_tokens']} output tokens{spent}. "
                   f"Source: {ledger.name} (one line per call; --fresh does not clear it).\n")
    stages = stage_totals(ledger, getattr(model, "run_id", None))
    shared = defaultdict(lambda: {"hits": 0, "shared_failures": 0, "exhausted": 0})
    for cache in caches:
        for name, counts in getattr(cache, "by_stage", {}).items():
            for key in shared[name]:
                shared[name][key] += counts.get(key, 0)
    if stages or shared:
        empty = {"calls": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
                 "cached_input_tokens": 0, "wait_ms": [], "http_ms": []}
        rows = "".join(
            f"| {name} | {t['calls']} | {t['failed']} | {shared[name]['hits']} | "
            f"{shared[name]['shared_failures'] + shared[name]['exhausted']} | {t['input_tokens']} | "
            f"{t['output_tokens']} | {t['reasoning_tokens']} | {t['cached_input_tokens']} | "
            f"{seconds(t['wait_ms'])} / {seconds(t['wait_ms'], 0.9)} | {seconds(t['http_ms'])} / "
            f"{seconds(t['http_ms'], 0.9)} | "
            + (f"${cost(t['input_tokens'], t['output_tokens']):.6f}" if priced else "n/a") + " |\n"
            for name, t in sorted(((n, stages.get(n, empty)) for n in {*stages, *shared}),
                                  key=lambda item: (-item[1]["output_tokens"], item[0])))
        history += ("\n## This process's calls by stage\n\n"
                    "| Stage | Calls | Failed | Cache hits | Failures shared or not retried | Input tokens | "
                    "Output tokens | Reasoning tokens | Cached input | Slot wait s (mean / p90) | "
                    "HTTP s (mean / p90) | Cost |\n"
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n" + rows +
                    "\nCache hits are answers reused from an identical earlier or in-flight request instead of a new "
                    "call. Slot wait is the time a call queued for a concurrency slot; HTTP time includes retried "
                    "attempts. Reasoning and cached-input tokens are shown as the API reports them (0 when it does "
                    "not); reasoning tokens are already part of the output tokens.\n")
    path.write_text(
        f"# Usage report\n\nRequests: {count}\n\n{provider}"
        f"API availability: {availability}\n\n{breakdown}"
        f"Completed model calls: {calls}\n\n"
        f"Recorded call failures: {len(model.errors)}\n\n"
        f"{concurrency_note(model)}"
        f"Input tokens: {prompts}\n\nOutput tokens: {completions}\n\n"
        f"Total tokens: {prompts + completions} ({(prompts + completions) / count:.2f} per request)\n\n"
        f"{pricing}Estimated cost: {estimate}\n{history}", encoding="utf-8")


def select_requests(requests_path, case_ids=(), sample_size=None, selection=None, seed=None):
    with requests_path.open(newline="", encoding="utf-8") as file:
        requests = list(csv.DictReader(file))
    by_id = {row["case_id"]: row for row in requests}
    if not requests or len(by_id) != len(requests):
        raise ValueError("Request file must contain unique case IDs and at least one request.")
    if case_ids:
        if sample_size is not None:
            raise ValueError("Choose case IDs or a sample size, not both.")
        if len(set(case_ids)) != len(case_ids):
            raise ValueError("Selected case IDs must be unique.")
        missing = [case_id for case_id in case_ids if case_id not in by_id]
        if missing:
            raise ValueError(f"Unknown case IDs: {', '.join(missing)}.")
        return [by_id[case_id] for case_id in case_ids]
    if sample_size is None:
        return requests
    if not 1 <= sample_size <= len(requests):
        raise ValueError(f"Sample size must be between 1 and {len(requests)}.")
    if selection == "sequential":
        return requests[:sample_size]
    return random.Random(seed).sample(requests, sample_size)


def write_case_outputs(rows, traces, ids, output_path, evaluation_dir):
    if [r["case_id"] for r in rows] != ids:
        raise ValueError("Output case coverage differs from the request sequence.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                             if k.endswith("_json") else v for k, v in row.items()})
    temporary.replace(output_path)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    with (evaluation_dir / "scored_traces.jsonl").open("w", encoding="utf-8") as file:
        for trace in traces:
            file.write(json.dumps(trace, ensure_ascii=False, allow_nan=False) + "\n")


def published(row, trace):
    """The row and trace exactly as they are written out, as independent copies for the evaluator."""
    copy = {k: json.loads(json.dumps(v, ensure_ascii=False, allow_nan=False)) if k.endswith("_json") else v
            for k, v in row.items()}
    copy["unallocated_budget_usd"] = float(copy["unallocated_budget_usd"])
    return copy, json.loads(json.dumps(trace, ensure_ascii=False, allow_nan=False))


def failed_case_output(request, error, attempts):
    """A conservative placeholder plan for a case whose processing raised an exception."""
    budget = float(request["budget_usd"])
    error_type = type(error).__name__
    row = {"case_id": request["case_id"], "allocations_json": [], "unallocated_budget_usd": budget,
           "decision_metrics_json": [], "creative_recommendations_json": [], "comparisons_json": [],
           "evidence_refs_json": [{"source_id": request["case_id"],
                                   "detail": f"Case processing failed ({error_type}); no plan was produced."}],
           "rationale": f"Case processing failed after {attempts} attempt(s) ({error_type}). No allocation is "
                        f"recommended and the full ${budget:g} budget is retained. Rerun to resume this case."}
    trace = {"case_id": request["case_id"], "status": "failed", "error_type": error_type,
             "error": str(error)[:500], "attempts": attempts,
             "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")}
    return row, trace


def run(dataset, requests_path, output_path, evaluation_dir, workers=8, case_ids=(),
        batch_size=DEFAULT_BATCH_SIZE, case_retries=DEFAULT_CASE_RETRIES, resume=True):
    nodes = NodeTrace(evaluation_dir / "node_trace.jsonl")
    LOGGER.info("Node trace: %s", display_path(nodes.path))
    try:
        return run_workflow(dataset, requests_path, output_path, evaluation_dir, workers, case_ids, nodes,
                            batch_size, case_retries, resume)
    finally:
        nodes.write_summary()


def run_workflow(dataset, requests_path, output_path, evaluation_dir, workers, case_ids, nodes,
                 batch_size=DEFAULT_BATCH_SIZE, case_retries=DEFAULT_CASE_RETRIES, resume=True):
    if batch_size < 1 or case_retries < 0:
        raise ValueError("Batch size must be positive and case retries must not be negative.")
    for name in ("ORCHESTRATE_INPUT_USD_PER_MILLION", "ORCHESTRATE_OUTPUT_USD_PER_MILLION"):
        price(name)  # Reject a malformed price before any model call is made.
    with nodes.node(select_requests) as node:
        requests = select_requests(requests_path, case_ids)
        ids = [r["case_id"] for r in requests]
        group_keys = [digest({k: v for k, v in request.items() if k != "case_id"}) for request in requests]
        node["detail"] = f"cases:{len(requests)},groups:{len(set(group_keys))}"
    with nodes.node(Evidence.__init__):
        store = Evidence(dataset)
    with nodes.node(Model.__init__) as node:
        model = Model()
        if not model.configured:
            node["status"] = "FALLBACK"
            node["detail"] = "model_not_configured"
    model_identity = {"configured": model.configured, "model": model.name if model.configured else None,
                      "base_url": model.url if model.configured else None}
    model.ledger = evaluation_dir / CHECKPOINT_DIR / LEDGER_NAME
    model.run_id = uuid4().hex
    plans = Checkpoint(evaluation_dir / CHECKPOINT_DIR / "cases.jsonl",
                       {"kind": "case_plan", "dataset": store.version, "code": fingerprint(PLANNER_FILES),
                        **model_identity})
    extractions = Checkpoint(evaluation_dir / CHECKPOINT_DIR / "extractions.jsonl",
                             {"kind": "semantic_extraction", "dataset": store.version,
                              "code": fingerprint(EXTRACTION_FILES), **model_identity})
    if not resume:
        plans.clear()
        extractions.clear()
    results_by_position = {}
    saved = plans.load(requests)
    for position, case_id in enumerate(ids):
        if case_id in saved:
            results_by_position[position] = (saved[case_id]["row"], saved[case_id]["trace"])
    resumed = len(results_by_position)
    if resumed:
        LOGGER.info("Resumed %d/%d completed cases from checkpoint %s; they will not be planned again.",
                    resumed, len(requests), plans.path, extra=RUN_SUMMARY)
    planner = Planner(store, dataset, model, nodes)
    planner.response_cache = ResponseCache(evaluation_dir / CHECKPOINT_DIR / "vision.jsonl")
    if not resume:
        planner.response_cache.clear()
    # The independent evaluator runs beside the planner: its extractions start now, and each case is audited
    # as soon as its published row is final.
    extraction_usage = {}
    evaluation = Evaluation(dataset, nodes, model if model.configured else None, workers, extractions,
                            extraction_usage)
    evaluation.load(requests)
    for request in requests:
        evaluation.prefetch(request)
    for position, (row, trace) in results_by_position.items():
        evaluation.submit(requests[position], *published(row, trace))
    try:
        LOGGER.info("Model mode: %s.", "API configured" if model.configured else "local fallback", extra=RUN_SUMMARY)
        LOGGER.info("Processing %d cases in %d request groups with up to %d active case workers, %d cases per batch.",
                    len(requests) - resumed, len({group_keys[p] for p in range(len(ids)) if p not in results_by_position}),
                    workers, batch_size, extra=RUN_SUMMARY)
        interpretations, interpretation_errors = {}, {}
        errors_by_position, attempts_by_position = {}, defaultdict(int)
        interpretation_usage = {}
        degraded = 0
        processed = resumed
        with ThreadPoolExecutor(max_workers=workers) as inference, ThreadPoolExecutor(max_workers=workers) as cases:
            def interpret_group(key, request):
                with nodes.node(interpret_group, f"group:{key[:12]}:first_case:{request['case_id']}") as node:
                    model.reset_thread_errors()
                    model.reset_thread_usage()
                    intent = interpret(model, request, store.briefs.get(request["campaign_id"], ""))
                    interpretation_errors[key] = model.thread_errors()
                    interpretation_usage[key] = {"id": uuid4().hex, **model.thread_usage()}
                    if intent["interpretation_mode"] == "rules":
                        node["status"] = "FALLBACK"
                        node["detail"] = "rules_only"
                    return intent

            def plan(pair):
                key, request = pair
                scope = request["case_id"]
                with nodes.node(store.case, scope):
                    retrieved = store.case(request)
                with nodes.node(interpretations[key].result, scope) as node:
                    intent = interpretations[key].result()
                    node["detail"] = f"group:{key[:12]}"
                model.reset_thread_errors()
                model.reset_thread_usage()
                row, trace = planner.analyze(request, intent, retrieved)
                # Tokens that produced this case: its own calls, and its group's shared interpretation (by ID).
                trace["model_usage"] = {"plan": model.thread_usage(),
                                        "interpretation": interpretation_usage.get(key)}
                trace["timestamp_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
                trace["interpretation_group"] = key
                trace["dataset_version"] = store.version
                trace["model_errors"] = model.thread_errors() + interpretation_errors.get(key, 0)
                return row, trace

            def process(positions):
                """Plan one batch of cases, checkpointing each success as soon as it finishes."""
                nonlocal processed, degraded
                for position in positions:
                    key = group_keys[position]
                    job = interpretations.get(key)
                    if job is None or (job.done() and job.exception() is not None):
                        interpretations[key] = inference.submit(interpret_group, key, requests[position])
                futures = {cases.submit(plan, (group_keys[position], requests[position])): position
                           for position in positions}
                pending = set(futures)
                next_heartbeat = time.monotonic() + PROGRESS_INTERVAL_SECONDS
                while pending:
                    finished, pending = wait(pending, timeout=max(0, next_heartbeat - time.monotonic()),
                                             return_when=FIRST_COMPLETED)
                    for future in finished:
                        position = futures[future]
                        attempts_by_position[position] += 1
                        try:
                            row, trace = future.result()
                        except Exception as error:
                            errors_by_position[position] = error
                            LOGGER.error("Case %s failed on attempt %d: %s.", ids[position],
                                         attempts_by_position[position], type(error).__name__)
                            continue
                        errors_by_position.pop(position, None)
                        results_by_position[position] = (row, trace)
                        evaluation.submit(requests[position], *published(row, trace))
                        processed += 1
                        # A plan produced while a model call failed used a fallback; keep it out of the
                        # checkpoint so that a resumed run plans that case again.
                        if model.configured and trace["model_errors"]:
                            degraded += 1
                        else:
                            plans.append(requests[position], {"row": row, "trace": trace})
                        if processed == resumed + 1 or processed % 10 == 0 or processed == len(requests):
                            LOGGER.info("Cases processed: %d/%d.", processed, len(requests))
                    if pending and time.monotonic() >= next_heartbeat:
                        attempts, in_flight, responses, errors = model.progress()
                        LOGGER.info("Progress: cases=%d/%d; failed cases=%d; interpretations=%d/%d; "
                                    "model HTTP attempts=%d, in flight=%d, responses=%d, final failures=%d.",
                                    processed, len(requests), len(errors_by_position),
                                    sum(job.done() for job in interpretations.values()), len(interpretations),
                                    attempts, in_flight, responses, errors)
                        next_heartbeat = time.monotonic() + PROGRESS_INTERVAL_SECONDS

            todo = [position for position in range(len(requests)) if position not in results_by_position]
            for start in range(0, len(todo), batch_size):
                batch = todo[start:start + batch_size]
                if len(todo) > batch_size:
                    LOGGER.info("Batch %d/%d: %d cases.", start // batch_size + 1,
                                -(-len(todo) // batch_size), len(batch))
                process(batch)
            for retry in range(1, case_retries + 1):
                if not errors_by_position:
                    break
                failed = sorted(errors_by_position)
                LOGGER.warning("Retrying %d failed case(s), round %d/%d: %s.", len(failed), retry, case_retries,
                               ", ".join(ids[position] for position in failed))
                for start in range(0, len(failed), batch_size):
                    process(failed[start:start + batch_size])
            attempts, _, responses, model_errors = model.progress()
            LOGGER.info("API summary: request attempts=%d; successful responses=%d; response rate=%s; "
                        "final model failures=%d%s.",
                        attempts, responses, rate(responses, attempts), model_errors,
                        " (no API request sent)" if attempts == 0 else "", extra=RUN_SUMMARY)
        failures = [ids[position] for position in sorted(errors_by_position)]
        for position, error in errors_by_position.items():
            results_by_position[position] = failed_case_output(requests[position], error, attempts_by_position[position])
            evaluation.submit(requests[position], *published(*results_by_position[position]))
        if failures:
            LOGGER.error("Case execution summary: succeeded=%d/%d; failed=%d; success rate=%s. Failed cases are "
                         "written as FAIL and will be retried by the next run: %s.",
                         len(requests) - len(failures), len(requests), len(failures),
                         rate(len(requests) - len(failures), len(requests)), ", ".join(failures))
        if degraded:
            LOGGER.warning("%d case(s) completed with a failed model call; they were written but not checkpointed.",
                           degraded, extra=RUN_SUMMARY)
        results = [results_by_position[position] for position in range(len(requests))]
        rows, traces = zip(*results, strict=True)
        with nodes.node(write_case_outputs):
            write_case_outputs(rows, traces, ids, output_path, evaluation_dir)
        LOGGER.info("Shared planner answers (vision and creative): %d model request(s); %d reused a cached or "
                    "in-flight answer.", planner.response_cache.calls, planner.response_cache.hits)
        LOGGER.info("Finishing the evaluation of %d case outputs.", len(rows))
        with nodes.node(report) as node:
            verdicts = evaluation.finish(evaluation_dir / "evaluation.md", requests)
            node["detail"] = ",".join(f"{status}:{total}" for status, total in sorted(verdicts.items()))
        with nodes.node(usage_report):
            usage_report(evaluation_dir / "usage_report.md", model, len(rows),
                         reused_usage(saved, traces, extraction_usage), model.ledger,
                         (planner.response_cache, evaluation.cache.cache))
    except BaseException:
        evaluation.close()  # do not leave evaluator threads running after a failed run
        raise
    return {"cases": len(rows), "interpretations": len(interpretations), "verdicts": verdicts,
            "model_calls": len(model.usage), "resumed_cases": resumed, "failed_cases": failures,
            "uncheckpointed_cases": degraded}


def create_sample_directory():
    runs_dir = Path("runs")
    runs_dir.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S.%fZ")
    base = runs_dir / f"sample-{timestamp}"
    path = base
    suffix = 2
    while True:
        try:
            path.mkdir()
            return path
        except FileExistsError:
            path = base.with_name(f"{base.name}-{suffix}")
            suffix += 1


def write_run_index(mode, log_path, error_path, output_path):
    directory = Path("runs")
    directory.mkdir(exist_ok=True)
    index_path = directory / "latest-run.json"
    record = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "test_type": mode,
        "working_directory": str(Path.cwd()),
        "runtime_log": str(log_path.resolve()),
        "error_log": str(error_path.resolve()),
        "node_trace": str(log_path.with_name("node_trace.jsonl").resolve()),
        "node_summary": str(log_path.with_name("node_summary.csv").resolve()),
        "output_csv": str(output_path.resolve()),
    }
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                     prefix=".latest-run-", delete=False) as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    Path(file.name).replace(index_path)
    return index_path.resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--evaluation-dir", type=Path)
    parser.add_argument("--env-file", type=Path, help="Load local defaults with python-dotenv; exports take precedence.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--case", action="append", default=[], help="Select a case ID. Repeat for more cases.")
    parser.add_argument("--case-ids", nargs="+", default=[], metavar="CASE_ID",
                        help="Run a list of case IDs in the given order.")
    parser.add_argument("--sample-size", type=int, metavar="N", help="Run only N requests.")
    parser.add_argument("--selection", choices=("random", "sequential"),
                        help="Sample selection mode; defaults to random with --sample-size.")
    parser.add_argument("--seed", type=int, help="Optional reproducible seed for a random sample.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help="Cases submitted per processing batch.")
    parser.add_argument("--case-retries", type=int, default=DEFAULT_CASE_RETRIES,
                        help="Extra attempts within this run for a case that raised an error.")
    parser.add_argument("--fresh", action="store_true",
                        help="Discard this evaluation directory's checkpoint and plan every case again.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.case_retries < 0:
        parser.error("--case-retries must not be negative")
    case_ids = args.case + args.case_ids
    if args.case and args.case_ids:
        parser.error("Use either --case or --case-ids.")
    if args.sample_size is None and (args.selection is not None or args.seed is not None):
        parser.error("--selection and --seed require --sample-size.")
    if args.selection == "sequential" and args.seed is not None:
        parser.error("--seed applies only to random samples.")
    requests_path = args.requests or args.dataset / "marketing_requests.csv"
    subset = bool(case_ids) or args.sample_size is not None
    if subset:
        try:
            selected = select_requests(requests_path, case_ids, args.sample_size, args.selection, args.seed)
        except ValueError as error:
            parser.error(str(error))
        case_ids = [row["case_id"] for row in selected]
    evaluation_dir = args.evaluation_dir
    if evaluation_dir is None:
        if subset:
            evaluation_dir = create_sample_directory()
        else:
            evaluation_dir = Path("code/evaluation")
    output_path = args.output or (evaluation_dir / "output.csv" if subset else Path("output.csv"))
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    log_path = evaluation_dir / "model_api_run.log"
    error_path = evaluation_dir / "model_api_error.log"
    configure_logging(stream=sys.stdout, log_path=log_path, error_path=error_path)
    mode = (args.selection or "random") if args.sample_size is not None else (
        "explicit IDs" if subset else "full")
    index_path = write_run_index(mode, log_path, error_path, output_path)
    LOGGER.info("Workflow started. Test type: %s. Runtime log: %s. Error log: %s",
                mode, display_path(log_path), display_path(error_path), extra=RUN_SUMMARY)
    LOGGER.info("Latest run index: %s", display_path(index_path))
    if subset:
        LOGGER.info("Selected %d cases (%s): %s", len(case_ids), mode, ", ".join(case_ids),
                    extra=RUN_SUMMARY)
        LOGGER.info("Sample output: %s", output_path)
    try:
        if args.env_file is not None:
            try:
                load_local_env(args.env_file)
            except (FileNotFoundError, RuntimeError) as error:
                LOGGER.error("%s", error)
                return 2
        summary = run(args.dataset, requests_path, output_path, evaluation_dir, args.workers, case_ids,
                      args.batch_size, args.case_retries, resume=not args.fresh)
    except Exception as error:
        if isinstance(error, (ValueError, RuntimeError)):
            LOGGER.error("Workflow failed: %s", error)
        else:
            LOGGER.error("Workflow failed: %s", type(error).__name__)
        raise
    total = summary["cases"]
    completed = total - len(summary["failed_cases"])
    verdicts = summary["verdicts"]
    passed, review, failed = (verdicts.get(status, 0) for status in ("PASS", "REVIEW", "FAIL"))
    LOGGER.info("Workflow completed. Test type: %s; cases completed=%d/%d; execution success rate=%s.",
                mode, completed, total, rate(completed, total), extra=RUN_SUMMARY)
    LOGGER.info("Evaluation summary: pass=%d; review=%d; fail=%d; pass rate=%s.",
                passed, review, failed, rate(passed, total), extra=RUN_SUMMARY)
    print(json.dumps(summary), flush=True)
    # A nonzero status tells a supervising script to rerun; the checkpoint skips finished cases.
    return 3 if summary["failed_cases"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
