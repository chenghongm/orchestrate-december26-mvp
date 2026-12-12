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
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

from agent import Planner
from evidence import Evidence, digest
from evaluation.main import report
from logging_config import configure_logging
from models import Model, interpret
from node_trace import NodeTrace

FIELDS = ("case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale")


LOGGER = logging.getLogger(__name__)
PROGRESS_INTERVAL_SECONDS = 15
RUN_SUMMARY = {"run_summary": True}


def rate(numerator, denominator):
    return f"{100 * numerator / denominator:.1f}%" if denominator else "N/A"


def usage_report(path, model, count):
    prompts = sum(x.get("prompt_tokens", 0) for x in model.usage)
    completions = sum(x.get("completion_tokens", 0) for x in model.usage)
    rates = [os.getenv("ORCHESTRATE_INPUT_USD_PER_MILLION"), os.getenv("ORCHESTRATE_OUTPUT_USD_PER_MILLION")]
    total = 0 if not model.usage else (prompts * float(rates[0]) + completions * float(rates[1])) / 1e6 if all(rates) else None
    availability = ("Not configured. Local fallback; missing " + ", ".join(model.missing_settings)
                    if model.missing_settings else
                    "Disabled during run: " + model.disabled if model.disabled else "Configured")
    cost = "Unavailable (set both model price environment variables)." if total is None else f"${total:.6f} (${total / count:.6f} per request)"
    path.write_text(
        f"# Usage report\n\nRequests: {count}\n\n"
        f"Provider/model: {('OpenAI-compatible / ' + model.name) if model.configured else 'None (local rules)'}\n\n"
        f"API availability: {availability}\n\n"
        f"Completed model calls: {len(model.usage)}\n\n"
        f"Recorded call failures: {len(model.errors)}\n\n"
        f"Input tokens: {prompts}\n\nOutput tokens: {completions}\n\n"
        f"Total tokens: {prompts + completions} ({(prompts + completions) / count:.2f} per request)\n\n"
        f"Estimated cost: {cost}\n", encoding="utf-8")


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


def run(dataset, requests_path, output_path, evaluation_dir, workers=8, case_ids=()):
    nodes = NodeTrace(evaluation_dir / "node_trace.jsonl")
    LOGGER.info("Node trace: %s", nodes.path.resolve())
    try:
        return run_workflow(dataset, requests_path, output_path, evaluation_dir, workers, case_ids, nodes)
    finally:
        nodes.write_summary()


def run_workflow(dataset, requests_path, output_path, evaluation_dir, workers, case_ids, nodes):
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
    planner = Planner(store, dataset, model, nodes)
    LOGGER.info("Model mode: %s.", "API configured" if model.configured else "local fallback", extra=RUN_SUMMARY)
    LOGGER.info("Processing %d cases in %d request groups with up to %d active case workers.",
                len(requests), len(set(group_keys)), workers, extra=RUN_SUMMARY)
    with ThreadPoolExecutor(max_workers=workers) as inference, ThreadPoolExecutor(max_workers=workers) as cases:
        def interpret_group(key, request):
            with nodes.node(interpret_group, f"group:{key[:12]}:first_case:{request['case_id']}") as node:
                intent = interpret(model, request, store.briefs.get(request["campaign_id"], ""))
                if intent["interpretation_mode"] == "rules":
                    node["status"] = "FALLBACK"
                    node["detail"] = "rules_only"
                return intent

        interpretations = {}
        for key, request in zip(group_keys, requests, strict=True):
            if key not in interpretations:
                interpretations[key] = inference.submit(interpret_group, key, request)

        def plan(pair):
            key, request = pair
            scope = request["case_id"]
            with nodes.node(store.case, scope):
                retrieved = store.case(request)
            with nodes.node(interpretations[key].result, scope) as node:
                intent = interpretations[key].result()
                node["detail"] = f"group:{key[:12]}"
            row, trace = planner.analyze(request, intent, retrieved)
            trace["timestamp_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            trace["interpretation_group"] = key
            trace["dataset_version"] = store.version
            return row, trace

        futures = {cases.submit(plan, pair): position
                   for position, pair in enumerate(zip(group_keys, requests, strict=True))}
        results_by_position = {}
        pending = set(futures)
        failures = []
        next_heartbeat = time.monotonic() + PROGRESS_INTERVAL_SECONDS
        processed = 0
        while pending:
            finished, pending = wait(pending, timeout=max(0, next_heartbeat - time.monotonic()),
                                     return_when=FIRST_COMPLETED)
            for future in finished:
                processed += 1
                position = futures[future]
                try:
                    results_by_position[position] = future.result()
                except Exception as error:
                    failures.append(ids[position])
                    LOGGER.error("Case %s failed: %s.", ids[position], type(error).__name__)
                if processed == 1 or processed % 10 == 0 or processed == len(requests):
                    LOGGER.info("Cases processed: %d/%d.", processed, len(requests))
            if pending and time.monotonic() >= next_heartbeat:
                attempts, in_flight, responses, errors = model.progress()
                LOGGER.info("Progress: cases=%d/%d; failed cases=%d; interpretations=%d/%d; "
                            "model HTTP attempts=%d, in flight=%d, responses=%d, final failures=%d.",
                            processed, len(requests), len(failures),
                            sum(job.done() for job in interpretations.values()), len(interpretations),
                            attempts, in_flight, responses, errors)
                next_heartbeat = time.monotonic() + PROGRESS_INTERVAL_SECONDS
        attempts, _, responses, model_errors = model.progress()
        LOGGER.info("API summary: request attempts=%d; successful responses=%d; response rate=%s; "
                    "final model failures=%d%s.",
                    attempts, responses, rate(responses, attempts), model_errors,
                    " (no API request sent)" if attempts == 0 else "", extra=RUN_SUMMARY)
        if failures:
            LOGGER.error("Case execution summary: succeeded=%d/%d; failed=%d; success rate=%s.",
                         len(results_by_position), len(requests), len(failures),
                         rate(len(results_by_position), len(requests)))
            raise RuntimeError(f"{len(failures)} case(s) failed; no new CSV was written.")
        results = [results_by_position[position] for position in range(len(requests))]
    rows, traces = zip(*results, strict=True)
    with nodes.node(write_case_outputs):
        write_case_outputs(rows, traces, ids, output_path, evaluation_dir)
    LOGGER.info("Evaluating %d case outputs.", len(rows))
    with nodes.node(report) as node:
        verdicts = report(evaluation_dir / "evaluation.md", requests, rows, traces, dataset,
                          nodes=nodes, model=model if model.configured else None)
        node["detail"] = ",".join(f"{status}:{total}" for status, total in sorted(verdicts.items()))
    with nodes.node(usage_report):
        usage_report(evaluation_dir / "usage_report.md", model, len(rows))
    return {"cases": len(rows), "interpretations": len(interpretations), "verdicts": verdicts,
            "model_calls": len(model.usage)}


def load_local_env(path):
    """Supply local defaults while preserving exported environment variables."""
    if not path.is_file():
        raise FileNotFoundError(f"Local environment file not found: {path}")
    try:
        from dotenv import load_dotenv
    except ModuleNotFoundError as error:
        if error.name != "dotenv":
            raise
        raise RuntimeError("Install the local dependencies from requirements-dev.txt to use --env-file.") from error
    load_dotenv(dotenv_path=path, override=False)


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
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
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
                mode, log_path.resolve(), error_path.resolve(), extra=RUN_SUMMARY)
    LOGGER.info("Latest run index: %s", index_path)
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
        summary = run(args.dataset, requests_path, output_path, evaluation_dir, args.workers, case_ids)
    except Exception as error:
        if isinstance(error, (ValueError, RuntimeError)):
            LOGGER.error("Workflow failed: %s", error)
        else:
            LOGGER.error("Workflow failed: %s", type(error).__name__)
        raise
    completed = summary["cases"]
    verdicts = summary["verdicts"]
    passed, review, failed = (verdicts.get(status, 0) for status in ("PASS", "REVIEW", "FAIL"))
    LOGGER.info("Workflow completed. Test type: %s; cases completed=%d/%d; execution success rate=%s.",
                mode, completed, completed, rate(completed, completed), extra=RUN_SUMMARY)
    LOGGER.info("Evaluation summary: pass=%d; review=%d; fail=%d; pass rate=%s.",
                passed, review, failed, rate(passed, completed), extra=RUN_SUMMARY)
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
