"""CLI and programmatic entry point for the Orchestrate MVP."""
import argparse
import csv
import json
import logging
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

from agent import Planner
from evidence import Evidence, digest
from evaluation.main import report
from logging_config import configure_logging
from models import Model, interpret

FIELDS = ("case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale")


LOGGER = logging.getLogger(__name__)
PROGRESS_INTERVAL_SECONDS = 15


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


def run(dataset, requests_path, output_path, evaluation_dir, workers=8, case_ids=()):
    with requests_path.open(newline="", encoding="utf-8") as file:
        requests = [row for row in csv.DictReader(file) if not case_ids or row["case_id"] in case_ids]
    ids = [r["case_id"] for r in requests]
    if not requests or len(set(ids)) != len(ids) or set(case_ids) - set(ids):
        raise ValueError("Request file must supply each selected case ID exactly once.")
    store = Evidence(dataset)
    model = Model()
    planner = Planner(store, dataset, model)
    group_keys = [digest({k: v for k, v in request.items() if k != "case_id"}) for request in requests]
    LOGGER.info("Model mode: %s.", "API configured" if model.configured else "local fallback")
    LOGGER.info("Processing %d cases in %d request groups with up to %d active case workers.",
                len(requests), len(set(group_keys)), workers)
    with ThreadPoolExecutor(max_workers=workers) as inference, ThreadPoolExecutor(max_workers=workers) as cases:
        interpretations = {}
        for key, request in zip(group_keys, requests, strict=True):
            if key not in interpretations:
                interpretations[key] = inference.submit(interpret, model, request, store.briefs.get(request["campaign_id"], ""))

        def plan(pair):
            key, request = pair
            retrieved = store.case(request)
            row, trace = planner.analyze(request, interpretations[key].result(), retrieved)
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
        if failures:
            raise RuntimeError(f"{len(failures)} case(s) failed; no new CSV was written.")
        results = [results_by_position[position] for position in range(len(requests))]
    rows, traces = zip(*results, strict=True)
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
    LOGGER.info("Evaluating %d case outputs.", len(rows))
    verdicts = report(evaluation_dir / "evaluation.md", requests, rows, traces, dataset)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output.csv"))
    parser.add_argument("--evaluation-dir", type=Path, default=Path("code/evaluation"))
    parser.add_argument("--env-file", type=Path, help="Load local defaults with python-dotenv; exports take precedence.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.evaluation_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.evaluation_dir / "model_api_run.log"
    configure_logging(stream=sys.stdout, log_path=log_path)
    LOGGER.info("Workflow started. Runtime log: %s", log_path)
    try:
        if args.env_file is not None:
            try:
                load_local_env(args.env_file)
            except (FileNotFoundError, RuntimeError) as error:
                LOGGER.error("%s", error)
                return 2
        summary = run(args.dataset, args.requests or args.dataset / "marketing_requests.csv",
                      args.output, args.evaluation_dir, args.workers, args.case)
    except Exception as error:
        if isinstance(error, (ValueError, RuntimeError)):
            LOGGER.error("Workflow failed: %s", error)
        else:
            LOGGER.error("Workflow failed: %s", type(error).__name__)
        raise
    LOGGER.info("Workflow completed. Cases: %d; model calls: %d.",
                summary["cases"], summary["model_calls"])
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
