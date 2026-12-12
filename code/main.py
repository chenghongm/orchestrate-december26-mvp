"""CLI and programmatic entry point for the Orchestrate MVP."""
import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent import Planner
from evidence import Evidence, digest
from evaluation.main import report
from models import Model, interpret

FIELDS = ("case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale")


def usage_report(path, model, count):
    prompts = sum(x.get("prompt_tokens", 0) for x in model.usage)
    completions = sum(x.get("completion_tokens", 0) for x in model.usage)
    rates = [os.getenv("ORCHESTRATE_INPUT_USD_PER_MILLION"), os.getenv("ORCHESTRATE_OUTPUT_USD_PER_MILLION")]
    total = 0 if not model.usage else (prompts * float(rates[0]) + completions * float(rates[1])) / 1e6 if all(rates) else None
    cost = "Unavailable (set both model price environment variables)." if total is None else f"${total:.6f} (${total / count:.6f} per request)"
    path.write_text(
        f"# Usage report\n\nRequests: {count}\n\n"
        f"Provider/model: {('OpenAI-compatible / ' + model.name) if model.configured else 'None (local rules)'}\n\n"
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
    with ThreadPoolExecutor(max_workers=workers) as inference, ThreadPoolExecutor(max_workers=workers) as cases:
        interpretations = {}
        for key, request in zip(group_keys, requests, strict=True):
            if key not in interpretations:
                interpretations[key] = inference.submit(interpret, model, request, store.briefs.get(request["campaign_id"], ""))

        def plan(pair):
            key, request = pair
            retrieved = store.case(request)
            row, trace = planner.analyze(request, interpretations[key].result(), retrieved)
            trace["interpretation_group"] = key
            trace["dataset_version"] = store.version
            return row, trace

        results = list(cases.map(plan, zip(group_keys, requests, strict=True)))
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
    verdicts = report(evaluation_dir / "evaluation.md", requests, rows, traces, dataset)
    usage_report(evaluation_dir / "usage_report.md", model, len(rows))
    return {"cases": len(rows), "interpretations": len(interpretations), "verdicts": verdicts,
            "model_calls": len(model.usage)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output.csv"))
    parser.add_argument("--evaluation-dir", type=Path, default=Path("code/evaluation"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    summary = run(args.dataset, args.requests or args.dataset / "marketing_requests.csv",
                  args.output, args.evaluation_dir, args.workers, args.case)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
