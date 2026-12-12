"""Independent structural, evidence, and rollout checks for a scored run."""
import csv
import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from constraints import booking_economics
from evidence import Evidence, latest


def audit(request, row, trace, source):
    failures, review = [], []
    case_id = request["case_id"]
    scopes, deliveries = source.case(request)
    by_scope = {s["scope_id"]: s for s in scopes}
    budget = float(request["budget_usd"])
    allocations = row["allocations_json"]
    constraints = trace.get("business_constraints", ())
    reservation = any(rule["kind"] == "full_budget_reservation" for rule in constraints)
    if reservation and (len(allocations) > 1 or any(a["allocation_usd"] != budget for a in allocations)):
        failures.append("Reservation must use one full-budget placement.")
    if any(len(allocations) > rule["limit"] for rule in constraints if rule["kind"] == "maximum_allocations"):
        failures.append("Allocation count exceeds the request limit.")
    total = sum(a["allocation_usd"] for a in allocations)
    if not math.isclose(total + row["unallocated_budget_usd"], budget, abs_tol=0.005):
        failures.append("Rollout and balance do not reconcile with the request budget.")
    if row["case_id"] != case_id or row["unallocated_budget_usd"] < 0:
        failures.append("Wrong case ID or negative balance.")
    selected = set()
    for allocation in allocations:
        ad_id, scope_id = allocation["ad_variant_id"], allocation["scope"]["scope_id"]
        amount = allocation["allocation_usd"]
        scope = by_scope.get(scope_id)
        ad = source.ads.get(ad_id)
        if (ad_id, scope_id) in selected or amount <= 0:
            failures.append(f"Duplicate or nonpositive allocation for {ad_id}/{scope_id}.")
        selected.add((ad_id, scope_id))
        if not scope or not scope["eligible"] or not ad or ad["campaign_id"] != request["campaign_id"] or ad["ad_source"] != "campaign":
            failures.append(f"Ineligible allocation to {ad_id}/{scope_id}.")
            continue
        scope_total = sum(a["allocation_usd"] for a in allocations if a["scope"]["scope_id"] == scope_id)
        if scope["max_spend_usd"] is not None and scope_total > scope["max_spend_usd"] + 0.005:
            failures.append(f"Scope cap exceeded for {scope_id}.")
        visible_limits = [limit for limit in source.limits.get((scope_id, ad_id), ())
                          if max(limit["reported_on"], limit["effective_on"]) <= request["as_of"]]
        effective_version = max(((r["effective_on"], r["reported_on"]) for r in visible_limits), default=None)
        for limit in visible_limits:
            if (limit["effective_on"], limit["reported_on"]) != effective_version:
                continue
            cap = limit["max_spend_usd"]
            if limit["reported_on"] <= request["as_of"] and limit["effective_on"] <= request["as_of"]:
                if cap is not None and amount > cap + 0.005:
                    failures.append(f"Ad cap exceeded in {limit['limit_id']}.")
                if limit["remaining_capacity"] == 0:
                    failures.append(f"No remaining capacity in {limit['limit_id']}.")
        observed = [d for d in deliveries if d["scope_id"] == scope_id and d["ad_id"] == ad_id]
        secondary = []
        primary = []
        for delivery in observed:
            for records, target in (
                (source.secondary.get((delivery["delivery_id"], request["secondary_metric"]), ()), secondary),
                (source.outcomes.get((delivery["delivery_id"], request["success_event"]), ()), primary),
            ):
                visible = sorted((r for r in records if r["reported_on"] <= request["as_of"]),
                                 key=lambda r: r["reported_on"])
                target.append(visible[-1] if visible else None)
        usable = bool(secondary) and all(r and r["numerator"] is not None and r["denominator"] is not None
                                        for r in secondary)
        denom = sum(r["denominator"] for r in secondary) if usable else 0
        if not denom or len({r["window_days"] for r in secondary}) != 1:
            failures.append(f"No settled comparable secondary result for {ad_id}/{scope_id}.")
            continue
        rate = sum(r["numerator"] for r in secondary) * 100 / denom
        limit = float(request["secondary_limit_pct"])
        if (rate > limit if request["secondary_operator"] == "<=" else rate < limit):
            failures.append(f"Secondary limit failed for {ad_id}/{scope_id}: {rate:g}% against {limit:g}%.")
        if not primary or any(not r or r["count"] is None for r in primary):
            failures.append(f"No confirmed primary result for {ad_id}/{scope_id}.")
            continue
        count = sum(r["count"] for r in primary)
        spend = sum(d["spend_usd"] for d in observed)
        objective = request["objective"]
        projected = None
        if objective == "cost_per_outcome":
            expected = spend / count if count else None
        elif objective == "max_confirmed_outcomes":
            expected = count
        else:
            price, contribution, incentive, _ = booking_economics(
                request, constraints, ad_id, source.ad_constraints(scope_id, ad_id, request["as_of"]))
            projected = math.floor(float(price) * count / spend) if price is not None and spend > 0 else None
            expected = None if contribution is None else (
                (projected if projected is not None else count) * float(contribution - incentive)
                - (amount if price is not None else spend))
            if price is not None and (projected is None or expected is None or expected <= 0):
                failures.append(f"No positive reservation forecast for {ad_id}/{scope_id}.")
        metric = next((m for m in row["decision_metrics_json"] if
                       m["ad_variant_id"] == ad_id and m["scope"]["scope_id"] == scope_id), None)
        if not metric or expected is None or metric["primary"]["value"] is None or not math.isclose(
                expected, metric["primary"]["value"], abs_tol=0.0001) or not math.isclose(
                    rate, metric["secondary"]["value"], abs_tol=0.0001):
            failures.append(f"Published metrics disagree with raw reports for {ad_id}/{scope_id}.")
        if reservation and (not metric or metric.get("forecast", {}).get("projected_outcomes") != projected):
            failures.append(f"Published reservation forecast disagrees with raw reports for {ad_id}/{scope_id}.")
        for rule in constraints:
            kind = rule["kind"]
            if kind == "allocation_restriction":
                actual = ad_id if rule["dimension"] == "ad_id" else scope.get(rule["dimension"])
                matches = str(actual).casefold() in {value.casefold() for value in rule["values"]}
                if actual is None or matches != (rule["mode"] == "allow"):
                    failures.append(f"Allocation restriction failed for {ad_id}/{scope_id}.")
            elif kind == "minimum_confirmed_outcomes" and count < rule["limit"]:
                failures.append(f"Confirmed outcome minimum failed for {ad_id}/{scope_id}.")
            elif kind == "metric_limit":
                reports = [latest(source.secondary.get((delivery["delivery_id"], rule["metric"]), ()),
                                  request["as_of"]) for delivery in observed]
                settled = reports and all(report and report["numerator"] is not None
                                          and report["denominator"] is not None for report in reports)
                denominator = sum(report["denominator"] for report in reports) if settled else 0
                if denominator <= 0 or len({report["window_days"] for report in reports}) != 1:
                    failures.append(f"Missing settled {rule['metric']} for {ad_id}/{scope_id}.")
                    continue
                value = sum(report["numerator"] for report in reports)
                if rule["unit"] == "percent":
                    value = 100 * value / denominator
                limit = rule["limit"]
                if not {"<=": value <= limit, ">=": value >= limit, "=": value == limit}[rule["operator"]]:
                    failures.append(f"Additional {rule['metric']} limit failed for {ad_id}/{scope_id}.")
    if not trace.get("brief"):
        failures.append("Campaign brief missing from retrieval trace.")
    for candidate in trace.get("candidate_checks", []):
        for kind in ("outcomes", "secondary"):
            for report in candidate["metrics"][kind]:
                if report and report["reported_on"] > request["as_of"]:
                    failures.append(f"Future report used: {report['report_id']}.")
    if trace["intent"]["creative"] and not row["creative_recommendations_json"]:
        review.append("Creative request needs review against the actual asset or case question.")
    if trace["intent"]["test"] and not any(c["status"] == "proposed" for c in row["comparisons_json"]):
        review.append("Check whether a specific requested test still needs a design.")
    if trace.get("test_feasibility_unresolved"):
        review.append("Check natural-language test pricing, timing, or capacity requirements.")
    if trace["intent"].get("interpretation_mode") == "rules":
        review.append("Rules-only interpretation; review any case-specific requirements in the question.")
    if not failures and not review:
        review_message = "Budget reconciliation, funded scope and ad limits, raw metric values and cutoff checks passed."
    else:
        review_message = " ".join(failures + review)
    citations = ", ".join(trace.get("source_ids", [])[:6])
    return ("FAIL" if failures else "REVIEW" if review else "PASS",
            review_message + f" Checked sources include {citations}.")


def report(path, requests, rows, traces, dataset, nodes=None):
    independent = Evidence(dataset)
    lines = ["# Case evaluation", "", "| Case | Verdict | Reason |", "|---|---|---|"]
    totals = {}
    for request, row, trace in zip(requests, rows, traces, strict=True):
        if nodes is None:
            verdict, note = audit(request, row, trace, independent)
        else:
            with nodes.node(audit, request["case_id"]) as node:
                verdict, note = audit(request, row, trace, independent)
                node["status"] = {"PASS": "SUCCEEDED", "REVIEW": "REVIEW", "FAIL": "FAILED"}[verdict]
                node["detail"] = f"verdict:{verdict}"
        totals[verdict] = totals.get(verdict, 0) + 1
        lines.append(f"| {request['case_id']} | {verdict} | {note.replace('|', '/')} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return totals


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--requests", type=Path, default=Path("dataset/marketing_requests.csv"))
    parser.add_argument("--output", type=Path, default=Path("output.csv"))
    parser.add_argument("--evaluation-dir", type=Path, default=Path("code/evaluation"))
    args = parser.parse_args()
    with args.requests.open(newline="", encoding="utf-8") as file:
        requests = list(csv.DictReader(file))
    with args.output.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for field, value in row.items():
            if field.endswith("_json"):
                row[field] = json.loads(value)
        row["unallocated_budget_usd"] = float(row["unallocated_budget_usd"])
    traces = [json.loads(line) for line in (args.evaluation_dir / "scored_traces.jsonl").read_text().splitlines()]
    print(report(args.evaluation_dir / "evaluation.md", requests, rows, traces, args.dataset))
