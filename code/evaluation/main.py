"""Audit the published decision against the request and cutoff-eligible records."""
import csv
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from constraints import booking_economics, rule_constraints
from evidence import Evidence


CENT = Decimal("0.01")
EPSILON = Decimal("0.000001")
OPERATORS = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "=": lambda a, b: a == b}


def decimal(number):
    return Decimal(str(number))


def snapshot(rows, cutoff):
    visible = [row for row in rows if row["reported_on"] <= cutoff]
    if not visible:
        return None
    date = max(row["reported_on"] for row in visible)
    current = [row for row in visible if row["reported_on"] == date]
    return current[0] if len(current) == 1 else None


def settled(report, fields, cutoff):
    return report and all(report[key] is not None for key in fields) and (
        not report["settles_on"] or report["settles_on"] <= cutoff)


def secondary_evidence(source, deliveries, metric, cutoff, unit):
    reports = [snapshot(source.secondary.get((d["delivery_id"], metric), ()), cutoff) for d in deliveries]
    ids = {report["report_id"] for report in reports if report}
    if not reports or not all(settled(r, ("numerator", "denominator"), cutoff) for r in reports):
        return None, ids
    denominator = sum(r["denominator"] for r in reports)
    if denominator <= 0 or len({r["window_days"] for r in reports}) != 1:
        return None, ids
    numerator = sum(r["numerator"] for r in reports)
    return (Decimal(numerator) if unit == "count" else Decimal(100) * numerator / denominator), ids


def allocation_rules(request, brief, scopes):
    question = request["question"]
    rules = [{**rule, "source_id": source_id}
             for text, source_id in ((question, request["case_id"]), (brief, request["campaign_id"]))
             for rule in rule_constraints(text)]
    for scope in scopes:
        if not scope["region"]:
            continue
        region = re.escape(scope["region"])
        exclusion = re.search(
            r"\b(?:exclude|do not fund|no budget for)\s+" + region + r"\b|\b" + region +
            r"\s+(?:(?:buy|slot|placement)\s+)?(?:is|has)\s+(?:closed|ended|out of|no longer|paused)\b",
            question, re.I)
        if exclusion:
            rules.append({"kind": "allocation_restriction", "dimension": "region", "mode": "exclude",
                          "values": [scope["region"]], "source_id": request["case_id"],
                          "source_text": exclusion.group()})
    return rules


def unresolved_rollout(request, rules):
    question = request["question"]
    if any(rule["kind"] == "full_budget_reservation" for rule in rules):
        question = question.replace("Use at most one and leave the budget unallocated if neither offers positive net value.", "")
    for rule in rules:
        question = question.replace(rule["source_text"], "")
    if any(rule["kind"] == "metric_limit" for rule in rules):
        question = re.sub(r"Spend only if both safety checks pass\.", "", question, flags=re.I)
    unsupported = re.search(
        r"\b(?:book at most one|one complete block|fixed (?:media )?(?:bookings?|reservations?)|"
        r"signed (?:block|amount|quotes?)|(?:do not|don't|never) (?:fund|split|allocate|book)|"
        r"(?:fund|allocate|book) only|only (?:fund|allocate|book|buy)|"
        r"leave (?:the |any )?(?:budget|money|balance)|"
        r"(?:hold|reserve|set aside|retain|keep|leave)\s+(?:\$\d|(?:the |any )?(?:rest|remaining budget|remaining funds))|"
        r"placement approval|signed placement note|current placement note|signed production note|production sign.off|"
        r"unresolved|pending adjudication|worst.case|best.case|confidence bound|"
        r"both (?:safety )?checks|must also|spend only if)\b", question, re.I)
    if unsupported:
        return True
    # An additional numerical threshold needs its own interpretation. The
    # structured secondary threshold already covers an exact restatement.
    structured_limit = decimal(request["secondary_limit_pct"])
    return any(decimal(match[1]) != structured_limit for match in re.finditer(
        r"\b(?:at least|at most|no more than|no less than)\s+(\d+(?:\.\d+)?)\s*%", question, re.I))


@dataclass
class Candidate:
    scope_id: str
    ad_id: str
    cap: Decimal
    capacity: int | None = None
    count: int | None = None
    spend: Decimal = Decimal(0)
    primary: Decimal | None = None
    rate: Decimal | None = None
    score: Decimal | None = None
    projected: int | None = None
    blockers: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    refs: set[str] = field(default_factory=set)
    safety: list[tuple[str, Decimal | None]] = field(default_factory=list)

    @property
    def label(self):
        return f"{self.ad_id}/{self.scope_id}"


def evaluate_candidate(request, source, scope, ad_id, deliveries, rules, reservation):
    cutoff = request["as_of"]
    budget = decimal(request["budget_usd"])
    scope_id = scope["scope_id"]
    c = Candidate(scope_id, ad_id, budget)
    c.refs.update([scope_id, *(d["delivery_id"] for d in deliveries)])
    ad = source.ads.get(ad_id)
    if scope["eligible"] == 0 or (ad and (ad["ad_source"] != "campaign" or
                                          ad["campaign_id"] != request["campaign_id"])):
        c.blockers.append("ineligible scope or ad")
        return c
    if scope["eligible"] is None or not ad:
        c.unknown.append("missing catalog or scope eligibility evidence")

    limits = [r for r in source.limits.get((scope_id, ad_id), ())
              if r["reported_on"] <= cutoff and r["effective_on"] <= cutoff]
    version = max(((r["effective_on"], r["reported_on"]) for r in limits), default=None)
    limits = [r for r in limits if (r["effective_on"], r["reported_on"]) == version]
    c.refs.update(r["limit_id"] for r in limits)
    caps = [decimal(r["max_spend_usd"]) for r in limits if r["max_spend_usd"] is not None]
    capacities = [r["remaining_capacity"] for r in limits if r["remaining_capacity"] is not None]
    if any(re.search(r"\b(?:artwork must|placement sign.off|cannot use this booking|"
                     r"outside this booking|not in this booking)\b", r["reason"] or "", re.I) for r in limits):
        c.unknown.append("signed creative eligibility requires verification")
    if len({(r["max_spend_usd"], r["remaining_capacity"]) for r in limits}) > 1:
        c.unknown.append("conflicting current fulfillment or spend limits")
        # A funded amount above even the most permissive current record is
        # a verified violation; uncertainty alone warrants review.
        caps = [max(caps)] if len(caps) == len(limits) else []
        capacities = [max(capacities)] if len(capacities) == len(limits) else []
    if scope["max_spend_usd"] is not None:
        caps.append(decimal(scope["max_spend_usd"]))
    c.cap = min([budget, *caps])
    c.capacity = min(capacities, default=None)
    if c.capacity == 0:
        c.blockers.append("no remaining fulfillment capacity")
    if c.cap < (budget if reservation else CENT):
        c.blockers.append("available spend cap cannot accommodate the placement")

    reports = [snapshot(source.outcomes.get((d["delivery_id"], request["success_event"]), ()), cutoff)
               for d in deliveries]
    c.refs.update(r["report_id"] for r in reports if r)
    c.spend = sum((decimal(d["spend_usd"]) for d in deliveries), Decimal(0))
    if (reports and all(settled(r, ("count",), cutoff) for r in reports)
            and len({r["measurement_definition"] for r in reports}) == 1):
        c.count = sum(r["count"] for r in reports)
    if c.count is None or c.spend <= 0:
        c.unknown.append("missing comparable confirmed outcome or spend evidence")
    elif c.count <= 0:
        c.blockers.append("zero confirmed qualifying outcomes")

    configured_metrics = [(request["secondary_metric"], "percent", request["secondary_operator"],
                           decimal(request["secondary_limit_pct"]))]
    configured_metrics.extend((r["metric"], r["unit"], r["operator"], decimal(r["limit"]))
                              for r in rules if r["kind"] == "metric_limit")
    for index, (metric, unit, operator, limit) in enumerate(configured_metrics):
        result, refs = secondary_evidence(source, deliveries, metric, cutoff, unit)
        c.refs.update(refs)
        c.safety.append((operator, result))
        if index == 0:
            c.rate = result
        if result is None:
            c.unknown.append(f"missing settled {metric} evidence")
        elif not OPERATORS[operator](result, limit):
            c.blockers.append(f"{metric} violates {operator} {limit} ({result:.4g})")

    for rule in rules:
        if rule["kind"] == "minimum_confirmed_outcomes" and c.count is not None and c.count < rule["limit"]:
            c.blockers.append(f"{c.count} confirmed outcomes below required minimum {rule['limit']}")
        if rule["kind"] == "allocation_restriction":
            actual = ad_id if rule["dimension"] == "ad_id" else scope.get(rule["dimension"])
            if actual is None:
                c.unknown.append(f"unknown {rule['dimension']} for allocation restriction")
            elif (str(actual).casefold() in {v.casefold() for v in rule["values"]}) != (rule["mode"] == "allow"):
                c.blockers.append(f"{rule['dimension']} violates a request allocation restriction")

    if c.count is not None and c.spend > 0:
        objective = request["objective"]
        efficiency = decimal(c.count) / c.spend
        if objective == "cost_per_outcome" and c.count:
            c.primary, c.score = c.spend / c.count, efficiency
        elif objective == "max_confirmed_outcomes":
            c.primary, c.score = decimal(c.count), efficiency
        elif objective == "net_value":
            price, contribution, incentive, terms = booking_economics(request, rules, ad_id, limits)
            c.refs.update(r["source_id"] for r in terms)
            if contribution is None:
                c.unknown.append("missing or ambiguous signed contribution terms")
            elif price is not None:
                c.projected = int(price * c.count // c.spend)
                c.primary = c.score = c.projected * (contribution - incentive) - price
            else:
                c.primary = c.count * (contribution - incentive) - c.spend
                c.score = c.primary / c.spend
            if c.primary is not None and c.primary <= 0:
                c.blockers.append("nonpositive net value")
        if c.capacity is not None and c.count > 0:
            if reservation:
                projected = int(budget * c.count // c.spend)
                if projected > c.capacity:
                    c.blockers.append(f"projected {projected} outcomes exceed fulfillment capacity {c.capacity}")
            else:
                c.cap = min(c.cap, c.capacity * c.spend / c.count)
                if c.cap + EPSILON < CENT:
                    c.blockers.append("fulfillment capacity cannot support one cent of spend")
    return c


def audit(request, row, trace, source):
    failures, review = [], []
    case_id = request["case_id"]
    cutoff = request["as_of"]
    budget = decimal(request["budget_usd"])
    remainder = decimal(row["unallocated_budget_usd"])
    scopes, deliveries = source.case(request)
    groups = defaultdict(list)
    for delivery in deliveries:
        groups[delivery["scope_id"], delivery["ad_id"]].append(delivery)
    by_scope = {scope["scope_id"]: scope for scope in scopes}
    brief = source.briefs.get(request["campaign_id"], "")
    rules = allocation_rules(request, brief, scopes)
    ambiguous = unresolved_rollout(request, rules)
    if ambiguous or not brief:
        review.append("Review unresolved rollout wording or missing campaign brief.")
    reservation = any(r["kind"] == "full_budget_reservation" for r in rules)
    slot_limit = min((int(r["limit"]) for r in rules if r["kind"] == "maximum_allocations"), default=math.inf)
    if reservation:
        slot_limit = min(1, slot_limit)
    candidates = {key: evaluate_candidate(request, source, by_scope[key[0]], key[1], ds, rules, reservation)
                  for key, ds in groups.items()}
    if any(s["eligible"] and not any(key[0] == s["scope_id"] for key in candidates) for s in scopes):
        review.append("An eligible scope has no delivery evidence at the cutoff.")
    if not scopes:
        review.append("No case scope evidence available.")

    allocations = row["allocations_json"]
    funded, scope_spend = {}, defaultdict(Decimal)
    refs = {r["source_id"] for r in row["evidence_refs_json"] if r.get("detail")}
    metrics = {(m["scope"]["scope_id"], m["ad_variant_id"]): m for m in row["decision_metrics_json"]}
    if row["case_id"] != case_id or remainder < 0 or abs(
            sum(decimal(a["allocation_usd"]) for a in allocations) + remainder - budget) >= CENT:
        failures.append("Case ID or rollout and balance do not reconcile.")
    if len(allocations) > slot_limit:
        failures.append("Allocation count exceeds the request limit.")
    for allocation in allocations:
        key = allocation["scope"]["scope_id"], allocation["ad_variant_id"]
        amount = decimal(allocation["allocation_usd"])
        if key in funded or amount <= 0:
            failures.append(f"Duplicate or nonpositive allocation for {key[1]}/{key[0]}.")
        funded[key] = amount
        scope_spend[key[0]] += amount
        if reservation and amount != budget:
            failures.append("Reservation must fund a complete full-budget placement.")
        scope = by_scope.get(key[0])
        if not scope or scope["eligible"] == 0:
            failures.append(f"Ineligible funded scope {key[0]}.")
            continue
        if scope["max_spend_usd"] is not None and scope_spend[key[0]] > decimal(scope["max_spend_usd"]) + EPSILON:
            failures.append(f"Scope spend cap exceeded for {key[0]}.")
        c = candidates.get(key)
        if c is None:
            ad = source.ads.get(key[1])
            if ad and (ad["ad_source"] != "campaign" or ad["campaign_id"] != request["campaign_id"]):
                failures.append(f"Ineligible funded ad {key[1]}.")
            else:
                review.append(f"No delivery evidence for {key[1]}/{key[0]}.")
            continue
        failures.extend(f"{c.label}: {reason}." for reason in c.blockers)
        review.extend(f"{c.label}: {reason}." for reason in c.unknown)
        if (c.capacity is not None and not reservation and c.count is not None and c.spend > 0 and
                amount * c.count > c.capacity * c.spend + EPSILON):
            failures.append(f"{c.label}: projected fulfillment exceeds remaining capacity {c.capacity}.")
        if amount > c.cap + EPSILON:
            failures.append(f"{c.label}: allocation exceeds feasible spend cap ${c.cap:.2f}.")
        missing = c.refs - refs
        if missing:
            review.append(f"{c.label}: missing decision citations ({', '.join(sorted(missing))}).")
        metric = metrics.get(key)
        if metric is None:
            review.append(f"{c.label}: missing published decision metrics.")
            continue
        for kind, expected in (("primary", c.primary), ("secondary", c.rate)):
            reported = metric.get(kind, {}).get("value")
            if expected is not None and reported is None:
                review.append(f"{c.label}: missing published {kind} value.")
            elif expected is not None and not math.isclose(float(expected), reported, abs_tol=0.0001):
                failures.append(f"{c.label}: published {kind} value disagrees with raw evidence.")
        if reservation and c.projected is not None and metric.get("forecast", {}).get("projected_outcomes") != c.projected:
            failures.append(f"{c.label}: published reservation forecast disagrees with raw evidence.")

    if remainder >= CENT and not allocations and not ambiguous and slot_limit > 0:
        feasible = [c for c in candidates.values()
                    if not c.blockers and not c.unknown and c.score is not None and c.score > 0 and c.cap >= CENT]
        if feasible:
            c = max(feasible, key=lambda candidate: candidate.score)
            failures.append(f"Unsupported full budget hold: {c.label} could accept up to ${c.cap:.2f}.")
    if remainder >= CENT:
        for key, c in candidates.items():
            if c.blockers or not c.unknown or (key not in funded and len(funded) >= slot_limit):
                continue
            scope = by_scope[c.scope_id]
            scope_room = (decimal(scope["max_spend_usd"]) - scope_spend[c.scope_id]
                          if scope["max_spend_usd"] is not None else budget)
            if min(c.cap - funded.get(key, 0), scope_room, remainder) >= (budget if reservation else CENT):
                review.append(f"Cannot establish whether retaining budget is justified for {c.label}: "
                              f"{'; '.join(c.unknown)}.")
        if not funded and candidates and all(c.blockers for c in candidates.values()):
            for c in candidates.values():
                if c.refs - refs and by_scope[c.scope_id]["eligible"]:
                    review.append(f"Missing decision citations supporting the hold for {c.label}.")
        if funded and not ambiguous:
            for key, c in candidates.items():
                if c.blockers or c.unknown or c.score is None or c.score <= 0:
                    continue
                if key not in funded and len(funded) >= slot_limit:
                    continue
                scope_cap = by_scope[c.scope_id]["max_spend_usd"]
                available = min(c.cap - funded.get(key, 0),
                                decimal(scope_cap) - scope_spend[c.scope_id] if scope_cap is not None else budget,
                                remainder)
                if available >= (budget if reservation else CENT):
                    failures.append(f"Unsupported budget hold: {c.label} can accept another ${available:.2f}.")
                    break

    if not ambiguous:
        for key, amount in funded.items():
            chosen = candidates.get(key)
            if not chosen or chosen.blockers or chosen.unknown or chosen.score is None:
                continue
            for other_key, alternative in candidates.items():
                if (other_key == key or alternative.blockers or alternative.cap - funded.get(other_key, 0) + EPSILON < amount
                        or (alternative.scope_id != chosen.scope_id and not reservation)):
                    continue
                if alternative.score is not None and alternative.score < chosen.score - EPSILON:
                    continue
                if alternative.unknown or alternative.score is None:
                    review.append(f"Cannot compare {chosen.label} with {alternative.label}: "
                                  f"{'; '.join(alternative.unknown)}.")
                    continue
                checks = [(operator, value, other) for (operator, value), (_, other)
                          in zip(chosen.safety, alternative.safety, strict=True)]
                if (all(OPERATORS[operator](other, value) for operator, value, other in checks)
                        and (alternative.score > chosen.score + EPSILON or
                             any(other != value for _, value, other in checks))):
                    failures.append(f"{chosen.label} is dominated by feasible {alternative.label} at the same spend.")
                    break

    audit_citations(request, row, source, scopes, deliveries, refs, failures, review)
    if trace.get("test_feasibility_unresolved"):
        review.append("Check unresolved requested test pricing, timing, or capacity.")
    question = request["question"]
    if re.search(r"\b(?:propose|design|recommend|plan) (?:an? |the )?(?:follow.up |new )?(?:A/B )?test\b",
                 question, re.I) and not any(c["status"] == "proposed" for c in row["comparisons_json"]):
        review.append("Check the requested test design.")
    if re.search(r"\b(?:draft|write|create) (?:an? |the )?(?:new )?(?:creative brief|ad copy|headline)\b",
                 question, re.I) and not row["creative_recommendations_json"]:
        review.append("Check the requested creative deliverable.")
    if failures or review:
        return ("FAIL" if failures else "REVIEW"), " ".join(dict.fromkeys(failures + review))
    relevant = [c for key, c in candidates.items()
                if key in funded or (not funded and by_scope[c.scope_id]["eligible"] and c.blockers)]
    checked = sorted({ref for candidate in relevant for ref in candidate.refs
                      if ref.startswith(("outcome-report_", "secondary-report_", "ad-limit_"))})
    reason = "Raw evidence supports the allocation or budget hold under the verified request constraints."
    if checked:
        reason += f" Checked {', '.join(checked[:6])}."
    return "PASS", reason


def audit_citations(request, row, source, scopes, deliveries, refs, failures, review):
    if not refs:
        review.append("No decision evidence citations were published.")
        return
    cutoff = request["as_of"]
    scope_ids = {scope["scope_id"] for scope in scopes}
    all_deliveries = [d for scope_id in scope_ids for d in source.deliveries.get((scope_id,), ())]
    available = {request["case_id"], request["campaign_id"], *scope_ids}
    future = set()
    completed = set()
    delivery_ids = {d["delivery_id"] for d in all_deliveries}
    visible_ids = {d["delivery_id"] for d in deliveries}
    for delivery in all_deliveries:
        ids = available if delivery["delivery_id"] in visible_ids else future
        ids.update((delivery["delivery_id"], delivery["ad_id"]))
        if asset := source.ads.get(delivery["ad_id"], {}).get("media_path"):
            ids.add(asset)
    for index in (source.outcomes, source.secondary):
        for (delivery_id, _), reports in index.items():
            if delivery_id not in delivery_ids:
                continue
            for report in reports:
                ids = available if delivery_id in visible_ids and report["reported_on"] <= cutoff else future
                ids.add(report["report_id"])
    for (scope_id, _), records in source.limits.items():
        if scope_id in scope_ids:
            for record in records:
                ids = available if max(record["effective_on"], record["reported_on"]) <= cutoff else future
                ids.add(record["limit_id"])
    for delivery_id in delivery_ids:
        for segment in source.segments.get((delivery_id,), ()):
            if "segment_report_id" in segment:
                ids = available if delivery_id in visible_ids and segment.get("reported_on", "") <= cutoff else future
                ids.add(segment["segment_report_id"])
        for arm in source.comparisons.get((delivery_id,), ()):
            comparison_id = arm["comparison_id"]
            complete = all(r["reported_on"] <= cutoff and r["delivery_id"] in visible_ids
                           for r in source.arms[(comparison_id,)])
            (available if complete else future).add(comparison_id)
            if complete:
                completed.add(comparison_id)
    for comparison in row["comparisons_json"]:
        if comparison["status"] != "analyzed":
            continue
        comparison_id = comparison["comparison_id"]
        if comparison_id not in completed:
            review.append(f"No cutoff-eligible case records verify comparison {comparison_id}.")
        elif set(comparison["arms"]) != {r["arm_id"] for r in source.arms[(comparison_id,)]}:
            failures.append(f"Published comparison arms disagree with {comparison_id}.")
    if late := refs & (future - available):
        failures.append(f"Citations unavailable at cutoff: {', '.join(sorted(late))}.")
    unrelated = refs - available - future
    if unrelated:
        review.append(f"Unrelated or unverified citations: {', '.join(sorted(unrelated))}.")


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
