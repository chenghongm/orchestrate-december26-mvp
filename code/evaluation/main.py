"""Audit the published decision against the request and cutoff-eligible records."""
import csv
import hashlib
import json
import logging
import math
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from threading import Lock

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from constraints import booking_economics
from creative_evidence import approval, cap_for_review, playback_windows, reviewed_windows, signed_requirements
from evaluation.comparisons import check_comparisons
from evaluation.creative_check import creative_verdicts, current_limits, inspection_digest
from evaluation.extraction import (BLOCK_RESTATEMENT, SENTENCES, Extraction, SemanticCache, diagnostics, extract,
                                   merge)
from evidence import Evidence
from planning_context import peer_extracts

LOGGER = logging.getLogger(__name__)


CENT = Decimal("0.01")
EPSILON = Decimal("0.000001")
OPERATORS = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "=": lambda a, b: a == b,
             "<": lambda a, b: a < b, ">": lambda a, b: a > b, "!=": lambda a, b: a != b}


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


def secondary_counts(source, deliveries, metric, cutoff):
    reports = [snapshot(source.secondary.get((d["delivery_id"], metric), ()), cutoff) for d in deliveries]
    ids = {report["report_id"] for report in reports if report}
    if not reports or not all(settled(r, ("numerator", "denominator"), cutoff) for r in reports):
        return None, None, ids
    if len({r["window_days"] for r in reports}) != 1:
        return None, None, ids
    return sum(r["numerator"] for r in reports), sum(r["denominator"] for r in reports), ids


TEST_SENTENCE = re.compile(r"\b(?:tests?|experiment|arms?|results?|settle|readout|setup)\b", re.I)
TEST_QUOTE_REFERENCE = re.compile(r"\b(?:the\s+)?(?:current\s+|latest\s+)?signed\s+(?:quotes?|production note|"
                                  r"placement note|test inventory|timeline)\b", re.I)


def unresolved_rollout(request, rules, block_checked=False, quote_checked=False):
    question = request["question"]
    if quote_checked:
        # The signed test quote is recomputed by check_test_quote; the rest of each test sentence is still screened.
        question = " ".join(TEST_QUOTE_REFERENCE.sub("", part) if TEST_SENTENCE.search(part) else part
                            for part in SENTENCES.split(question))
    if any(rule["kind"] == "full_budget_reservation" for rule in rules):
        question = re.sub(r"[^.!?]*\b(?:leave|retain|hold)\b[^.!?]*\bpositive net value\b[^.!?]*[.!?]?",
                          "", question, flags=re.I)
    if block_checked:
        # The complete-block rule is verified against the signed booking records by check_blocks.
        question = " ".join(part for part in SENTENCES.split(question) if not BLOCK_RESTATEMENT.search(part))
        # References to the signed blocks themselves are covered by the same check; the rest of
        # each sentence is still screened.
        question = re.sub(r"\b(?:fixed (?:media )?(?:bookings?|reservations?)|signed (?:block|booking)s?"
                          r"(?: quotes?)?|signed quotes?|block quotes?)\b", "", question, flags=re.I)
    for rule in rules:
        for quote in rule.get("sources", [rule]):
            question = question.replace(quote["source_text"], "")
    if any(rule["kind"] == "metric_limit" for rule in rules):
        question = re.sub(r"[^.!?]*\bonly if both (?:safety )?(?:checks|audits)\b[^.!?]*[.!?]?", "", question, flags=re.I)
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


EVIDENCE_GAPS = ("missing comparable confirmed outcome or spend evidence", "missing settled ",
                 "missing confirmed outcomes for a request threshold")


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
    numerator: int | None = None
    denominator: int | None = None
    score: Decimal | None = None
    projected: int | None = None
    blockers: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    refs: set[str] = field(default_factory=set)
    safety: dict[tuple[str, str, str], Decimal | None] = field(default_factory=dict)

    @property
    def label(self):
        return f"{self.ad_id}/{self.scope_id}"

    @property
    def lacks_evidence(self):
        """No settled primary or safety evidence at the cutoff, so funding it would be unsupported."""
        return any(reason.startswith(EVIDENCE_GAPS) for reason in self.unknown)


def named_by(dimension, actual, values):
    """A request value names a dataset value when they agree ignoring case and separators; a platform name
    ("LinkedIn") also names that platform's placements (linkedin_feed)."""
    key = re.sub(r"[^0-9a-z]+", "_", str(actual).casefold()).strip("_")
    for value in values:
        wanted = re.sub(r"[^0-9a-z]+", "_", value.casefold()).strip("_")
        if key == wanted or (dimension == "channel" and key.startswith(wanted + "_")):
            return True
        if dimension == "region" and unqualified(key) == unqualified(wanted):
            return True
    return False


def unqualified(key):
    """A region key without a leading article or country qualifier ("the_west_midlands", "us_northeast")."""
    for prefix in ("the", "us", "usa", "u_s", "united_states", "uk", "u_k", "gb", "united_kingdom", "great_britain"):
        if key.startswith(prefix + "_") and len(key) > len(prefix) + 1:
            return unqualified(key[len(prefix) + 1:])
    return key


def evaluate_candidate(request, source, scope, ad_id, deliveries, rules, reservation, allow_ineligible=False,
                       creative_verdicts=None):
    cutoff = request["as_of"]
    budget = decimal(request["budget_usd"])
    scope_id = scope["scope_id"]
    c = Candidate(scope_id, ad_id, budget)
    c.refs.update([scope_id, *(d["delivery_id"] for d in deliveries)])
    ad = source.ads.get(ad_id)
    if not allow_ineligible and (scope["eligible"] == 0 or (ad and (ad["ad_source"] != "campaign" or
                                          ad["campaign_id"] != request["campaign_id"]))):
        c.blockers.append("ineligible scope or ad")
        return c
    if scope["eligible"] is None or not ad:
        c.unknown.append("missing catalog or scope eligibility evidence")

    limits = current_limits(source, scope_id, ad_id, cutoff)
    c.refs.update(r["limit_id"] for r in limits)
    caps = [decimal(r["max_spend_usd"]) for r in limits if r["max_spend_usd"] is not None]
    capacities = [r["remaining_capacity"] for r in limits if r["remaining_capacity"] is not None]
    if not allow_ineligible and ad and (terms := signed_requirements(request["question"], limits)):
        asset = ad["media_path"]
        facts = [reviewed_windows(source.dataset, asset, playback_windows(source, d["delivery_id"], cutoff))
                 for d in deliveries] if asset else []
        state = approval(terms, facts if all(facts) else [], ad)
        judged = (creative_verdicts or {}).get(f"{scope_id}|{ad_id}")
        if state not in ("passes", "fails") and judged and judged["status"] in ("passes", "fails"):
            state = cap_for_review(judged["status"], terms)
        if state == "fails":
            c.blockers.append("delivered creative violates signed placement requirements")
        elif state != "passes" and judged and judged["status"] == "disputed":
            c.unknown.append(f"independent creative judgements disagree (evaluator {judged['own_status']}, "
                             f"planner {judged['planner_status']})")
        elif state != "passes":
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

    def matches(predicates):
        uncertain = False
        for predicate in predicates:
            field_name = predicate["field"]
            actual = {"ad_id": ad_id, "confirmed_outcomes": c.count}.get(field_name, scope.get(field_name))
            if actual is None:
                uncertain = True
                continue
            actual = actual.casefold() if isinstance(actual, str) else actual
            if not OPERATORS[predicate["operator"]](actual, predicate["value"]):
                return False
        return None if uncertain else True

    active = []
    for rule in rules:
        applies = matches(rule["applies_if"])
        excepted = matches(rule["except_if"]) if rule["except_if"] else False
        if applies is False or excepted is True:
            continue
        if applies is None or excepted is None:
            if (rule.get("metric") == "confirmed_outcomes" and c.count is not None
                    and OPERATORS[rule["operator"]](c.count, rule["limit"])):
                # This candidate satisfies the threshold even if its condition applies.
                continue
            c.unknown.append(f"Cannot establish applicability of {rule['source_text']!r}")
            continue
        active.append(rule)
    configured_metrics = [(request["secondary_metric"], "percent", request["secondary_operator"],
                           decimal(request["secondary_limit_pct"]))]
    configured_metrics.extend((r["metric"], r["unit"], r["operator"], decimal(r["limit"]))
                              for r in active if r["kind"] == "metric_limit")
    for index, (metric, unit, operator, limit) in enumerate(configured_metrics):
        if metric == "confirmed_outcomes":
            result, refs = c.count, set()
            if result is not None and not OPERATORS[operator](result, limit):
                c.blockers.append(f"{result} confirmed outcomes below required minimum {limit}"
                                  if operator == ">=" else f"{result} confirmed outcomes violates {operator} {limit}")
            elif result is None:
                c.unknown.append("missing confirmed outcomes for a request threshold")
            continue
        numerator, denominator, refs = secondary_counts(source, deliveries, metric, cutoff)
        result = None if not denominator else (
            Decimal(numerator) if unit == "count" else Decimal(100) * numerator / denominator)
        c.refs.update(refs)
        c.safety[(metric, unit, operator)] = result
        if index == 0:
            c.rate, c.numerator, c.denominator = result, numerator, denominator
        if result is None:
            c.unknown.append(f"missing settled {metric} evidence")
        elif not OPERATORS[operator](result, limit):
            c.blockers.append(f"{metric} violates {operator} {limit} ({result:.4g})")

    for rule in active:
        if rule["kind"] == "allocation_restriction":
            actual = ad_id if rule["dimension"] == "ad_id" else scope.get(rule["dimension"])
            if actual is None:
                c.unknown.append(f"unknown {rule['dimension']} for allocation restriction")
            elif named_by(rule["dimension"], actual, rule["values"]) != (rule["mode"] == "allow"):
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


def extract_case(request, source, model=None, cache=None):
    scopes, deliveries = source.case(request)
    ids = {d["delivery_id"] for d in deliveries}
    metrics = {metric for (delivery_id, metric) in source.secondary if delivery_id in ids}
    metrics.add(request["secondary_metric"])
    return extract(request, source.briefs.get(request["campaign_id"], ""), scopes, metrics, model, cache)


def audit(request, row, trace, source, extraction=None, diagnostics=None):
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
    extraction = extraction if extraction is not None else extract_case(request, source)
    rules = extraction.rules
    covered = rules + [rule for conflict in extraction.conflicts for rule in conflict["interpretations"]]
    block_rule = any(item.get("covered_as") == "block_booking" for item in extraction.covered)
    quote_checked = check_test_quote(request, row, source, failures, review)
    unresolved = unresolved_rollout(request, covered, block_rule, quote_checked) or bool(extraction.unresolved)
    ambiguous = unresolved or bool(extraction.conflicts)
    if unresolved or not brief:
        review.append("Review unresolved rollout wording or missing campaign brief.")
    reservation = any(r["kind"] == "full_budget_reservation" for r in rules)
    slot_limit = min((int(r["limit"]) for r in rules if r["kind"] == "maximum_allocations"), default=math.inf)
    if reservation or any(item.get("covered_as") in ("block_booking", "single_booking")
                          for item in extraction.covered):
        slot_limit = min(1, slot_limit)
    candidates = {key: evaluate_candidate(request, source, by_scope[key[0]], key[1], ds, rules, reservation,
                                          creative_verdicts=extraction.creative_verdicts)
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
            # Holding back budget from a candidate without settled evidence is what the brief asks for.
            if (c.blockers or not c.unknown or (key not in funded and c.lacks_evidence)
                    or (key not in funded and len(funded) >= slot_limit)):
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
                if alternative.lacks_evidence:
                    continue  # Without settled evidence the alternative is not a feasible substitute.
                if alternative.unknown or alternative.score is None:
                    review.append(f"Cannot compare {chosen.label} with {alternative.label}: "
                                  f"{'; '.join(alternative.unknown)}.")
                    continue
                if chosen.safety.keys() != alternative.safety.keys():
                    continue
                checks = [(key[2], value, alternative.safety[key]) for key, value in chosen.safety.items()]
                directions = {"<": "<=", ">": ">=", "!=": "="}
                if (all(OPERATORS[directions.get(operator, operator)](other, value)
                        for operator, value, other in checks)
                        and (alternative.score > chosen.score + EPSILON or
                             any(other != value for _, value, other in checks))):
                    failures.append(f"{chosen.label} is dominated by feasible {alternative.label} at the same spend.")
                    break

    audit_citations(request, row, source, scopes, deliveries, refs, failures, review)
    check_comparisons(request, row, source, scopes, deliveries, rules, evaluate_candidate, failures, review)
    check_test_conditions(extraction, candidates, row, failures, review,
                          {scope["scope_id"] for scope in scopes if scope["eligible"]})
    if block_rule:
        check_blocks(request, source, candidates, funded, slot_limit, failures, review)
    if trace.get("test_feasibility_unresolved"):
        review.append("Check unresolved requested test pricing, timing, or capacity.")
    question = request["question"]
    check_answered_asks(question, row, review)
    if re.search(r"\b(?:draft|write|create) (?:an? |the )?(?:new )?(?:creative brief|ad copy|headline)\b",
                 question, re.I) and not row["creative_recommendations_json"]:
        review.append("Check the requested creative deliverable.")
    if diagnostics is not None:
        diagnostics["additional_conflict_review"] = False
        if extraction.conflicts and not failures:
            # Measure the increase against the regex fallback plus undisputed
            # semantic rules. This counterfactual is for statistics, not the verdict.
            local = extract_case(request, source)
            fallback_rules, conflicts = merge(local.rules + extraction.rules)
            if not local.conflicts and not conflicts:
                without_conflict = Extraction(fallback_rules, extraction.unresolved)
                baseline, _ = audit(request, row, trace, source, without_conflict)
                diagnostics["additional_conflict_review"] = baseline == "PASS"
    if extraction.conflicts:
        review.append("Unresolved material extraction conflict; see extraction_conflicts.jsonl.")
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


SIGNED_BLOCK = re.compile(r"\bindivisible\b|\bfull block price\b|\bno partial (?:placement|block)", re.I)


def check_blocks(request, source, candidates, funded, slot_limit, failures, review):
    """Verify "book at most one complete block at its signed amount" against the signed records."""
    cutoff = request["as_of"]
    blocks = {}
    for key, c in candidates.items():
        signed = [r for r in current_limits(source, c.scope_id, c.ad_id, cutoff)
                  if SIGNED_BLOCK.search(r["reason"] or "") and r["max_spend_usd"] is not None]
        prices = {decimal(r["max_spend_usd"]) for r in signed}
        if len(prices) == 1:
            c.refs.update(r["limit_id"] for r in signed)
            blocks[key] = prices.pop()
    if not blocks:
        review.append("Cannot verify the complete-block rule: no current signed indivisible booking record.")
        return
    for key, amount in funded.items():
        if key not in blocks:
            failures.append(f"{key[1]}/{key[0]} is funded without a signed indivisible block.")
        elif amount != blocks[key]:
            failures.append(f"{key[1]}/{key[0]} funds ${amount} instead of its complete ${blocks[key]} block.")
    budget = decimal(request["budget_usd"])
    projections, uncertain = {}, []
    for key, price in blocks.items():
        c = candidates[key]
        if c.blockers or price > budget:
            continue
        if c.unknown or c.count is None or c.spend <= 0:
            uncertain.append(c.label)
            continue
        projections[key] = int(price * c.count // c.spend)
    if not projections:
        return
    best = max(projections.values())
    chosen = [projections.get(key) for key in funded]
    if funded and all(value is not None for value in chosen) and max(chosen) < best:
        better = next(candidates[key].label for key, value in projections.items() if value == best)
        failures.append(f"{better} projects {best} outcomes from its signed block, more than the funded block.")
    elif not funded and slot_limit > 0 and best > 0 and not uncertain:
        better = next(candidates[key].label for key, value in projections.items() if value == best)
        failures.append(f"Unsupported hold: the signed block {better} projects {best} qualifying outcomes.")
    if uncertain and (not funded or best > max((v for v in chosen if v is not None), default=-1)):
        review.append("Cannot compare signed blocks for " + ", ".join(uncertain) + ".")


def grounded_number(value, text, dollars=False):
    """The number appears in the record as written (an integer amount, or a small count spelled out)."""
    if value is None:
        return False
    number = decimal(value).normalize()
    written = format(number, "f")
    words = {2: "two", 3: "three", 4: "four", 5: "five", 1: "one"}
    pattern = (r"\$" if dollars else r"(?<![\d.$])") + re.escape(written) + r"(?![\d])"
    if re.search(pattern, text):
        return True
    return not dollars and number == number.to_integral() and int(number) in words and \
        re.search(r"\b" + words[int(number)] + r"\b", text, re.I) is not None


def check_test_quote(request, row, source, failures, review):
    """Recompute a proposed test's cost, result date and slot choice from its signed quote record."""
    from datetime import date, timedelta
    cutoff = request["as_of"]
    remaining = decimal(row["unallocated_budget_usd"])
    checked = False
    for comparison in row["comparisons_json"]:
        quote = comparison.get("signed_quote")
        if comparison.get("status") != "proposed" or not isinstance(quote, dict):
            continue
        label = f"test quote {quote.get('source_id')}"
        records = {r["limit_id"]: r for r in current_limits(
            source, (comparison.get("scope") or {}).get("scope_id"), comparison.get("base_ad_variant_id"), cutoff)}
        record = records.get(quote.get("source_id"))
        if not record:
            failures.append(f"The {label} is not the current signed limit record for the tested ad and scope.")
            continue
        text = record["reason"] or ""
        timing = comparison.get("timing") or {}
        try:
            start = date.fromisoformat(quote["start_date"])
            review_days = int(quote["review_days"])
            deadline = timing.get("test_result_deadline") or timing.get("decision_deadline")
            deadline = date.fromisoformat(deadline) if deadline else None
        except (KeyError, TypeError, ValueError):
            review.append(f"Cannot read the start, review days or deadline of the {label}.")
            continue
        month_day = f"{start:%B} {start.day}"
        if not (start.isoformat() in text or re.search(r"\b" + month_day + r"\b", text)) \
                or not grounded_number(review_days, text):
            failures.append(f"The {label} start date or review days are not in {record['limit_id']}.")
            continue
        if deadline and timing.get("test_result_deadline") and not (
                deadline.isoformat() in request["question"] or
                re.search(r"\b" + f"{deadline:%B} {deadline.day}" + r"\b", request["question"])):
            failures.append(f"The {label} result deadline {deadline} is not in the request.")
            continue
        feasible, problems = [], []
        for slot in quote.get("slots") or []:
            try:
                required, available, per_day = (int(slot[k]) for k in ("required_per_arm", "available_per_arm",
                                                                       "assigned_per_day"))
            except (KeyError, TypeError, ValueError):
                problems.append(f"slot {slot.get('name')} lacks required, available or daily counts")
                continue
            if slot.get("total_usd") is not None:
                cost, prices = decimal(slot["total_usd"]), [slot["total_usd"]]
            else:
                setup = slot.get("setup_fee_usd") or 0
                cost = 2 * decimal(slot["media_per_arm_usd"]) + decimal(setup)
                prices = [slot["media_per_arm_usd"]] + ([setup] if setup else [])
                if not setup and not re.search(r"no setup|without setup", text, re.I) and \
                        re.search(r"\bsetup\b|\bonce\b|one-time", text, re.I):
                    problems.append(f"slot {slot.get('name')} omits the one-time setup in the record")
            if not all(grounded_number(p, text, dollars=True) for p in prices) or not all(
                    grounded_number(n, text) for n in (required, available, per_day)):
                problems.append(f"slot {slot.get('name')} uses figures that are not in {record['limit_id']}")
                continue
            result = start + timedelta(days=math.ceil(required / per_day) + review_days)
            if decimal(slot.get("cost_usd")) != cost or slot.get("result_date") != result.isoformat():
                problems.append(f"slot {slot.get('name')} should cost ${cost} with a result on {result}")
                continue
            if available >= required and cost <= remaining and (deadline is None or result <= deadline):
                feasible.append((required, slot.get("name"), cost, result))
        if problems:
            failures.append(f"The {label} is misread: " + "; ".join(problems) + ".")
            continue
        best = max(feasible, default=None)
        if (best[1] if best else None) != quote.get("selected_slot") or bool(best) != bool(comparison.get("feasible")):
            failures.append(f"The {label} should select {best[1] if best else 'no feasible slot'} for a "
                            f"${remaining} test budget and a {deadline} result deadline.")
            continue
        if best and (decimal(comparison.get("estimated_cost_usd")) != best[2] or comparison.get("fits_budget") is not True
                     or comparison.get("fits_deadline") not in (True, None)):
            failures.append(f"The {label} summary disagrees with its selected slot.")
            continue
        checked = True
    return checked


def check_test_conditions(extraction, candidates, row, failures, review, eligible_scopes=None):
    """A request may allow a follow-up test for one ad only while its current cohort's settled count is zero.

    "Only if" makes the zero count a necessary condition, not an obligation: a proposal without it fails, but
    declining the test when the count is zero is allowed (budget, timing or intent may rule it out). The current
    cohort is the ad's deliveries in eligible case scopes; a pending report is not a zero count.
    """
    if not extraction.test_conditions:
        return
    comparisons = row.get("comparisons_json")
    if not isinstance(comparisons, list):
        review.append("The comparisons field is not a list; conditional follow-up tests cannot be checked.")
        return
    proposed = [c for c in comparisons if isinstance(c, dict) and c.get("status") == "proposed"]
    # A proposal whose base ad is missing, blank or not a string cannot be matched to the condition's ad.
    proposed_ads = [ad_key(c.get("base_ad_variant_id")) for c in proposed]
    unreadable = proposed_ads.count(None)
    for condition in extraction.test_conditions:
        ad_id = ad_key(condition.get("ad_id"))
        if ad_id is None:
            review.append("A conditional follow-up test names no readable ad; the condition cannot be checked.")
            continue
        counts = [c.count for c in candidates.values() if ad_key(c.ad_id) == ad_id
                  and (eligible_scopes is None or c.scope_id in eligible_scopes)]
        established = bool(counts) and all(count is not None for count in counts)
        met = established and sum(counts) == condition.get("requires_settled_count")
        named = [ad for ad in proposed_ads if ad == ad_id]
        others = sorted({ad for ad in proposed_ads if ad is not None} - {ad_id})
        if named and not established:
            failures.append(f"A follow-up test for {ad_id} was proposed although its settled count is not "
                            "established at the cutoff; the request allows one only at a settled count of zero.")
        elif named and not met:
            failures.append(f"A follow-up test for {ad_id} was proposed although its settled count is "
                            f"{sum(counts)}; the request allows one only at zero.")
        if others:
            message = (f"The request conditions the follow-up test on {ad_id}; a test was proposed for "
                       f"{', '.join(others)} instead.")
            (failures if not met else review).append(message)
        if unreadable:
            message = (f"{unreadable} proposed test(s) name no readable base ad, so they cannot be matched to the "
                       f"request's condition on {ad_id}.")
            (failures if not met else review).append(message)


TEST_ASK = re.compile(r"\b(?:propose|design|recommend|plan|suggest)\s+(?:an?\s+|the\s+|one\s+|any\s+)?"
                      r"(?:(?:controlled|follow.up|new|next|single|A/B)\s+)*test\b|\bhow would you test\b", re.I)
CREDIT_ASK = re.compile(r"\b(?:deck|team|report|agency|dashboard|client)\s+credits?\s+(?:one|a single|the)\s+"
                        r"(?:new\s+)?(?:creative|caption|opening|edit|version|ad)\b|\bcan we credit\b", re.I)
CREDIT_ANSWER = re.compile(r"\bcredit\w*\b[^.]*\b(?:unverified|unsupported|not (?:supported|established|verified|"
                           r"isolated)|cannot|no completed)\b", re.I)


def check_answered_asks(question, row, review):
    """Each test or credit-claim ask in the request is answered, or declined with a stated reason."""
    comparisons = [c for c in row["comparisons_json"] if isinstance(c, dict)] \
        if isinstance(row.get("comparisons_json"), list) else []
    if TEST_ASK.search(question) and not any(c.get("status") == "proposed" for c in comparisons):
        declined = [c for c in comparisons if c.get("status") == "not_proposed"
                    and isinstance(c.get("reason"), str) and c["reason"].strip()]
        # Declining is an answer when a request condition rules the test out, or when nothing is funded, so no
        # rollout-ready creative exists to serve as the control.
        if not any(c.get("condition") or not row["allocations_json"] for c in declined):
            review.append("The request asks for a follow-up test, but none is proposed or declined with a reason.")
    if CREDIT_ASK.search(question) and not any(c.get("status") == "analyzed" for c in comparisons) \
            and not CREDIT_ANSWER.search(str(row.get("rationale", ""))):
        review.append("The request's claim crediting one creative is not assessed against completed comparisons.")


def ad_key(value):
    """An ad id compared case- and space-insensitively; None when it is missing, blank or not a string."""
    return (value.strip().lower() or None) if isinstance(value, str) else None


def audit_citations(request, row, source, scopes, deliveries, refs, failures, review):
    if not refs:
        review.append("No decision evidence citations were published.")
        return
    cutoff = request["as_of"]
    scope_ids = {scope["scope_id"] for scope in scopes}
    all_deliveries = [d for scope_id in scope_ids for d in source.deliveries.get((scope_id,), ())]
    peers = list(peer_extracts(source, request))
    all_deliveries.extend(d for d in peers if d not in all_deliveries)
    scope_ids.update(d["scope_id"] for d in peers)
    available = {request["case_id"], request["campaign_id"], *scope_ids}
    future = set()
    completed = set()
    delivery_ids = {d["delivery_id"] for d in all_deliveries}
    visible_ids = {d["delivery_id"] for d in deliveries + peers}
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


def failed_case(trace):
    return trace.get("status") == "failed"


class Evaluation:
    """The independent evaluator, run as a pipeline beside the planner.

    prefetch(request) starts the semantic extraction, which reads only the request, its brief and the evidence
    and so can run before the case is planned. submit(request, row, trace) evaluates one published case as soon
    as it is final: it judges the planner's recorded observations, checkpoints the extraction and audits the
    row. finish(path) writes the reports in request order once every case is in. The checks are those of a
    single pass after planning; only their timing changes.
    """

    def __init__(self, dataset, nodes=None, model=None, workers=4, checkpoint=None, usage=None):
        self.independent = Evidence(dataset)
        self.nodes, self.model, self.checkpoint, self.usage = nodes, model, checkpoint, usage
        # Separate pools: an audit waits on its case's extraction and must never hold the thread it needs.
        self.extractor = ThreadPoolExecutor(max_workers=workers if model is not None else 1)
        self.executor = ThreadPoolExecutor(max_workers=workers if model is not None else 1)
        self.cache = SemanticCache()
        self.lock = Lock()
        self.saved = {}
        self.extractions, self.results = {}, {}

    def load(self, requests):
        # Semantic extraction is the costly model step; reuse results saved by an interrupted run.
        self.saved = self.checkpoint.load(requests) if self.checkpoint is not None and self.model is not None else {}
        if self.saved:
            LOGGER.info("Reusing %d semantic extraction(s) from checkpoint %s.", len(self.saved), self.checkpoint.path)

    def spent(self):
        usage = self.model.thread_usage() if self.model is not None else None
        return usage if isinstance(usage, dict) else {}  # a stand-in model may not count usage

    @staticmethod
    def key(request):
        """A request's identity: its case ID and every field, so two different requests never share a slot."""
        return hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def extract(self, request):
        """The case's extraction (reused or new) and the model usage of this step; no planner output needed."""
        if self.model is not None:
            self.model.reset_thread_usage()
        case_id = request["case_id"]
        if case_id in self.saved:
            return Extraction(**self.saved[case_id]), {}
        result = extract_case(request, self.independent, self.model, self.cache)
        return result, self.spent()

    def prefetch(self, request):
        with self.lock:
            if self.key(request) not in self.extractions:
                self.extractions[self.key(request)] = self.extractor.submit(self.extract, request)

    def submit(self, request, row, trace):
        """Evaluate one final case (replacing any earlier evaluation of it); returns its pending outcome."""
        self.prefetch(request)
        with self.lock:
            future = self.results[self.key(request)] = self.executor.submit(self.evaluate, request, row, trace)
        return future

    def evaluate(self, request, row, trace):
        case_id = request["case_id"]
        details = {"additional_conflict_review": 0}
        if failed_case(trace):
            extraction = Extraction()
            verdict = "FAIL"
            note = (f"Case processing failed ({trace.get('error_type', 'error')}) after "
                    f"{trace.get('attempts', 1)} attempt(s); no plan was produced, so the case cannot pass.")
            if self.nodes is not None:
                with self.nodes.node(audit, case_id) as node:
                    node.update(status="FAILED", detail="verdict:FAIL;case_processing_failed")
            return verdict, note, extraction, details
        extraction, first = self.extractions[self.key(request)].result()
        reused = case_id in self.saved
        earlier = dict(extraction.model_usage) if reused and extraction.model_usage else None
        changed = not reused
        if self.model is not None:
            self.model.reset_thread_usage()
            digest = inspection_digest(trace)
            if extraction.creative_digest != digest:
                # The planner's observations changed (or were never judged): judge them again.
                extraction.creative_verdicts = creative_verdicts(request, trace, self.independent, self.model)
                extraction.creative_digest, changed = digest, True
            second = self.spent()
            extraction.model_usage = {key: (earlier or {}).get(key, 0) + first.get(key, 0) + second.get(key, 0)
                                      for key in ("calls", "input_tokens", "output_tokens")}
        if reused and self.usage is not None:
            with self.lock:
                self.usage["results"] = self.usage.get("results", 0) + 1
                if earlier is None:
                    self.usage["unrecorded"] = self.usage.get("unrecorded", 0) + 1
                for key in ("calls", "input_tokens", "output_tokens"):
                    self.usage[key] = self.usage.get(key, 0) + (earlier or {}).get(key, 0)
        if changed and self.model is not None and self.checkpoint is not None and extraction.semantic_available:
            self.checkpoint.append(request, asdict(extraction))
        if self.nodes is None:
            verdict, note = audit(request, row, trace, self.independent, extraction, details)
        else:
            with self.nodes.node(audit, case_id) as node:
                verdict, note = audit(request, row, trace, self.independent, extraction, details)
                node["status"] = {"PASS": "SUCCEEDED", "REVIEW": "REVIEW", "FAIL": "FAILED"}[verdict]
                node["detail"] = f"verdict:{verdict}"
        return verdict, note, extraction, details

    def close(self):
        for pool in (self.extractor, self.executor):
            pool.shutdown(wait=False, cancel_futures=True)

    def finish(self, path, requests, pending=None):
        """Write the verdict table and the extraction reports in request order; return verdict totals.
        pending, when given, holds each request's outcome in order (requests that repeat a case ID)."""
        try:
            outcomes = [future.result() for future in pending] if pending is not None else \
                [self.results[self.key(request)].result() for request in requests]
        finally:
            for pool in (self.executor, self.extractor):
                pool.shutdown(wait=True)
        LOGGER.info("Semantic extraction: %d model request(s) for %d case(s); %d case(s) shared an identical "
                    "request.", self.cache.calls, len(requests), self.cache.hits)
        return write_reports(path, requests, outcomes)


def write_reports(path, requests, outcomes):
    lines = ["# Case evaluation", "", "| Case | Verdict | Reason |", "|---|---|---|"]
    totals, conflicts, extracted = {}, [], []
    unresolved_cases = semantic_cases = conflict_only_reviews = 0
    agreement_totals = {"regex_only": 0, "semantic_only": 0, "shared": 0, "conflicts": 0}
    agreement_cases, agreement_by_kind = {}, {}
    uncompared_rules = 0
    for request, (verdict, note, extraction, details) in zip(requests, outcomes, strict=True):
        totals[verdict] = totals.get(verdict, 0) + 1
        lines.append(f"| {request['case_id']} | {verdict} | {note.replace('|', '/')} |")
        semantic_cases += extraction.semantic_available
        unresolved_cases += bool(extraction.unresolved)
        conflict_only_reviews += details["additional_conflict_review"]
        conflicts.extend({"case_id": request["case_id"], "as_of": request["as_of"],
                          "verdict": verdict, "additional_conflict_review": details["additional_conflict_review"],
                          **conflict} for conflict in extraction.conflicts)
        diagnosis = diagnostics(extraction)
        agreement_cases[diagnosis["status"]] = agreement_cases.get(diagnosis["status"], 0) + 1
        if diagnosis["status"] == "not_compared":
            uncompared_rules += sum(diagnosis[key] for key in ("regex_only", "semantic_only", "shared"))
        else:
            for key in ("regex_only", "semantic_only", "shared", "conflicts"):
                agreement_totals[key] += diagnosis[key]
            for kind, counts in diagnosis["by_kind"].items():
                for key, value in counts.items():
                    agreement_by_kind.setdefault(kind, {"regex_only": 0, "semantic_only": 0, "shared": 0})
                    agreement_by_kind[kind][key] += value
        extracted.append({"case_id": request["case_id"], "as_of": request["as_of"],
                          "extraction_diagnostics": diagnosis,
                          "semantic_available": extraction.semantic_available, "rules": extraction.rules,
                          "unresolved": extraction.unresolved, "covered": extraction.covered,
                          "test_conditions": extraction.test_conditions,
                          "creative_verdicts": extraction.creative_verdicts})
    compared = sum(agreement_totals.values())
    agreement = {**agreement_totals, "agreement": agreement_totals["shared"] / compared if compared else None,
                 "rules_in_uncompared_cases": uncompared_rules,
                 "cases": dict(sorted(agreement_cases.items())), "by_kind": dict(sorted(agreement_by_kind.items()))}
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rate = f"{agreement['agreement']:.1%}" if agreement["agreement"] is not None else "n/a"
    path.with_name("extraction_agreement.md").write_text("\n".join([
        "# Extraction agreement", "",
        "Regex and semantic extraction compared from the merged rules without a model call; cases where the "
        "semantic extractor did not run are not compared. Per-case figures are under extraction_diagnostics in "
        "extracted_constraints.jsonl.", "",
        f"- Rules: regex only {agreement['regex_only']}, semantic only {agreement['semantic_only']}, "
        f"shared {agreement['shared']}; regex-vs-semantic conflicts {agreement['conflicts']}",
        f"- Agreement (shared / all compared): {rate}",
        f"- Rules in cases without semantic extraction (not compared): {uncompared_rules}",
        "- Cases: " + ", ".join(f"{status} {count}" for status, count in agreement["cases"].items()), "",
        "| Kind | Regex only | Semantic only | Shared |", "|---|---|---|---|",
        *(f"| {kind} | {c['regex_only']} | {c['semantic_only']} | {c['shared']} |"
          for kind, c in agreement["by_kind"].items())]) + "\n", encoding="utf-8")
    path.with_name("extraction_conflicts.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in conflicts), encoding="utf-8")
    path.with_name("extracted_constraints.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in extracted), encoding="utf-8")
    count = len(requests)
    conflict_ids = {record["case_id"] for record in conflicts}
    semantic_conflict_ids = {r["case_id"] for r in conflicts if r["conflict_type"] == "semantic_vs_regex"}
    other_conflict_ids = {r["case_id"] for r in conflicts if r["conflict_type"] != "semantic_vs_regex"}
    denominator = max(count, 1)
    stats = {"cases": count, "verdicts": totals, "review_rate": totals.get("REVIEW", 0) / denominator,
             "semantic_extraction_cases": semantic_cases, "unresolved_extraction_cases": unresolved_cases,
             "unresolved_extraction_rate": unresolved_cases / denominator,
             "extraction_conflict_cases": len(conflict_ids), "extraction_conflict_rate": len(conflict_ids) / denominator,
             "semantic_conflict_cases": len(semantic_conflict_ids),
             "semantic_conflict_rate": len(semantic_conflict_ids) / denominator,
             "other_conflict_cases": len(other_conflict_ids), "other_conflict_rate": len(other_conflict_ids) / denominator,
             "semantic_conflict_rate_among_extracted": (
                 len(semantic_conflict_ids) / semantic_cases if semantic_cases else None),
             "additional_review_cases_from_conflicts": conflict_only_reviews,
             "conflict_induced_review_rate": conflict_only_reviews / denominator,
             "extraction_agreement": agreement}
    path.with_name("evaluation_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return totals


def report(path, requests, rows, traces, dataset, nodes=None, model=None, workers=4, checkpoint=None, usage=None):
    """Evaluate published cases in one call (the standalone evaluator and tests). When usage is a dict, it
    receives the recorded model usage of extractions reused from the checkpoint (calls, input_tokens,
    output_tokens, results, unrecorded)."""
    evaluation = Evaluation(dataset, nodes, model, workers, checkpoint, usage)
    evaluation.load(requests)
    for request in requests:
        evaluation.prefetch(request)
    pending = [evaluation.submit(request, row, trace) for request, row, trace in zip(requests, rows, traces,
                                                                                     strict=True)]
    return evaluation.finish(path, requests, pending)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--requests", type=Path, default=Path("dataset/marketing_requests.csv"))
    parser.add_argument("--output", type=Path, default=Path("output.csv"))
    parser.add_argument("--evaluation-dir", type=Path, default=Path("code/evaluation"))
    parser.add_argument("--semantic", action="store_true", help="Use the configured model for independent extraction.")
    parser.add_argument("--env-file", type=Path, help="Optional local defaults for --semantic (needs python-dotenv); exported values take precedence.")
    args = parser.parse_args()
    if args.env_file:
        from local_env import load_local_env
        try:
            load_local_env(args.env_file)
        except (FileNotFoundError, RuntimeError) as error:
            parser.exit(2, f"{parser.prog}: error: {error}\n")
    with args.requests.open(newline="", encoding="utf-8") as file:
        requests = list(csv.DictReader(file))
    with args.output.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for field, value in row.items():
            if field.endswith("_json"):
                row[field] = json.loads(value)
        row["unallocated_budget_usd"] = float(row["unallocated_budget_usd"])
    from models import Model
    model = Model() if args.semantic else None
    if model is not None and not model.configured:
        model = None
    request_by_id = {request["case_id"]: request for request in requests}
    selected = [request_by_id[row["case_id"]] for row in rows]
    trace_path = args.evaluation_dir / "scored_traces.jsonl"
    traces = {trace["case_id"]: trace for trace in map(json.loads, trace_path.read_text().splitlines())} \
        if trace_path.exists() else {}
    args.evaluation_dir.mkdir(parents=True, exist_ok=True)
    print(report(args.evaluation_dir / "evaluation.md", selected, rows,
                 [traces.get(row["case_id"], {}) for row in rows], args.dataset, model=model))
