"""Case planner. Numerical decisions never depend on generated prose."""
import base64
import math
import re
import subprocess
from collections import defaultdict
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from constraints import booking_economics, net_value
from creative_evidence import (NOTES, approval, playback_windows, representative_times, reviewed_windows,
                               signed_requirements, window_label)
from evidence import latest
from experiment_design import experiment_design
from models import frame
from planning_context import check_peer, design_test, peer_extracts


@lru_cache(maxsize=16000)
def meets_limit(value, status, operator, limit):
    if status != "confirmed" or value is None:
        return None
    return {"<=": value <= limit, ">=": value >= limit, "=": value == limit}[operator]


# A signed booking that can only be bought whole, at its quoted price.
SIGNED_BLOCK = re.compile(r"\bindivisible\b|\bfull block price\b|\bno partial (?:placement|block)", re.I)
ONE_BLOCK = re.compile(r"\bat most one (?:complete |whole )?(?:block|booking|reservation)\b", re.I)


def signed_block(limits, metrics, request):
    """The whole-block price of a signed indivisible booking and its projected whole outcomes."""
    prices = {r["max_spend_usd"] for r in limits
              if SIGNED_BLOCK.search(r["reason"] or "") and r["max_spend_usd"] is not None}
    if len(prices) != 1:
        return None
    price = Decimal(str(prices.pop()))
    count, spend = metrics["count"], metrics["spend"]
    # Scale the ad's historical outcomes to the block's quoted budget and round down to whole outcomes.
    projected = (int(price * count // Decimal(str(spend)))
                 if count is not None and spend and metrics["primary_status"] == "confirmed" else None)
    block = {"block_price_usd": float(price), "projected_outcomes": projected,
             "basis": "floor(block price x historical qualifying outcomes / historical spend)",
             "limit_ids": sorted(r["limit_id"] for r in limits if SIGNED_BLOCK.search(r["reason"] or ""))}
    if projected:
        objective = request["objective"]
        if objective == "cost_per_outcome":
            block["ranking"] = float(price) / projected
        elif objective == "net_value" and request.get("outcome_value_usd"):
            value = projected * (float(request["outcome_value_usd"]) - float(request.get("incentive_cost_usd") or 0))
            block["ranking"] = -(value - float(price)) if value > float(price) else None
        else:
            block["ranking"] = -projected
    else:
        block["ranking"] = None
    return block


def fmt(value):
    return "unavailable" if value is None else f"{value:.4g}"


def location_excluded(region, question):
    if not region:
        return False
    name = re.escape(region)
    return bool(re.search(
        rf"{name}\s+(?:(?:buy|slot|placement)\s+)?(?:is|has)\s+"
        r"(?:closed|ended|out of|no longer|paused)|"
        r"(?:exclude|do not fund|no budget for)\s+" + name, question, re.I))


class Planner:
    def __init__(self, evidence, dataset, model, nodes):
        self.store = evidence
        self.dataset = dataset
        self.model = model
        self.nodes = nodes

    def analyze(self, request, intent, retrieved=None):
        scopes, deliveries = retrieved if retrieved is not None else self.store.case(request)
        cutoff = request["as_of"]
        scope_by_id = {s["scope_id"]: s for s in scopes}
        budget = float(request["budget_usd"])
        allocations, decisions, comparisons, creative = [], [], [], []
        citations = {}
        constraints = [
            {**rule, "source_id": request["case_id"] if rule["source"] == "question" else request["campaign_id"]}
            for rule in intent.get("constraints", ())
        ]
        reservation = any(rule["kind"] == "full_budget_reservation" for rule in constraints)
        maximum_allocations = min((rule["limit"] for rule in constraints
                                   if rule["kind"] == "maximum_allocations"), default=math.inf)
        if reservation or ONE_BLOCK.search(request["question"]):
            maximum_allocations = min(maximum_allocations, 1)

        def cite(source, detail):
            citations.setdefault(source, detail)

        def measure(ds, metric_request=request):
            m = self.store.metrics(ds, metric_request)
            for d in ds:
                cite(d["delivery_id"], f"Ad {d['ad_id']} in {d['scope_id']}; historical spend ${d['spend_usd']:g}.")
            for report in m["outcomes"]:
                if report:
                    cite(report["report_id"], f"{report['event']}: {report['count']}.")
            for report in m["secondary"]:
                if report:
                    cite(report["report_id"], f"{report['metric']}: {report['numerator']} of "
                         f"{report['denominator']} observed over {report['window_days']} days.")
            return m

        def check(m):
            return meets_limit(m["rate"], m["secondary_status"], request["secondary_operator"],
                               float(request["secondary_limit_pct"]))

        cite(request["case_id"], f"Budget ${budget:g}, cutoff {cutoff}, objective {request['objective']}.")
        def screen_candidates():
            grouped = defaultdict(list)
            for delivery in deliveries:
                grouped[delivery["scope_id"], delivery["ad_id"]].append(delivery)

            candidates = []
            for (scope_id, ad_id), ds in grouped.items():
                scope, ad = scope_by_id[scope_id], self.store.ads[ad_id]
                cite(scope_id, f"{scope['region']}, {scope['audience']}, {scope['channel']}; "
                     f"eligible={scope['eligible']}; scope cap={scope['max_spend_usd']}.")
                limits = self.store.ad_constraints(scope_id, ad_id, cutoff)
                m = measure(ds)
                forecast = None
                if request["objective"] == "net_value":
                    price, contribution, incentive, terms = booking_economics(request, constraints, ad_id, limits)
                    value, projected = net_value(m["count"], m["spend"], contribution, incentive, price)
                    if value is not None:
                        m = {**m, "primary": value, "primary_status": "projected" if reservation else "confirmed"}
                    if reservation:
                        forecast = {"reservation_cost_usd": float(price), "projected_outcomes": projected,
                                    "projected_net_value_usd": value}
                passed = check(m)
                ranking = self.rank(request, m)
                if forecast is not None and ranking is not None:
                    ranking = -m["primary"]
                block = None if reservation else signed_block(limits, m, request)
                if block is not None:
                    # A whole block is ranked by what its signed budget projects, not by historical efficiency.
                    ranking = block.pop("ranking")
                reasons = []
                if ad["campaign_id"] != request["campaign_id"] or ad["ad_source"] != "campaign":
                    reasons.append("NON_CLIENT_AD")
                if not scope["eligible"] or location_excluded(scope["region"], request["question"]):
                    reasons.append("SCOPE_INELIGIBLE")
                if passed is not True:
                    reasons.append("SECONDARY_LIMIT_FAILED" if passed is False else
                                   "SECONDARY_" + m["secondary_status"].upper())
                if ranking is None:
                    reasons.append("PRIMARY_UNAVAILABLE_OR_NONPOSITIVE")
                row = {"ad_variant_id": ad_id, "scope": {"scope_id": scope_id}}
                row["primary"] = {"name": request["objective"], "value": m["primary"],
                                  "unit": m["unit"], "status": m["primary_status"]}
                row["secondary"] = {"name": request["secondary_metric"], "value": m["rate"], "unit": "percent",
                                    "status": m["secondary_status"], "operator": request["secondary_operator"],
                                    "limit": float(request["secondary_limit_pct"]), "meets_limit": passed}
                if request["objective"] == "net_value":
                    if terms:
                        row["contribution_terms"] = {"unit_contribution_usd": float(contribution)
                                                     if contribution is not None else None, "sources": terms}
                    if forecast is not None:
                        row["forecast"] = forecast
                if block is not None:
                    row["forecast"] = block
                for rule in constraints:
                    kind = rule["kind"]
                    source = {key: rule[key] for key in ("source_id", "source_text")}
                    if kind == "metric_limit":
                        audit = measure(ds, {**request, "secondary_metric": rule["metric"]})
                        is_count = rule["unit"] == "count"
                        value = audit["numerator"] if is_count else audit["rate"]
                        status = audit["secondary_status"]
                        name = ("live_mode_misroutes" if is_count and rule["metric"] == "live_mode_misrouting_rate"
                                else rule["metric"])
                    elif kind == "minimum_confirmed_outcomes":
                        value = m["count"]
                        status = "confirmed" if value is not None else m["primary_status"]
                        name, is_count = "confirmed_outcomes", True
                    elif kind == "allocation_restriction":
                        dimension = rule["dimension"]
                        actual = ad_id if dimension == "ad_id" else scope.get(dimension)
                        matches = str(actual).casefold() in {value.casefold() for value in rule["values"]}
                        if actual is None or matches != (rule["mode"] == "allow"):
                            reasons.append("ALLOCATION_RESTRICTION")
                        continue
                    else:
                        continue
                    operator, limit = rule.get("operator", ">="), rule["limit"]
                    audit_passed = meets_limit(value, status, operator, limit)
                    row.setdefault("additional_metrics", []).append({
                        **source, "name": name, "value": value, "unit": "count" if is_count else "percent",
                        "status": status, "operator": operator, "limit": limit, "meets_limit": audit_passed,
                    })
                    if audit_passed is not True:
                        reasons.append(f"{name.upper()}_LIMIT_FAILED" if audit_passed is False else
                                       f"{name.upper()}_UNVERIFIED")
                decisions.append(row)
                caps = [r["max_spend_usd"] for r in limits if r["max_spend_usd"] is not None]
                capacities = [r["remaining_capacity"] for r in limits if r["remaining_capacity"] is not None]
                if len({(r["max_spend_usd"], r["remaining_capacity"]) for r in limits}) > 1:
                    reasons.append("CAP_UNKNOWN")
                if reservation and capacities and (forecast is None or forecast["projected_outcomes"] is None
                                                   or forecast["projected_outcomes"] > min(capacities)):
                    reasons.append("RESERVATION_EXCEEDS_CAPACITY")
                elif not reservation and capacities and m["count"] and m["spend"]:
                    caps.append(min(capacities) * m["spend"] / m["count"])
                elif not reservation and capacities and not caps:
                    reasons.append("CAPACITY_CONVERSION_UNAVAILABLE")
                if reservation and any(cap is not None and cap < budget for cap in
                                       [scope["max_spend_usd"], *caps]):
                    reasons.append("FULL_RESERVATION_EXCEEDS_SPEND_CAP")
                for limit in limits:
                    cite(limit["limit_id"], limit["reason"])
                if any(r["remaining_capacity"] == 0 for r in limits) or 0 in caps:
                    reasons.append("ZERO_CAPACITY_OR_CAP")
                if block is not None:
                    for limit_id in block["limit_ids"]:
                        cite(limit_id, f"Signed indivisible block: ${block['block_price_usd']:g}; projects "
                                       f"{fmt(block['projected_outcomes'])} whole qualifying outcomes.")
                candidate = {"scope_id": scope_id, "ad_id": ad_id, "ranking": ranking, "block": block,
                             "cap": min(caps, default=None), "reasons": reasons, "metrics": m,
                             "cap_state": "unknown_cap" if "CAP_UNKNOWN" in reasons else (
                                 "known_cap" if caps else "no_additional_cap"),
                             "scope_cap_state": "known_cap" if scope["max_spend_usd"] is not None
                             else "no_additional_cap",
                             "capacity": min(capacities, default=None),
                             "capacity_conversion": m["spend"] / m["count"] if capacities and m["count"] else None,
                             "constraint_ids": [r["limit_id"] for r in limits], "deliveries": ds}
                candidates.append(candidate)
            return candidates

        with self.nodes.node(screen_candidates, request["case_id"]):
            candidates = screen_candidates()

        comparison_deliveries = {d["delivery_id"] for d in deliveries
                                 if any(row["reported_on"] <= cutoff
                                        for row in self.store.comparisons.get((d["delivery_id"],), ()))}
        observations = {}

        def inspect_candidates():
            for candidate in candidates:
                ad_id, scope_id = candidate["ad_id"], candidate["scope_id"]
                ad = self.store.ads[ad_id]
                limits = self.store.ad_constraints(scope_id, ad_id, cutoff)
                requirements = signed_requirements(request["question"], limits)
                eligible = not any(reason in candidate["reasons"] for reason in ("NON_CLIENT_AD", "SCOPE_INELIGIBLE"))
                examined = []
                for delivery in candidate["deliveries"]:
                    in_test = delivery["delivery_id"] in comparison_deliveries
                    if not in_test and not (eligible and (requirements or intent["creative"] and not candidate["reasons"])):
                        continue
                    observation = self.inspect_delivery(delivery, request)
                    observations[delivery["delivery_id"]] = observation
                    examined.append(observation)
                    cite(ad_id, f"Catalog caption: {ad['ad_copy']}. CTA: {ad['cta']}.")
                    for window in observation.get("windows", []):
                        for segment_id in window["segment_ids"]:
                            cite(segment_id, f"{delivery['delivery_id']} delivered {window_label(window)} "
                                 f"of {ad['media_path']}. {observation['detail']}")
                    if observation.get("source_id") and observation["status"] == "verified":
                        cite(observation["source_id"], observation["detail"])
                if eligible and requirements:
                    verdict = approval(requirements, examined, ad)
                    candidate["creative_approval"] = {"status": verdict, "requirements": requirements}
                    if verdict != "passes":
                        candidate["reasons"].append("CREATIVE_REQUIREMENT_FAILED" if verdict == "fails" else
                                                    "CREATIVE_ELIGIBILITY_UNVERIFIED")

        with self.nodes.node(inspect_candidates, request["case_id"]):
            inspect_candidates()

        peer_checks = []
        if "peer" in request["question"].lower() or re.search(r"\bdelivery_\d+\b", request["question"], re.I):
            clients = [d for d in deliveries if scope_by_id[d["scope_id"]]["eligible"]]
            for peer in peer_extracts(self.store, request):
                assessment = check_peer(self.store, request, peer, clients)
                peer_checks.append(assessment)
                cite(peer["delivery_id"], f"{assessment['brand']} peer delivery. "
                     f"Outcome: {assessment['peer_outcome_definition']}. "
                     f"Engagement: {assessment['peer_engagement_definition']}.")
                cite(peer["scope_id"], "Peer market, audience and delivery placement.")
                cite(peer["ad_id"], f"Peer caption: {assessment['copy']} CTA: {assessment['cta']}.")
                for source_id in assessment["source_ids"]:
                    cite(source_id, assessment["engagement_report_details"].get(
                        source_id, "Cutoff-eligible peer or client reporting definition and measurement window."))
                if assessment["copy"] and re.search(r"\b(?:idea|inspir\w*|creative)\b", request["question"], re.I):
                    creative.append({"ad_variant_id": None, "element": "peer copy and CTA",
                                     "reference": f"“{assessment['copy']}” CTA: “{assessment['cta']}”.",
                                     "source_id": peer["ad_id"],
                                     "proposed_change": "Adapt the peer's explicit next step and availability cue "
                                                        "to the client's own offer and shopping destination."})

        def analyze_comparisons():
            comparison_ids = {r["comparison_id"] for d in deliveries
                              for r in self.store.comparisons.get((d["delivery_id"],), ())
                              if r["reported_on"] <= cutoff}
            for comparison_id in sorted(comparison_ids):
                by_arm = defaultdict(list)
                rows = self.store.arms[comparison_id,]
                if any(r["reported_on"] > cutoff or r["delivery_id"] not in self.store.delivery
                       or self.store.delivery[r["delivery_id"]]["delivery_date"] > cutoff for r in rows):
                    continue
                for arm in rows:
                    by_arm[arm["arm_id"]].append(self.store.delivery[arm["delivery_id"]])
                if len(by_arm) < 2:
                    continue
                findings, arm_metrics = [], {}
                for arm_id, ds in sorted(by_arm.items()):
                    m = measure(ds)
                    arm_metrics[arm_id] = m
                    finding = self.arm_finding(arm_id, ds, m, check(m))
                    if len(ds) > 1:
                        finding += " Components: " + " ".join(
                            self.arm_finding(d["delivery_id"], [d], one, check(one))
                            for d in ds for one in [measure([d])])
                    findings.append(finding)
                design = experiment_design(self.store, by_arm, rows, cutoff)
                changes = ", ".join(design.differences)
                if "CTA" in design.differences:
                    ctas = [f"{key}: {', '.join(sorted({self.store.ads[d['ad_id']]['cta'] or 'no CTA' for d in ds}))}"
                            for key, ds in sorted(by_arm.items())]
                    findings.append("Catalog CTA by arm: " + "; ".join(ctas) + ".")
                if len(design.differences) > 1:
                    findings.append(f"The delivered arms changed {changes}. Compare the complete packages. "
                                    "The design cannot isolate a single change.")
                elif design.verified and design.randomized:
                    findings.append(f"The randomized comparison isolates the {changes} change in the tested placement.")
                else:
                    findings.append("A single-factor causal effect is unverified for this comparison.")
                if len(arm_metrics) == 2:
                    left, right = arm_metrics.values()
                    if left["primary"] is not None and right["primary"] is not None:
                        findings.append(f"The second arm minus the first is {right['primary'] - left['primary']:+.4g} "
                                        f"{right['unit']} on {request['objective']}.")
                    if left["rate"] is not None and right["rate"] is not None:
                        findings.append(f"The second arm minus the first is {right['rate'] - left['rate']:+.4g} "
                                        f"percentage points on {request['secondary_metric']}.")
                for ds in by_arm.values():
                    for d in ds:
                        if observation := observations.get(d["delivery_id"]):
                            if observation.get("windows"):
                                findings.append(f"{d['delivery_id']} playback "
                                                f"{', '.join(map(window_label, observation['windows']))}: "
                                                f"{observation['detail']}")
                            elif observation["status"] == "unverified":
                                findings.append(f"{d['delivery_id']}: {observation['detail']}")
                cite(comparison_id, "Completed arm assignment and recorded comparison design.")
                comparisons.append({"status": "analyzed", "comparison_id": comparison_id,
                                    "arms": sorted(by_arm),
                                    "varied": list(dict.fromkeys([*design.differences,
                                                                 *(r["changed_element"] for r in rows)])),
                                    "held_fixed": list(dict.fromkeys(r["held_fixed"] for r in rows)),
                                    "finding": " ".join(findings),
                                    "design_differences": list(design.differences),
                                    "arm_deliveries": {key: [d["delivery_id"] for d in ds] for key, ds in by_arm.items()}})
            return comparison_ids

        with self.nodes.node(analyze_comparisons, request["case_id"]) as node:
            comparison_ids = analyze_comparisons()
            if not comparisons:
                node.update(status="SKIPPED", detail="no_complete_visible_comparison")

        def allocate_budget():
            ranked = sorted((c for c in candidates if not c["reasons"]),
                            key=lambda c: (c["ranking"], c["scope_id"], c["ad_id"]))
            remaining = budget
            scope_used = defaultdict(float)
            for candidate in ranked:
                if len(allocations) >= maximum_allocations:
                    break
                scope_id, ad_id = candidate["scope_id"], candidate["ad_id"]
                scope_cap = scope_by_id[scope_id]["max_spend_usd"]
                amount = math.floor((min(remaining,
                                         scope_cap - scope_used[scope_id] if scope_cap is not None else remaining,
                                         candidate["cap"] if candidate["cap"] is not None else remaining)
                                     + 1e-9) * 100) / 100
                if candidate["block"] is not None:
                    # A signed block is bought whole or not at all.
                    if amount + 1e-9 < candidate["block"]["block_price_usd"]:
                        continue
                    amount = candidate["block"]["block_price_usd"]
                if amount <= 0 or (reservation and amount != budget):
                    continue
                allocation = {"ad_variant_id": ad_id, "scope": {"scope_id": scope_id},
                              "allocation_usd": amount}
                allocations.append(allocation)
                remaining = round(remaining - amount, 2)
                scope_used[scope_id] += amount
            return remaining

        with self.nodes.node(allocate_budget, request["case_id"]) as node:
            remaining = allocate_budget()
            node["detail"] = f"allocations:{len(allocations)}"

        question = request["question"]
        observation = None
        with self.nodes.node(self.inspect, request["case_id"]) as node:
            if intent["creative"] and allocations:
                first = allocations[0]
                known = next((observations[d["delivery_id"]] for d in deliveries
                              if d["scope_id"] == first["scope"]["scope_id"]
                              and d["ad_id"] == first["ad_variant_id"] and d["delivery_id"] in observations
                              and observations[d["delivery_id"]]["status"] == "verified"), None)
                observation = known or self.inspect(first, deliveries, request)
                if observation:
                    cite(observation["source_id"], observation["detail"])
                elif self.store.ads[allocations[0]["ad_variant_id"]]["media_path"]:
                    node.update(status="UNVERIFIED", detail="no_verified_media_observation")
                else:
                    node.update(status="SKIPPED", detail="text_only_asset")
            else:
                node.update(status="SKIPPED", detail="no_creative_request_or_funded_candidate")
        with self.nodes.node(self.creative, request["case_id"]) as node:
            if intent["creative"] and allocations:
                recommendation = self.creative(allocations[0], observation, question)
                creative.extend(recommendation)
                if recommendation and not observation:
                    ad_id = allocations[0]["ad_variant_id"]
                    cite(ad_id, "Ad catalog copy: " + self.store.ads[ad_id]["ad_copy"])
                if not creative:
                    node.update(status="UNVERIFIED", detail="no_supported_creative_recommendation")
            else:
                node.update(status="SKIPPED", detail="no_creative_request_or_funded_candidate")
        test_pending = False
        with self.nodes.node(self.test, request["case_id"]) as node:
            if intent["test"] and allocations:
                target = next((a for a in allocations if re.search(
                    r"\btest slot in\s+" + re.escape(scope_by_id[a["scope"]["scope_id"]]["region"] or "")
                    + r"\b", question, re.I)), allocations[0])
                comparison, test_pending = self.test(request, target, remaining, observation, self.store,
                                                     scope_by_id[target["scope"]["scope_id"]], deliveries,
                                                     intent.get("test_change"))
                ad = self.store.ads[target["ad_variant_id"]]
                cite(ad["ad_id"], f"Test control caption: {ad['ad_copy']}. CTA: {ad['cta']}.")
                comparisons.append(comparison)
                if test_pending:
                    node.update(status="REVIEW", detail="test_feasibility_unresolved")
            else:
                node.update(status="SKIPPED", detail="no_test_request_or_funded_candidate")

        def assemble_case_output():
            for rule in constraints:
                source_id, quote = rule["source_id"], rule["source_text"]
                detail = citations.get(source_id, "")
                if quote not in detail:
                    citations[source_id] = f"{detail} {quote}".strip()
            funded = ", ".join(f"{a['ad_variant_id']} in {scope_by_id[a['scope']['scope_id']]['region']} "
                               f"${a['allocation_usd']:g}" for a in allocations)
            blocks = "; ".join(f"{c['ad_id']} in {c['scope_id']}: {', '.join(c['reasons'])}"
                               for c in candidates if c["reasons"])
            rationale = (f"Allocate {funded}. " if funded else "No evidence-backed allocation. ")
            rationale += f"Retain ${remaining:g}. Rank qualifying placements by {request['objective']} under the applicable limits."
            if blocks_ranked := [c for c in candidates if c["block"] is not None]:
                rationale += (" Signed whole blocks are compared by projected whole outcomes, "
                              "floor(block price x historical outcomes / historical spend): " + "; ".join(
                                  f"{c['ad_id']} in {c['scope_id']} ${c['block']['block_price_usd']:g} -> "
                                  f"{fmt(c['block']['projected_outcomes'])}" for c in blocks_ranked) + ".")
            if blocks:
                rationale += " Excluded or deferred: " + blocks + "."
            funded_ids = {a["ad_variant_id"] for a in allocations}
            for comparison in comparisons:
                if comparison["status"] != "analyzed":
                    continue
                arm_ads = {self.store.delivery[delivery_id]["ad_id"]
                           for ds in comparison["arm_deliveries"].values() for delivery_id in ds}
                selected = sorted(funded_ids & arm_ads)
                comparison["finding"] += (" Rollout uses " + ", ".join(selected) + " from the comparison."
                                          if selected else " Neither compared package receives rollout spend.")
                if deferred := [c["ad_id"] for c in candidates if c["ad_id"] in arm_ads and
                                any(reason.startswith("CREATIVE_") for reason in c["reasons"])]:
                    comparison["finding"] += (" Creative restrictions prevent or defer rollout of "
                                              + ", ".join(sorted(set(deferred))) + ".")
            if peer_checks:
                rationale += " " + " ".join(
                    f"{peer['delivery_id']} is {'compatible' if peer['can_benchmark_performance'] else 'unsuitable'} "
                    f"as a performance benchmark. Audience and placement "
                    f"{'match' if peer['audience_compatible'] else 'are not demonstrably matched'}. "
                    f"Peer outcome: {peer['peer_outcome_definition'] or 'unverified'}. "
                    f"Client outcome: {peer['client_outcome']}. "
                    f"Peer engagement: {peer['peer_engagement_definition'] or 'unverified'}. "
                    f"Client engagement: {' '.join(filter(None, peer['client_engagement_definitions'])) or 'unverified'}."
                    for peer in peer_checks)
            trace = {"case_id": request["case_id"], "brief": self.store.briefs.get(request["campaign_id"]),
                     "intent": intent, "candidate_checks": candidates, "comparison_ids": sorted(comparison_ids),
                     "business_constraints": constraints,
                     "creative_observation": observation, "test_feasibility_unresolved": test_pending,
                     "creative_inspections": observations, "peer_checks": peer_checks,
                     "source_ids": list(citations)}
            return {"case_id": request["case_id"], "allocations_json": allocations,
                    "unallocated_budget_usd": remaining, "decision_metrics_json": decisions,
                    "creative_recommendations_json": creative, "comparisons_json": comparisons,
                    "evidence_refs_json": [{"source_id": k, "detail": v} for k, v in citations.items()],
                    "rationale": rationale}, trace

        with self.nodes.node(assemble_case_output, request["case_id"]):
            return assemble_case_output()

    @staticmethod
    def rank(request, metric):
        if metric["primary"] is None or not metric["count"] or not metric["spend"]:
            return None
        if request["objective"] == "cost_per_outcome":
            return metric["primary"]
        if request["objective"] == "max_confirmed_outcomes":
            return -metric["count"] / metric["spend"]
        return -metric["primary"] / metric["spend"] if metric["primary"] > 0 else None

    @staticmethod
    def arm_finding(arm_id, deliveries, m, passed):
        ids = ", ".join(d["delivery_id"] for d in deliveries)
        return (f"{arm_id} ({ids}): ${m['spend']:g} spend, {fmt(m['count'])} qualifying outcomes "
                f"({m['primary_status']}), primary {fmt(m['primary'])} {m['unit']}; "
                f"secondary {fmt(m['rate'])}% ({fmt(m['numerator'])}/{fmt(m['denominator'])}; "
                f"{m['secondary_status']}; meets limit: {passed}).")

    def inspect(self, allocation, deliveries, request):
        ad = self.store.ads[allocation["ad_variant_id"]]
        path = ad["media_path"]
        if not path:
            return None
        segments = [s for d in deliveries if d["scope_id"] == allocation["scope"]["scope_id"]
                    and d["ad_id"] == ad["ad_id"]
                    for s in self.store.segments.get((d["delivery_id"],), ())
                    if s["reported_on"] <= request["as_of"]]
        segment = max(segments, key=lambda s: s["cta_clicks"] or 0, default=None)
        annotation = NOTES.get(path, {})
        if segment and segment["segment_start_ms"] == annotation.get("start_ms"):
            return {**annotation, "source_id": segment["segment_report_id"]}
        if not self.model.configured:
            return None
        return self.inspect_model(path, segment and segment["segment_start_ms"],
                                  segment and segment["segment_end_ms"], request["question"])

    def inspect_delivery(self, delivery, request):
        ad = self.store.ads[delivery["ad_id"]]
        path = ad["media_path"]
        windows = playback_windows(self.store, delivery["delivery_id"], request["as_of"])
        if not path:
            return {"status": "verified", "detail": f"Catalog copy: {ad['ad_copy']}. CTA: {ad['cta']}.",
                    "reference": ad["ad_copy"], "source_id": ad["ad_id"], "windows": []}
        if windows and (review := reviewed_windows(self.dataset, path, windows)):
            return {**review, "windows": windows, "source_id": path,
                    "reference": ", ".join(map(window_label, windows))}
        if path.lower().endswith(".mp4") and not windows:
            detail = "Visual details unverified: no cutoff-eligible delivered playback window."
        else:
            inspected = [self.inspect_model(path, w["start_ms"], w["end_ms"], request["question"])
                         for w in windows] if windows else [self.inspect_model(path, None, None, request["question"])]
            if all(inspected):
                return {"status": "verified", "windows": windows, "source_id": path,
                        "detail": " ".join(item["detail"] for item in inspected),
                        "reference": ", ".join(item["reference"] for item in inspected),
                        "visible_text": [text for item in inspected for text in item["visible_text"]],
                        "price_visible": True if any(item["price_visible"] for item in inspected) else None}
            detail = "Visual details unverified: the delivered asset or representative frame evidence could not be checked."
        return {"status": "unverified", "detail": detail, "windows": windows, "source_id": path}

    @lru_cache(maxsize=512)
    def inspect_model(self, path, start, end, question):
        if not self.model.configured:
            return None
        source = self.dataset / path
        times = []
        try:
            if source.suffix.lower() == ".mp4":
                if end is None:
                    return None
                window = {"start_ms": start, "end_ms": end}
                times = representative_times([window])
                pictures = [frame(source, ms / 1000) for ms in times]
                reference = f"{window_label(window)} (frames {', '.join(f'{ms / 1000:.3f}s' for ms in times)})"
            else:
                pictures = ["data:image/jpeg;base64," + base64.b64encode(source.read_bytes()).decode()]
                reference = "image"
        except (OSError, subprocess.SubprocessError):
            return None
        result = self.model.ask("Describe visible creative facts in every supplied frame. Give exact visible text "
                                "and the timestamp of each relevant fact. Do not infer audio, unsampled frames, "
                                "or eligibility. JSON: detail (string or null), visible_text (strings), "
                                "price_visible (true only if you can read an actual price). "
                                f"Frame timestamps in order (ms): {times}. Question: {question}", pictures)
        if result and isinstance(result.get("detail"), str):
            text = result.get("visible_text")
            return {"detail": result["detail"], "reference": reference, "source_id": path,
                    "visible_text": [value for value in text if isinstance(value, str)] if isinstance(text, list) else [],
                    "price_visible": result.get("price_visible") is True}
        return None

    def creative(self, allocation, observation, question):
        ad_id = allocation["ad_variant_id"]
        if observation and observation.get("proposed_change"):
            return [{"ad_variant_id": ad_id, "element": "video opening", "reference": observation["reference"],
                     "proposed_change": observation["proposed_change"], "source_id": observation["source_id"]}]
        ad = self.store.ads[ad_id]
        if ad["media_path"] and not observation:
            return []
        reference = observation["reference"] if observation else ad["ad_copy"]
        if not reference:
            return []
        detail = observation["detail"] if observation else f"Copy in {ad_id}: {reference}"
        suggestion = self.model.ask(
            "Propose one creative recommendation grounded in this observation. Return proposed_change "
            "as a string. Do not claim a performance effect.\n" + detail + "\nQuestion: " + question)
        change = suggestion.get("proposed_change") if suggestion else None
        return [{"ad_variant_id": ad_id, "element": "observed creative" if observation else "copy",
                 "reference": reference, "proposed_change": change if isinstance(change, str) else
                 "Keep the observed element in the supported rollout."}]

    @staticmethod
    def test(request, allocation, remaining, observation, source, scope, deliveries, interpreted_change=None):
        return design_test(request, allocation, remaining, observation, source, scope, deliveries, interpreted_change)
