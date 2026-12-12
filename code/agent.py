"""Case planner. Numerical decisions never depend on generated prose."""
import base64
import json
import math
import re
import subprocess
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from constraints import booking_economics, net_value
from evidence import latest
from models import frame

OBSERVATION_PATH = Path(__file__).with_name("observations.json")
OBSERVATIONS = json.loads(OBSERVATION_PATH.read_text()) if OBSERVATION_PATH.is_file() else {}


@lru_cache(maxsize=16000)
def meets_limit(value, status, operator, limit):
    if status != "confirmed" or value is None:
        return None
    return {"<=": value <= limit, ">=": value >= limit, "=": value == limit}[operator]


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
        if reservation:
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
                candidate = {"scope_id": scope_id, "ad_id": ad_id, "ranking": ranking,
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
                findings = []
                for arm_id, ds in sorted(by_arm.items()):
                    m = measure(ds)
                    finding = self.arm_finding(arm_id, ds, m, check(m))
                    if len(ds) > 1:
                        finding += " Components: " + " ".join(
                            self.arm_finding(d["delivery_id"], [d], one, check(one))
                            for d in ds for one in [measure([d])])
                    findings.append(finding)
                cite(comparison_id, "Completed arm assignment and recorded comparison design.")
                comparisons.append({"status": "analyzed", "comparison_id": comparison_id,
                                    "arms": sorted(by_arm),
                                    "varied": list(dict.fromkeys(r["changed_element"] for r in rows)),
                                    "held_fixed": list(dict.fromkeys(r["held_fixed"] for r in rows)),
                                    "finding": " ".join(findings)})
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
                observation = self.inspect(allocations[0], deliveries, request)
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
                creative = self.creative(allocations[0], observation, question)
                if creative and not observation:
                    ad_id = allocations[0]["ad_variant_id"]
                    cite(ad_id, "Ad catalog copy: " + self.store.ads[ad_id]["ad_copy"])
                if not creative:
                    node.update(status="UNVERIFIED", detail="no_supported_creative_recommendation")
            else:
                node.update(status="SKIPPED", detail="no_creative_request_or_funded_candidate")
        test_pending = False
        with self.nodes.node(self.test, request["case_id"]) as node:
            if intent["test"] and allocations:
                comparison, test_pending = self.test(request, allocations[0], remaining, observation)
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
            if blocks:
                rationale += " Excluded or deferred: " + blocks + "."
            trace = {"case_id": request["case_id"], "brief": self.store.briefs.get(request["campaign_id"]),
                     "intent": intent, "candidate_checks": candidates, "comparison_ids": sorted(comparison_ids),
                     "business_constraints": constraints,
                     "creative_observation": observation, "test_feasibility_unresolved": test_pending,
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
        annotation = OBSERVATIONS.get(path)
        if annotation and segment and segment["segment_start_ms"] == annotation["start_ms"]:
            return {**annotation, "source_id": segment["segment_report_id"]}
        if not self.model.configured:
            return None
        return self.inspect_model(path, segment and segment["segment_start_ms"],
                                  segment and segment["segment_end_ms"], request["question"])

    @lru_cache(maxsize=512)
    def inspect_model(self, path, start, end, question):
        source = self.dataset / path
        try:
            if source.suffix.lower() == ".mp4":
                if end is None:
                    return None
                picture = frame(source, (start + end) / 2000)
                reference = f"{start / 1000:g}–{end / 1000:g}s (midpoint frame)"
            else:
                picture = "data:image/jpeg;base64," + base64.b64encode(source.read_bytes()).decode()
                reference = "image"
        except (OSError, subprocess.SubprocessError):
            return None
        result = self.model.ask("Describe one visible creative fact relevant to the question. "
                                "Return detail as a string, or null if not visible. Question: " + question,
                                [picture])
        if result and isinstance(result.get("detail"), str):
            return {"detail": result["detail"], "reference": reference, "source_id": path}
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
    def test(request, allocation, remaining, observation):
        change = observation.get("proposed_change") if observation else None
        proposal = {"status": "proposed", "comparison_id": None,
                    "arms": ["current opening", "order-ahead shot first"] if change else
                    ["current creative", "same creative with revised opening message"],
                    "varied": ["opening scene" if change else "opening message"],
                    "held_fixed": ["audience", "placement", "offer", "CTA", "destination", "arm spend"],
                    "decision_rule": f"Switch after both arms settle if the variant improves "
                    f"{request['objective']} and {request['secondary_metric']} remains "
                    f"{request['secondary_operator']} {request['secondary_limit_pct']}%."}
        question = request["question"]
        price = re.search(r"\$([\d,.]+)(?:\s+of\s+\w+(?:\s+\w+){0,3})?(?:\s*-\s*|\s+)(?:per|(?:for\s+)?each)(?:\s*-\s*|\s+)arm",
                          question, re.I)
        fee = re.search(r"\$([\d,.]+)\s+(?:one-time|setup)\s+fee", question, re.I)
        if price:
            cost = 2 * float(price[1].replace(",", "")) + (float(fee[1].replace(",", "")) if fee else 0)
            proposal.update(estimated_cost_usd=cost, available_for_test_usd=remaining,
                            fits_budget=cost <= remaining)
        unresolved = bool(re.search(r"test slot|fits? (?:the |its )?deadline|test results? by|test budget",
                                    question, re.I))
        return proposal, unresolved
