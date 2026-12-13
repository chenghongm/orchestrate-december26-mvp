"""Case planner. Numerical decisions never depend on generated prose."""
import base64
import hashlib
import json
import logging
import math
import re
import subprocess
from collections import defaultdict
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from checkpoint import ResponseCache
from constraints import COMPARISONS, booking_economics, net_value, restriction_matches
from creative_evidence import (NOTES, SIGN_OFF, approval, playback_windows, representative_times, reviewed_windows,
                               cap_for_review, signed_clauses, window_label)
from evidence import latest
from experiment_design import experiment_design
from language import copy_language, matches as language_matches
from models import frame
from planning_context import DELIVERIES, check_peer, design_test, peer_extracts, test_condition

LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=16000)
def meets_limit(value, status, operator, limit):
    if status != "confirmed" or value is None:
        return None
    compare = COMPARISONS.get(operator)
    return compare(value, limit) if compare else None


# A signed booking that can only be bought whole, at its quoted price.
SIGNED_BLOCK = re.compile(r"\bindivisible\b|\bfull block price\b|\bno partial (?:placement|block)", re.I)
# A request to make a new creative ("needs a brief for one new still-image ad"), not a reference to an
# existing brief ("check the current brief for the placement").
NEW_BRIEF = re.compile(r"\b(?:(?:a|one) (?:creative )?brief for|(?:write|draft|give|need)s? (?:a |the )?creative brief|"
                       r"new (?:still|image|video|creative|ad|concept)\b(?! cut)|(?:create|make|design) (?:a |one )?new)",
                       re.I)
# A request that reports an attribution claim ("the latest deck credits one creative for ...") gets an explicit
# assessment of the claim against the completed comparisons, not only an allocation.
CREDIT_CLAIM = re.compile(r"\b(?:deck|team|report|agency|dashboard|client)\s+credits?\s+(?:one|a single|the)\s+"
                          r"(?:new\s+)?(?:creative|caption|opening|edit|version|ad)\b|\bcan we credit\b", re.I)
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


# Frame observations are structured: the model lists typed visual elements, and the published description is
# built from those fields alone. There is no free-text channel for findings, so a claim can enter only as an
# element, where it is checked against what an element may contain.
ELEMENT_KINDS = ("person", "hand", "product", "packaging", "logo", "headline", "caption", "text", "cta_button",
                 "price", "background", "layout", "graphic", "other")
MAX_DESCRIPTION_WORDS = 12
# A compact answer: a five-frame video answered without a cap ran to ~45 elements and timed out.
MAX_ELEMENTS_PER_FRAME = 8
# References to the experiment itself (arms, treatment or control cells) are never something a frame shows.
EXPERIMENT_REFERENCE = re.compile(
    r"\b(?:arm|variant|cell)\s+[a-z0-9]\b|\b(?:treatment|control)\s+(?:arm|group|cell|version)\b|\bA/B\b|"
    r"\bholdout\b|\bthe (?:treatment|control|variant)\b(?=\s+\w+(?:ed|s)\b)", re.I)
# A depiction names what is seen; it does not state an effect, a cause, a comparison of results or a verdict.
EFFECT_CLAIM = re.compile(
    r"%|\b(?:caus\w*|drove|driv\w+|led to|result\w* in|because|due to|attribut\w*|reduc\w*|increas\w*|"
    r"improv\w*|lower\w*|rais\w*|boost\w*|outperform\w*|perform\w*|convert\w*|conversion|eligib\w*|"
    r"approv\w*|sign[- ]?off|record(?:s|ed)?|recommend\w*|should|launch\w*|fund\w*|budget|better|worse)\b", re.I)
QUOTES = re.compile(r"[“”\"‘’]")


def screen_element(element):
    """A typed visual element with only depiction and verbatim on-screen text, or None if it carries a claim."""
    if not isinstance(element, dict) or element.get("kind") not in ELEMENT_KINDS:
        return None
    description, text = element.get("description"), element.get("text")
    description = description.strip() if isinstance(description, str) and description.strip() else None
    text = text.strip() if isinstance(text, str) and text.strip() else None
    if description and (len(description.split()) > MAX_DESCRIPTION_WORDS or QUOTES.search(description)
                        or EFFECT_CLAIM.search(description) or EXPERIMENT_REFERENCE.search(description)):
        return None
    if text and EXPERIMENT_REFERENCE.search(text):
        return None
    if not description and not text:
        return None
    return {"kind": element["kind"], "description": description, "text": text}


def credit_assessment(isolation, as_of):
    """State whether the completed comparisons can support a claim that credits one creative."""
    if not isolation:
        return (f"Credit claim: no completed A/B comparison by {as_of} isolates a single creative, so crediting one "
                "creative is unverified; the allocation follows the delivery-level results, not the claim.")
    parts = [f"{comparison_id} isolates the {changes[0]} change" if isolated else
             f"{comparison_id} changed {' and '.join(changes)} together and cannot isolate one of them"
             if len(changes) > 1 else
             f"{comparison_id} cannot verify a randomized single {changes[0] if changes else 'creative'} change"
             for comparison_id, (isolated, changes) in sorted(isolation.items())]
    supported = any(isolated for isolated, _ in isolation.values())
    return ("Credit claim: " + "; ".join(parts) + (". Credit is supported only within that randomized comparison."
            if supported else ". Crediting one creative is unverified."))


def frame_key(at, image, times, images):
    """The sent frame a described frame refers to: the matching sent timestamp, or the gallery image number.
    None when it refers to nothing that was sent (an unsent timestamp, image 0, image 9 of 8, or no number).
    Without timestamps or a gallery there is one still, described once as one frame.
    """
    if times:
        if not isinstance(at, (int, float)) or isinstance(at, bool):
            return None
        nearest = min(times, key=lambda t: abs(at - t))
        return nearest if abs(at - nearest) <= FRAME_TOLERANCE_MS else None
    if images > 1:
        return image if isinstance(image, int) and not isinstance(image, bool) and 1 <= image <= images else None
    # A single still has no timeline and one picture: no timestamp (or 0) and no image number (or 1).
    still_time = at is None or (isinstance(at, (int, float)) and not isinstance(at, bool) and at == 0)
    still_image = image is None or (isinstance(image, int) and not isinstance(image, bool) and image == 1)
    return "single" if still_time and still_image else None


def screen_observation(result, reference, path, times=(), images=0):
    """Build an observation from validated frame elements, or None when it cannot stand for what was sent:
    no visual element survives; a sent frame (video timestamp or gallery image) is left undescribed; a described
    frame refers to nothing that was sent; or one sent frame is described twice. Each of these means the
    descriptions cannot be matched one-to-one with the pictures that were checked.
    """
    if not isinstance(result, dict) or not isinstance(result.get("frames"), list):
        return None
    parts, texts, dropped, seen, problems = [], [], 0, [], []
    for frame_record in result["frames"]:
        if not isinstance(frame_record, dict) or not isinstance(frame_record.get("elements"), list):
            continue
        at = frame_record.get("timestamp_ms")
        image = frame_record.get("image")
        label = (f"At {at / 1000:.3f}s" if isinstance(at, (int, float)) and not isinstance(at, bool) else
                 f"In image {image}" if isinstance(image, int) and not isinstance(image, bool) and image > 0 else
                 "In the frame")
        kept = []
        for raw in frame_record["elements"]:
            element = screen_element(raw)
            if element is None:
                dropped += 1
                continue
            piece = element["kind"].replace("_", " ")
            if element["description"]:
                piece += f": {element['description']}"
            if element["text"]:
                piece += f" (on-screen text “{element['text']}”)"
                texts.append(element["text"])
            kept.append(piece)
        if kept:
            key = frame_key(at, image, times, images)
            if key is None:
                problems.append(f"{label.lower()} was not sent")
            elif key in seen:
                problems.append(f"{label.lower()} is described twice")
            seen.append(key)
            parts.append(f"{label}: " + "; ".join(kept) + ".")
    if not parts:
        return None
    expected = set(times) | (set(range(1, images + 1)) if images > 1 else {"single"} if images == 1 else set())
    if missing := expected - set(seen):
        problems.append(f"{len(missing)} of {len(expected)} sent frames undescribed")
    if problems:
        LOGGER.warning("Frame observation for %s treated as unchecked: %s.", path, "; ".join(problems))
        return None
    price = result.get("price_visible")
    return {"detail": " ".join(parts), "reference": reference, "source_id": path,
            "visible_text": list(dict.fromkeys(texts)), "price_visible": price if isinstance(price, bool) else None,
            "screened_claims": dropped}


FRAME_TOLERANCE_MS = 50


def combine_price_visible(values):
    """True if any frame shows a price, False only if every frame shows none, otherwise unknown."""
    values = list(values)
    if any(value is True for value in values):
        return True
    return False if values and all(value is False for value in values) else None


# Every inspection asks for the same elements, whatever the request: the observation is reused across cases,
# and judgements against a request's terms happen later, on the recorded observation.
VISION_FOCUS = ("opening frame, headline, caption, on-screen text and overlays, CTA or button, logo, product and "
                "packaging, price and offer, hands and people, scene and background colour")


class Planner:
    def __init__(self, evidence, dataset, model, nodes):
        self.store = evidence
        self.dataset = dataset
        self.model = model
        self.nodes = nodes
        # Shared vision and creative answers; run_workflow replaces it with one persisted in the evaluation directory.
        self.response_cache = ResponseCache()

    def ask_once(self, prompt, stage):
        """A text call whose answer is shared by every case that sends the identical prompt (identical requests
        produce identical creative prompts), through the same cache as the vision answers."""
        key = ResponseCache.key({"model": str(self.model.name), "url": str(self.model.url), "prompt": prompt,
                                 "stage": stage})
        return self.response_cache.get(key, lambda: self.model.ask(prompt, stage=stage), stage=stage)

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
                        matches = restriction_matches(dimension, actual, rule["values"])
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
                clauses = signed_clauses(request["question"], limits)
                requirements = clauses["creative"] + clauses["review"]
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
                    candidate["creative_approval"] = {"status": verdict, "requirements": requirements,
                                                      "record_backed": clauses["record_backed"],
                                                      "keep_as_served": clauses["unchanged"],
                                                      "review_clauses": clauses["review"], "method": "rule"}
                    if verdict == "unverified" and examined and all(o.get("status") == "verified" for o in examined):
                        judged = self.judge_requirements(requirements, examined, ad)
                        if judged:
                            judged["status"] = cap_for_review(judged["status"], requirements)
                            verdict = judged["status"]
                            candidate["creative_approval"].update(judged)
                            for observation in examined:
                                if observation.get("source_id"):
                                    cite(observation["source_id"], f"Signed creative requirement {verdict}: "
                                                                   + " ".join(judged["evidence"]))
                    if verdict != "passes":
                        candidate["reasons"].append("CREATIVE_REQUIREMENT_FAILED" if verdict == "fails" else
                                                    "CREATIVE_ELIGIBILITY_UNVERIFIED")

        with self.nodes.node(inspect_candidates, request["case_id"]):
            inspect_candidates()

        # A client delivery the request names as its reference extract ("Use delivery_X as the reference extract")
        # gets an explicit benchmark verdict, like a named peer.
        reference_checks = []
        peer_ids = {p["delivery_id"] for p in peer_extracts(self.store, request)}
        for delivery_id in dict.fromkeys(d.lower() for d in DELIVERIES.findall(request["question"])):
            delivery = self.store.delivery.get(delivery_id)
            if delivery is None or delivery_id in peer_ids or delivery["delivery_date"] > cutoff \
                    or self.store.ads[delivery["ad_id"]]["ad_source"] == "peer":
                continue
            reference_checks.append(self.reference_verdict(request, delivery, scope_by_id))
            cite(delivery_id, f"Named reference extract: clicks {delivery['clicks']}, interactions "
                              f"{delivery['interactions']}, spend ${delivery['spend_usd']}, delivered "
                              f"{delivery['delivery_date']}.")

        peer_checks = []
        if peers := list(peer_extracts(self.store, request)):
            clients = [d for d in deliveries if scope_by_id[d["scope_id"]]["eligible"]]
            for peer in peers:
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
                findings.extend(self.language_findings(by_arm))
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
                isolation[comparison_id] = (len(design.differences) == 1 and bool(design.verified and design.randomized),
                                            list(design.differences))
                comparisons.append({"status": "analyzed", "comparison_id": comparison_id,
                                    "arms": sorted(by_arm),
                                    "varied": list(dict.fromkeys([*design.differences,
                                                                 *(r["changed_element"] for r in rows)])),
                                    "held_fixed": list(dict.fromkeys(r["held_fixed"] for r in rows)),
                                    "finding": " ".join(findings),
                                    "design_differences": list(design.differences),
                                    "arm_deliveries": {key: [d["delivery_id"] for d in ds] for key, ds in by_arm.items()}})
            return comparison_ids

        isolation = {}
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
        # The creative target is the first funded placement, or, when nothing is funded, the best eligible
        # candidate (preferring one whose delivered asset was verified) so the client still gets a grounded
        # keep/edit/make recommendation.
        target, target_candidate, funded_target = None, None, bool(allocations)
        if allocations:
            target = allocations[0]
            target_candidate = next((c for c in candidates if c["ad_id"] == target["ad_variant_id"]
                                     and c["scope_id"] == target["scope"]["scope_id"]), None)
        elif intent["creative"]:
            eligible = [c for c in candidates if not {"NON_CLIENT_AD", "SCOPE_INELIGIBLE"} & set(c["reasons"])]
            verified = {d["delivery_id"] for d in deliveries
                        if observations.get(d["delivery_id"], {}).get("status") == "verified"}
            target_candidate = min(eligible, key=lambda c: (
                not any(d["delivery_id"] in verified for d in c["deliveries"]),
                c["ranking"] is None, c["ranking"] if c["ranking"] is not None else 0, c["scope_id"], c["ad_id"]),
                default=None)
            if target_candidate:
                target = {"ad_variant_id": target_candidate["ad_id"], "scope": {"scope_id": target_candidate["scope_id"]}}
        with self.nodes.node(self.inspect, request["case_id"]) as node:
            if intent["creative"] and target:
                known = next((observations[d["delivery_id"]] for d in deliveries
                              if d["scope_id"] == target["scope"]["scope_id"]
                              and d["ad_id"] == target["ad_variant_id"] and d["delivery_id"] in observations
                              and observations[d["delivery_id"]]["status"] == "verified"), None)
                observation = known or self.inspect(target, deliveries, request)
                if observation:
                    cite(observation["source_id"], observation["detail"])
                elif self.store.ads[target["ad_variant_id"]]["media_path"]:
                    node.update(status="UNVERIFIED", detail="no_verified_media_observation")
                else:
                    node.update(status="SKIPPED", detail="text_only_asset")
            else:
                node.update(status="SKIPPED", detail="no_creative_request_or_candidate")
        with self.nodes.node(self.creative, request["case_id"]) as node:
            if intent["creative"] and target:
                peer_context = []
                if NEW_BRIEF.search(question):
                    for check in peer_checks:
                        peer_delivery = self.store.delivery[check["delivery_id"]]
                        seen = self.inspect_delivery(peer_delivery, request)
                        if seen.get("status") == "verified" and seen.get("source_id"):
                            cite(seen["source_id"], f"{check['brand']} peer creative: {seen['detail']}")
                        peer_context.append({"ad_id": check["ad_variant_id"], "brand": check["brand"],
                                             "copy": check["copy"], "cta": check["cta"],
                                             "visual": seen["detail"] if seen.get("status") == "verified" else None,
                                             "visual_source_id": seen.get("source_id")})
                # Signed placement conditions for the target placement: what a new creative must keep.
                signed = {r["limit_id"]: r["reason"] for c in candidates
                          if c["scope_id"] == target["scope"]["scope_id"]
                          for r in self.store.ad_constraints(c["scope_id"], c["ad_id"], request["as_of"])
                          if SIGN_OFF.search(r["reason"] or "")} if NEW_BRIEF.search(question) else {}
                for limit_id, text in signed.items():
                    cite(limit_id, text)
                recommendation = self.creative(target, observation, question, funded=funded_target,
                                               reasons=target_candidate["reasons"] if target_candidate else (),
                                               peers=peer_context, metrics=target_candidate and target_candidate["metrics"],
                                               signed=signed)
                creative.extend(recommendation)
                if recommendation and not observation:
                    ad_id = target["ad_variant_id"]
                    cite(ad_id, "Ad catalog copy: " + self.store.ads[ad_id]["ad_copy"])
                if not creative:
                    node.update(status="UNVERIFIED", detail="no_supported_creative_recommendation")
            else:
                node.update(status="SKIPPED", detail="no_creative_request_or_candidate")
        test_pending = False
        condition = test_condition(question)
        with self.nodes.node(self.test, request["case_id"]) as node:
            if condition:
                # The request allows a follow-up test for one named ad, and only under a condition on its current
                # (eligible) cohort. Other funded ads do not stand in for it, and a pending count is not zero.
                ad_id = condition["ad_id"]
                cohort = [c for c in candidates if c["ad_id"] == ad_id
                          and not {"NON_CLIENT_AD", "SCOPE_INELIGIBLE"} & set(c["reasons"])]
                reports = [r for c in cohort for r in c["metrics"]["outcomes"] if r]
                for report in reports:
                    cite(report["report_id"], f"{report['event']} for {ad_id}: count {report['count']}; "
                                              f"reported {report['reported_on']}; settles {report['settles_on'] or 'n/a'}.")
                counts = [c["metrics"]["count"] for c in cohort]
                if condition["requires_settled_count"] is None:
                    reason, met = "The request's condition for this test cannot be checked from the records.", None
                elif not cohort or any(count is None for count in counts):
                    reason, met = (f"The settled count for {ad_id}'s current cohort is not established at the "
                                   f"{request['as_of']} cutoff (the outcome report is pending), so the condition "
                                   "is not met yet."), False
                elif sum(counts) != condition["requires_settled_count"]:
                    reason, met = (f"{ad_id}'s current cohort has a settled count of {sum(counts)}, not zero, so "
                                   "the request does not allow the follow-up test."), False
                else:
                    reason, met = None, True
                if met:
                    candidate = min(cohort, key=lambda c: c["scope_id"])
                    target = {"ad_variant_id": ad_id, "scope": {"scope_id": candidate["scope_id"]}}
                    seen = observation if observation and observation.get("source_id") in (
                        self.store.ads[ad_id]["media_path"], ad_id) else None
                    comparison, test_pending = self.test(request, target, remaining, seen, self.store,
                                                         scope_by_id[target["scope"]["scope_id"]], deliveries,
                                                         intent.get("test_change"))
                    comparison["condition"] = {**condition, "met": True,
                                               "source_ids": [r["report_id"] for r in reports]}
                    ad = self.store.ads[ad_id]
                    cite(ad_id, f"Test control caption: {ad['ad_copy']}. CTA: {ad['cta']}.")
                    comparisons.append(comparison)
                    if test_pending:
                        node.update(status="REVIEW", detail="test_feasibility_unresolved")
                else:
                    comparisons.append({"status": "not_proposed", "comparison_id": None, "base_ad_variant_id": ad_id,
                                        "condition": {**condition, "met": met}, "reason": reason,
                                        "source_ids": [request["case_id"], *(r["report_id"] for r in reports)]})
                    test_pending = met is None
                    node.update(status="REVIEW" if met is None else "SKIPPED",
                                detail="test_condition_unverifiable" if met is None else "test_condition_not_met")
            elif intent["test"] and allocations:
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
            elif intent["test"]:
                # A test needs a rollout-ready creative as its control. Nothing is fundable, so the ask is answered
                # with the reason rather than left blank.
                blocked = "; ".join(f"{c['ad_id']} in {c['scope_id']}: {', '.join(c['reasons'])}"
                                    for c in candidates if c["reasons"])
                comparisons.append({"status": "not_proposed", "comparison_id": None,
                                    "base_ad_variant_id": target["ad_variant_id"] if target else None,
                                    "reason": (f"No placement can be funded at the {request['as_of']} cutoff"
                                               + (f" ({blocked})" if blocked else "") + ", so there is no "
                                               "rollout-ready creative to serve as the test control. Propose the test "
                                               "once a placement clears its limits."),
                                    "source_ids": [request["case_id"]]})
                node.update(status="SKIPPED", detail="test_requested_without_funded_candidate")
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
            if CREDIT_CLAIM.search(question):
                rationale += " " + credit_assessment(isolation, request["as_of"])
            if reference_checks:
                rationale += " " + " ".join(reference_checks)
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

    def reference_verdict(self, request, delivery, scope_by_id):
        """Whether a named client delivery can benchmark this request: it needs an eligible scope and a settled
        report of the request's outcome by the cutoff."""
        cutoff, event = request["as_of"], request["success_event"]
        scope = scope_by_id.get(delivery["scope_id"]) or self.store.scope_by_id.get(delivery["scope_id"], {})
        history = self.store.outcomes.get((delivery["delivery_id"], event), ())
        settled = [r for r in history if r["reported_on"] <= cutoff and r["count"] is not None
                   and (not r["settles_on"] or r["settles_on"] <= cutoff)]
        problems = []
        if not scope.get("eligible"):
            problems.append(f"it ran in {delivery['scope_id']} ({scope.get('region') or 'unknown region'}), "
                            "which this request cannot fund")
        if not settled:
            problems.append(f"it has no settled {event} report by {cutoff}")
        if problems:
            counts = " and ".join(f"{delivery[k]} {k}" for k in ("clicks", "interactions") if delivery.get(k) is not None)
            return (f"{delivery['delivery_id']} is unsuitable as a performance benchmark: " + ", and ".join(problems)
                    + (f". Its {counts} are not qualifying outcomes." if counts else "."))
        return (f"{delivery['delivery_id']} is compatible as a performance benchmark: it ran in an eligible scope "
                f"({scope.get('region')}) with a settled {event} report by {cutoff}.")

    @staticmethod
    def rank(request, metric):
        if metric["primary"] is None or not metric["count"] or not metric["spend"]:
            return None
        if request["objective"] == "cost_per_outcome":
            return metric["primary"]
        if request["objective"] == "max_confirmed_outcomes":
            return -metric["count"] / metric["spend"]
        return -metric["primary"] / metric["spend"] if metric["primary"] > 0 else None

    def judge_requirements(self, requirements, observations, ad):
        """Judge signed creative requirements against recorded frame observations and catalog copy.

        The model must quote the observation or copy text it relies on; a verdict whose quotes cannot be
        found in that text falls back to unverified.
        """
        if not self.model.configured:
            return None
        facts = [o["detail"] for o in observations if o.get("detail")]
        facts += [text for o in observations for text in o.get("visible_text", ())]
        facts += [f"Catalog copy: {ad['ad_copy']}", f"CTA: {ad['cta']}"]
        answer = self.ask_once(
            "Decide whether the delivered creative meets each signed placement requirement, using only the "
            "recorded observations and copy. The signed record itself establishes the sign-off, handoff and "
            "approved package; judge only what the creative shows, says or leaves out. Return JSON with status (passes, fails or unverified) for all the "
            "requirements together, evidence (exact quotes copied from the observations or copy) and reason; you may "
            "add a requirements list with the same fields per requirement. Use unverified when the observations "
            "do not show enough to decide.\nRequirements: " + json.dumps(requirements, ensure_ascii=False)
            + "\nObservations and copy: " + json.dumps(facts, ensure_ascii=False),
            stage="planner_creative_judge")
        if not isinstance(answer, dict):
            return None
        normalized = " ".join(" ".join(facts).split()).casefold()

        def grounded_status(item):
            """The item's status if every quote it gives is found in the record, else unverified."""
            status = str(item.get("status", "")).strip().lower() if isinstance(item, dict) else ""
            quotes = item.get("evidence") if isinstance(item, dict) else None
            quotes = [q for q in quotes if isinstance(q, str) and q.strip()] if isinstance(quotes, list) else []
            found = [q for q in quotes if " ".join(q.split()).casefold() in normalized]
            if status not in ("passes", "fails", "unverified"):
                return None, found
            return (status if quotes and len(found) == len(quotes) else "unverified"), found

        # The model may answer overall, per requirement, or both: a grounded failure fails the set, and the set
        # passes only when every part it answered passes on grounded quotes.
        items = [item for item in answer.get("requirements", []) if isinstance(item, dict)] \
            if isinstance(answer.get("requirements"), list) else []
        parts = [grounded_status(item) for item in items + ([answer] if "status" in answer else [])]
        parts = [(status, found) for status, found in parts if status]
        if not parts:
            return None
        statuses = {status for status, _ in parts}
        status = "fails" if "fails" in statuses else "passes" if statuses == {"passes"} else "unverified"
        evidence = list(dict.fromkeys(q for _, found in parts for q in found))
        reason = answer.get("reason") if isinstance(answer.get("reason"), str) else "; ".join(
            item["reason"] for item in items if isinstance(item.get("reason"), str)) or None
        return {"status": status, "evidence": evidence, "method": "model judgement of recorded observations",
                "reason": reason}

    def language_findings(self, by_arm):
        """Compare each arm's copy language with its audience language setting."""
        arms = {}
        for arm_id, ds in sorted(by_arm.items()):
            copies = {self.store.ads[d["ad_id"]]["ad_copy"] for d in ds}
            settings = {self.store.scope_by_id[d["scope_id"]]["language"] for d in ds}
            detected = {copy_language(copy) for copy in copies}
            arms[arm_id] = (detected, settings)
        labels = {arm_id: {label for _, label in detected} for arm_id, (detected, _) in arms.items()}
        settings = {setting for _, arm_settings in arms.values() for setting in arm_settings}
        copy_differs = len({frozenset(value) for value in labels.values()}) > 1
        if not copy_differs and len(settings) < 2:
            return []
        parts = []
        for arm_id, (detected, arm_settings) in arms.items():
            verdicts = {language_matches(languages, setting) for languages, _ in detected for setting in arm_settings}
            fit = ("matches" if verdicts == {True} else "does not match" if verdicts == {False}
                   else "cannot be matched with")
            parts.append(f"{arm_id} copy is {' / '.join(sorted(labels[arm_id]))} and {fit} the audience "
                         f"language setting {', '.join(sorted(s or 'unreported' for s in arm_settings))}")
        finding = "Language check: " + "; ".join(parts) + "."
        if copy_differs and len(settings) == 1:
            finding += (" Both arms reached the same language setting, so the caption difference is a change of "
                        "copy language, not of audience language.")
        elif len(settings) > 1:
            finding += " The audience language setting also differs between arms."
        return [finding]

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
                                  segment and segment["segment_end_ms"])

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
            inspected = [self.inspect_model(path, w["start_ms"], w["end_ms"])
                         for w in windows] if windows else [self.inspect_model(path, None, None)]
            if all(inspected):
                return {"status": "verified", "windows": windows, "source_id": path,
                        "detail": " ".join(item["detail"] for item in inspected),
                        "reference": ", ".join(item["reference"] for item in inspected),
                        "visible_text": [text for item in inspected for text in item["visible_text"]],
                        "price_visible": combine_price_visible(item["price_visible"] for item in inspected),
                        "screened_claims": sum(item.get("screened_claims", 0) for item in inspected)}
            detail = "Visual details unverified: the delivered asset or representative frame evidence could not be checked."
        return {"status": "unverified", "detail": detail, "windows": windows, "source_id": path}

    @lru_cache(maxsize=512)
    def pictures(self, path, start, end):
        """The pictures one inspection sends: sampled frames of a video window, or every gallery image."""
        source = self.dataset / path
        try:
            if source.suffix.lower() == ".mp4":
                if end is None:
                    return None
                window = {"start_ms": start, "end_ms": end}
                times = representative_times([window])
                pictures = [frame(source, ms / 1000) for ms in times]
                reference = f"{window_label(window)} (frames {', '.join(f'{ms / 1000:.3f}s' for ms in times)})"
            else:
                # A gallery or carousel ad stores one image path per line; every image is shown to the model.
                files = [self.dataset / line.strip() for line in path.splitlines() if line.strip()]
                pictures = ["data:image/jpeg;base64," + base64.b64encode(item.read_bytes()).decode() for item in files]
                times = []
                reference = "image" if len(files) == 1 else f"images 1–{len(files)}"
        except (OSError, subprocess.SubprocessError):
            return None
        return tuple(pictures), tuple(times), reference

    def inspect_model(self, path, start, end):
        """A structured observation of the asset in a window. The prompt does not depend on the request, so
        cases that inspect the same asset and window share one model call (see ResponseCache)."""
        if not self.model.configured:
            return None
        sampled = self.pictures(path, start, end)
        if sampled is None:
            return None
        pictures, times, reference = sampled
        times = list(times)
        images = len(pictures) if not times else 0
        order = (f"Frame timestamps in order (ms): {times}." if times else
                 f"The {images} images are the ad's gallery cards in order; give each frame its image number "
                 "(1-based) and a null timestamp_ms." if images > 1 else
                 "There is one still image: return exactly one frame, with image 1 and a null timestamp_ms.")
        prompt = (
            "List what is visible in each supplied frame as structured elements. Return JSON: frames, a list of "
            "{timestamp_ms, image, elements}; each element is {kind, description, text}. kind is one of "
            + ", ".join(ELEMENT_KINDS) + ". description is a short depiction of what is seen (at most "
            f"{MAX_DESCRIPTION_WORDS} words, no quotation marks, no effects, causes, results or judgements). text is "
            "the exact on-screen text of that element, or null. Also return price_visible: true if an actual price "
            "is readable, false if the frames show none, null if you cannot tell. Do not infer audio, unsampled "
            f"frames, eligibility, approvals, records, performance or recommendations. {order} "
            f"List at most {MAX_ELEMENTS_PER_FRAME} elements per frame, the most prominent first, looking for: "
            f"{VISION_FOCUS}. Do not repeat an unchanged element's description in later frames; give it again "
            "with its text only.")
        key = ResponseCache.key({"model": str(self.model.name), "url": str(self.model.url), "prompt": prompt,
                                 "pictures": [hashlib.sha256(p.encode()).hexdigest() for p in pictures]})
        result = self.response_cache.get(
            key, lambda: self.model.ask(prompt, list(pictures), stage="planner_vision"),
            accept=lambda answer: screen_observation(answer, reference, path, times, images) is not None,
            stage="planner_vision")
        return screen_observation(result, reference, path, times, images)

    def creative(self, allocation, observation, question, funded=True, reasons=(), peers=(), metrics=None,
                 signed=None):
        ad_id = allocation["ad_variant_id"]
        ad = self.store.ads[ad_id]
        if NEW_BRIEF.search(question):
            return [self.creative_brief(allocation, observation, question, peers, metrics, signed)]
        if observation and observation.get("proposed_change"):
            return [{"ad_variant_id": ad_id, "element": "video opening", "reference": observation["reference"],
                     "proposed_change": observation["proposed_change"], "source_id": observation["source_id"],
                     "funded": funded}]
        status = "" if funded else (f"{ad_id} is not funded today ({', '.join(reasons) or 'no supported placement'}). "
                                    "Recommend what to keep or fix before it can run; do not recommend spending. ")
        if observation:
            element, reference, detail = "observed creative", observation["reference"], observation["detail"]
        elif ad["ad_copy"]:
            # The visual asset could not be checked, but the catalog copy and CTA are exact facts.
            element, reference = "copy", ad["ad_copy"]
            detail = f"Copy in {ad_id}: {ad['ad_copy']} CTA: {ad['cta'] or 'none'}."
            if ad["media_path"]:
                detail += (f" The visual asset {ad['media_path']} could not be verified at the cutoff, so recommend "
                           "only a copy or CTA change and make no claim about the visuals.")
        else:
            return []
        suggestion = self.ask_once(
            "Propose one creative recommendation grounded in this observation. Return proposed_change "
            "as a string. Do not claim a performance effect.\n" + status + detail + "\nQuestion: " + question,
            stage="planner_creative_edit")
        change = suggestion.get("proposed_change") if suggestion else None
        fallback = ("Keep the observed element in the supported rollout." if funded else
                    "Hold this creative until the listed blocks are resolved; keep the cited element for the next test.")
        return [{"ad_variant_id": ad_id, "element": element, "reference": reference,
                 "proposed_change": change if isinstance(change, str) and change.strip() else fallback,
                 "source_id": observation["source_id"] if observation else ad_id, "funded": funded,
                 **({} if observation or not ad["media_path"] else {"visual_status": "unverified"})}]

    def creative_brief(self, allocation, observation, question, peers=(), metrics=None, signed=None):
        """A production brief for one new creative: scene, headline, copy and CTA, with its evidence."""
        ad_id = allocation["ad_variant_id"]
        ad = self.store.ads[ad_id]
        evidence = {ad_id: f"Client copy: {ad['ad_copy']} CTA: {ad['cta']}"}
        for limit_id, text in (signed or {}).items():
            evidence[limit_id] = f"Signed placement condition the new creative must keep: {text}"
        if observation:
            evidence[observation["source_id"]] = f"Client creative as delivered: {observation['detail']}"
        for peer in peers:
            evidence[peer["ad_id"]] = f"{peer['brand']} peer copy: {peer['copy']} CTA: {peer['cta']}"
            if peer["visual"]:
                evidence[peer["visual_source_id"]] = f"{peer['brand']} peer visual: {peer['visual']}"
        if metrics:
            for report in [*metrics["outcomes"], *metrics["secondary"]]:
                if report:
                    evidence[report["report_id"]] = json.dumps(
                        {k: report.get(k) for k in ("event", "metric", "count", "numerator", "denominator")
                         if report.get(k) is not None})
        image = re.search(r"\b(?:still|image|photo|static)\b", question, re.I)
        video = re.search(r"\b(?:video|cut|opening|reel)\b", question, re.I)
        fmt_hint = "still image" if image else "video" if video else None
        answer = self.ask_once(
            "Write a production brief for one new creative the client could make. Use only the evidence. "
            "Return JSON with format (still image, video or text), scene (what the viewer sees or hears), "
            "headline, copy, cta, borrowed_detail (the cited client or peer detail the idea builds on, quoted), "
            "and source_ids (keys of the evidence you used). Keep every signed placement condition. "
            "Do not claim a performance effect.\n"
            f"Requested format: {fmt_hint or 'not stated'}\nQuestion: {question}\nEvidence: "
            + json.dumps(evidence, ensure_ascii=False), stage="planner_creative_brief")
        fields = ("format", "scene", "headline", "copy", "cta", "borrowed_detail")
        if answer and all(isinstance(answer.get(k), str) and answer[k].strip() for k in ("scene", "headline", "cta")):
            brief = {k: answer[k].strip() if isinstance(answer.get(k), str) and answer[k].strip() else None
                     for k in fields}
            used = [i for i in answer.get("source_ids", []) if isinstance(i, str) and i in evidence] \
                if isinstance(answer.get("source_ids"), list) else []
            status = "drafted"
        else:
            # Without a model, keep only exact catalog facts and leave the scene to be written.
            first_line = re.split(r"(?<=[.!?])\s+", ad["ad_copy"] or "")[0] or None
            brief = {"format": fmt_hint, "scene": None, "headline": first_line, "copy": ad["ad_copy"] or None,
                     "cta": ad["cta"], "borrowed_detail": None}
            used, status = [ad_id], "catalog_facts_only"
        if signed:
            # Signed conditions are carried verbatim, whatever the draft says.
            brief["must_keep"] = list(signed.values())
            used = list(dict.fromkeys([*used, *signed]))
        brief["format"] = brief["format"] or fmt_hint
        return {"ad_variant_id": None, "base_ad_variant_id": ad_id, "element": "new creative brief",
                "brief": brief, "brief_status": status,
                "reference": observation["reference"] if observation else ad["ad_copy"],
                "source_id": (used or [ad_id])[0], "source_ids": used or [ad_id],
                "proposed_change": " ".join(f"{k.replace('_', ' ').capitalize()}: {v if isinstance(v, str) else ' '.join(v)}"
                                            for k, v in brief.items() if v)}

    @staticmethod
    def test(request, allocation, remaining, observation, source, scope, deliveries, interpreted_change=None):
        return design_test(request, allocation, remaining, observation, source, scope, deliveries, interpreted_change)
