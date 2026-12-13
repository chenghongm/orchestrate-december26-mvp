"""Peer evidence and case-specific test design."""
import re
from datetime import date, timedelta
from decimal import Decimal

from evidence import latest

PRICE = r"\$([\d,]+(?:\.\d+)?)"
DELIVERIES = re.compile(r"\bdelivery_\d+\b", re.I)
WINDOW = re.compile(r"(\d{4}-\d{2}-\d{2})\s+(?:through|to|–)\s+(\d{4}-\d{2}-\d{2})")
SCOPE_FIELDS = ("country", "region", "audience", "channel", "device", "os", "language", "age_band")


def peer_extracts(source, request):
    for delivery_id in dict.fromkeys(DELIVERIES.findall(request["question"])):
        delivery = source.delivery.get(delivery_id.lower())
        if not delivery or delivery["delivery_date"] > request["as_of"]:
            continue
        ad = source.ads.get(delivery["ad_id"], {})
        if ad.get("ad_source") == "peer" and ad.get("campaign_id") == request["campaign_id"]:
            yield delivery


def check_peer(source, request, peer, clients):
    cutoff = request["as_of"]
    ad = source.ads[peer["ad_id"]]
    scope = source.scope_by_id[peer["scope_id"]]
    ids = {peer["delivery_id"], *(d["delivery_id"] for d in clients)}
    reports = {(delivery_id, event): report for (delivery_id, event), history in source.outcomes.items()
               if delivery_id in ids and (report := latest(history, cutoff))
               and report["count"] is not None and (not report["settles_on"] or report["settles_on"] <= cutoff)}
    peer_reports = [r for (delivery_id, _), r in reports.items() if delivery_id == peer["delivery_id"]]
    peer_outcome = next((r for r in peer_reports if r["stage"] == "outcome"), None)
    outcome_match = bool(peer_outcome and peer_outcome["event"] == request["success_event"])
    compatible_audience = any(all(source.scope_by_id[d["scope_id"]][k] == scope[k] for k in SCOPE_FIELDS)
                              for d in clients)
    engagement_requested = bool(re.search(r"engagement target|benchmark|outbound clicks?|interaction", request["question"], re.I))
    peer_engagement = next((r for r in peer_reports if r["event"] in ("engagement_interaction", "outbound_click")), None)
    client_engagement = [r for (delivery_id, _), r in reports.items()
                         if delivery_id != peer["delivery_id"] and r["event"] in ("engagement_interaction", "outbound_click")]
    comparable_measurement = False
    for local in client_engagement if engagement_requested else []:
        if not peer_engagement or local["event"] != peer_engagement["event"]:
            continue
        a, b = (r.get("measurement_definition") or "" for r in (local, peer_engagement))
        if a and a == b and WINDOW.search(a):
            comparable_measurement = True
    objective_compatible = outcome_match and bool(peer_outcome["measurement_definition"]) and any(
        (r := reports.get((d["delivery_id"], request["success_event"]))) and
        r["measurement_definition"] == peer_outcome["measurement_definition"] for d in clients)
    usable = compatible_audience and objective_compatible and comparable_measurement
    source_ids = [peer["delivery_id"], ad["ad_id"], scope["scope_id"],
                  *(r["report_id"] for r in peer_reports + client_engagement)]
    return {
        "delivery_id": peer["delivery_id"], "ad_variant_id": ad["ad_id"], "brand": ad["brand"],
        "audience_compatible": compatible_audience, "objective_compatible": objective_compatible,
        "outcome_definition_compatible": outcome_match and objective_compatible,
        "engagement_measurement_and_window_compatible": comparable_measurement,
        "can_benchmark_performance": usable,
        "peer_engagement_definition": peer_engagement and peer_engagement["measurement_definition"],
        "client_engagement_definitions": [r["measurement_definition"] for r in client_engagement],
        "engagement_report_details": {
            r["report_id"]: f"{r['event']}: {r['count']}; {r['measurement_definition']}"
            for r in ([peer_engagement] if peer_engagement else []) + client_engagement
        },
        "peer_outcome_definition": peer_outcome and peer_outcome["measurement_definition"],
        "client_outcome": request["success_event"], "cta": ad["cta"], "copy": ad["ad_copy"],
        "source_ids": source_ids,
    }


def design_test(request, allocation, remaining, observation, source, scope, deliveries, interpreted_change=None):
    question = request["question"]
    suggested = observation and observation.get("proposed_change")
    cue = re.search(r"\b((?:[\w-]+\s+){1,3}cue)\s+earlier\b", question, re.I)
    if cue:
        words = re.sub(r"^(?:buyers?|customers?|shoppers?|viewers?)\s+(?:an?\s+)?|^(?:an?\s+)", "", cue[1], flags=re.I)
        element = f"timing of the {words}"
        catalog = source.ads[allocation["ad_variant_id"]]
        caption_cue = next((line for line in re.split(r"(?<=[.!?])\s+", catalog["ad_copy"] or "")
                            if re.search(r"\bsizes?\b", line, re.I)), None)
        treatment = (f"Move the existing {words}, “{caption_cue}”, to the first caption line."
                     if caption_cue else f"Show the existing {words} at the start in the same creative format.")
        test_quote = cue[0]
    elif interpreted_change:
        element, treatment = (interpreted_change[key] for key in ("variable", "treatment"))
        test_quote = interpreted_change["source_text"]
    elif suggested:
        element, treatment = "opening scene", suggested
        test_quote = None
    elif focus := re.search(r"\bwhether\s+([^.!?]{3,90}?)\s+"
                            r"(?:helps?|makes?|increases?|improves?|reduces?|changes?|works)\b", question, re.I):
        element = focus[1]
        treatment = f"Test {element} as the only change to the approved creative."
        test_quote = focus[0]
    elif observation and observation.get("status") == "verified":
        element = "opening caption wording"
        treatment = "Test a shorter first caption line while keeping the verified on-screen cue and offer unchanged."
        test_quote = None
    else:
        quoted = re.search(r'[“"]([^”"]+)[”"]', question)
        element = "opening caption wording"
        caption = source.ads[allocation["ad_variant_id"]]["ad_copy"] or ""
        test_quote = quoted[0] if quoted else None
        treatment = (f"Lead with “{quoted[1]}” in the opening caption." if quoted else
                     f"Test a shorter opening for the current caption “{caption}”, preserving its offer and CTA.")
    location = scope.get("region") or scope.get("country")
    direction = ("lowers cost per confirmed outcome" if request["objective"] == "cost_per_outcome" else
                 f"improves {request['objective']}")
    proposal = {"status": "proposed", "comparison_id": None, "base_ad_variant_id": allocation["ad_variant_id"],
                "scope": {"scope_id": scope["scope_id"]}, "arms": ["current approved creative", treatment],
                "varied": [element], "held_fixed": [f"{location} audience" if location else "audience",
                "placement", "offer", "CTA", "destination", "asset and cue content apart from the specified change",
                "equal media spend", "outcome definition", "measurement window"],
                "decision_rule": f"Randomize eligible subjects. Switch after both arms settle only if the variant "
                f"{direction} for {request['success_event']} and {request['secondary_metric']} remains "
                f"{request['secondary_operator']} {request['secondary_limit_pct']}%.",
                "source_ids": [request["case_id"], scope["scope_id"], allocation["ad_variant_id"]]}
    if test_quote:
        proposal["request_source_text"] = test_quote
    if observation and observation.get("source_id"):
        proposal["source_ids"].append(observation["source_id"])
    price = re.search(PRICE + r"(?:\s+of\s+\w+(?:\s+\w+){0,3})?(?:\s+|\s*-\s*)"
                      r"(?:per|(?:for\s+)?each)[\s-]+arm", question, re.I)
    fee = re.search(PRICE + r"\s+(?:one-time|setup)\s+(?:setup\s+)?fee", question, re.I)
    priced = price is not None
    cost_requested = bool(re.search(r"per arm|setup fee|test budget|test slot|\bcost\b.{0,35}\btest\b", question, re.I))
    if priced or cost_requested:
        arm_price = Decimal(price[1].replace(",", "")) if price else None
        setup = Decimal(fee[1].replace(",", "")) if fee else Decimal(0)
        cost = 2 * arm_price + setup if arm_price is not None else None
        proposal.update(estimated_cost_usd=float(cost) if cost is not None else None,
                        available_for_test_usd=remaining,
                        media_per_arm_usd=float(arm_price) if arm_price is not None else None,
                        setup_fee_usd=float(setup) if fee else None,
                        fits_budget=cost <= Decimal(str(remaining)) if cost is not None else None)
    timing_requested = bool(re.search(r"review date|deadline|results? by|test slot|settle by", question, re.I))
    deadline = re.search(r"(?:results?|review|settle|readout)[^.?!]{0,50}?\b(\d{4}-\d{2}-\d{2})\b", question, re.I)
    duration = re.search(r"\b(\d+)\s*[- ]day(?:s)?\s+(?:run|delivery|test|flight)\b|"
                         r"\b(?:run|deliver|test)\s+for\s+(\d+)\s+days\b", question, re.I)
    run_days = int(duration[1] or duration[2]) if duration else None
    lag, review_windows, timing_refs = [], [], []
    for delivery in deliveries:
        if delivery["scope_id"] != scope["scope_id"] or delivery["ad_id"] != allocation["ad_variant_id"]:
            continue
        outcome, secondary = source.snapshots(delivery["delivery_id"], request["as_of"], request["success_event"],
                                               request["secondary_metric"])
        if outcome and outcome["count"] is not None:
            lag.append((date.fromisoformat(outcome["settles_on"] or outcome["reported_on"]) -
                        date.fromisoformat(delivery["delivery_date"])).days)
            timing_refs.append(outcome["report_id"])
        if secondary and secondary["window_days"] is not None:
            lag.append(secondary["window_days"])
            review_windows.append(secondary["window_days"])
            timing_refs.append(secondary["report_id"])
    if timing_requested or deadline:
        historical = max(lag) if lag else None
        minimum = max(review_windows) if review_windows else None
        start = date.fromisoformat(request["as_of"])
        earliest = (start + timedelta(days=minimum + (run_days or 0))) if minimum is not None else None
        estimate = (start + timedelta(days=historical + (run_days or 0))) if historical is not None else None
        decision_deadline = request.get("decision_deadline")
        proposal["timing"] = {"delivery_days": run_days, "historical_reporting_or_review_days": historical,
                              "minimum_review_window_days": minimum,
                              "test_result_deadline": deadline[1] if deadline else None,
                              "decision_deadline": decision_deadline,
                              "earliest_result_lower_bound": earliest.isoformat() if earliest else None,
                              "historical_lag_estimate_if_delivery_starts_now": estimate.isoformat() if estimate else None,
                              "can_inform_current_decision": (False if earliest and decision_deadline and
                                                               earliest > date.fromisoformat(decision_deadline) else None),
                              "source_ids": sorted(set(timing_refs))}
        if deadline:
            days = (date.fromisoformat(deadline[1]) - date.fromisoformat(request["as_of"])).days
            fits = None
            if minimum is not None and days < minimum:
                fits = False
            elif run_days is not None and historical is not None:
                fits = days >= run_days + historical
            proposal["fits_deadline"] = fits
        if not deadline:
            proposal["timing"]["note"] = "Confirm delivery duration and the test result deadline before booking the test."
    unresolved = (cost_requested and not priced) or (timing_requested and (
        not deadline or proposal.get("fits_deadline") is None))
    return proposal, unresolved
