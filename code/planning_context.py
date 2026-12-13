"""Peer evidence and case-specific test design."""
import re
from datetime import date, timedelta
from decimal import Decimal

from evidence import latest

PRICE = r"\$([\d,]+(?:\.\d+)?)"
DELIVERIES = re.compile(r"\bdelivery_\d+\b", re.I)
WINDOW = re.compile(r"(\d{4}-\d{2}-\d{2})\s+(?:through|to|–)\s+(\d{4}-\d{2}-\d{2})")
SCOPE_FIELDS = ("country", "region", "audience", "channel", "device", "os", "language", "age_band")


MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december")
DATE = r"(\d{4}-\d{2}-\d{2}|(?:" + "|".join(MONTHS) + r")\s+\d{1,2})"
NUMBER_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
SENTENCE = re.compile(r"(?<=[.!?])\s+")
QUOTE_FIELDS = {
    "media_per_arm_usd": re.compile(PRICE + r"\s+(?:for each|per|each)\s+arm", re.I),
    "total_usd": re.compile(r"costs?\s+" + PRICE + r"\s+total", re.I),
    "setup_fee_usd": re.compile(r"setup(?:\s+fee)?\s+is\s+" + PRICE + r"|" + PRICE
                                + r"\s+(?:once|one-time(?:\s+setup)?)", re.I),
    "required_per_arm": re.compile(r"\b(?:must book|takes|needs)\s+(\d+)", re.I),
    "available_per_arm": re.compile(r"(\d+)\s+(?:available|approved\s+unique\s+\w+|unique\s+\w+\s+available)"
                                    r"\s+per arm", re.I),
    "assigned_per_day": re.compile(r"(\d+)\s+assigned\s+per arm (?:per|each) day|"
                                   r"(?:assign|deliver|delivers)\s+(\d+)\s+per arm (?:per|each) day", re.I),
}
SLOT = re.compile(r"^(\w+)\s+costs?\s+\$", re.I)
QUOTE_START = re.compile(r"(?:test slot is|begins|\bstart(?:s|ing)?(?:\s+on)?)\s+" + DATE, re.I)
REVIEW_DAYS = re.compile(r"allow\s+(\w+)\s+(?:more\s+)?days?\s+after delivery", re.I)
RESULT_DEADLINE = re.compile(r"\b(?:results?|report|settle|readout|review|deadline)\b", re.I)


def parse_date(text, cutoff):
    """An ISO date, or a month and day in the cutoff's year (the next year if that would precede the cutoff by months)."""
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return date.fromisoformat(text)
    month, day = text.split()
    base = date.fromisoformat(cutoff)
    value = date(base.year, MONTHS.index(month.lower()) + 1, int(day))
    return value.replace(year=base.year + 1) if (base - value).days > 180 else value


def question_deadline(question, cutoff):
    """The result date the question asks the test to meet."""
    for sentence in SENTENCE.split(question):
        if RESULT_DEADLINE.search(sentence) and (found := re.search(DATE, sentence, re.I)):
            return parse_date(found[1], cutoff), found[0]
    return None, None


def number(text):
    return int(text) if text.isdigit() else NUMBER_WORDS.get(text.lower())


def signed_test_quote(source, scope_id, ad_id, cutoff):
    """Slots priced in the current signed limit record for this ad and scope, with start date and review days."""
    for row in source.ad_constraints(scope_id, ad_id, cutoff):
        text = row["reason"]
        start, review = QUOTE_START.search(text), REVIEW_DAYS.search(text)
        sentences = SENTENCE.split(text)
        named = [s for s in sentences if SLOT.search(s)]
        parts = [(SLOT.search(s)[1].lower(), s) for s in named] or [("signed", text)]
        slots = []
        for name, part in parts:
            slot = {"name": name}
            for field, pattern in QUOTE_FIELDS.items():
                found = pattern.search(part)
                value = next((g for g in found.groups() if g), None) if found else None
                slot[field] = (float(value.replace(",", "")) if field.endswith("_usd") else int(value)) \
                    if value else None
            if re.search(r"no setup (?:charge|fee)", part, re.I):
                slot["setup_fee_usd"] = 0.0
            if (slot["media_per_arm_usd"] is None and slot["total_usd"] is None) or slot["required_per_arm"] is None:
                continue
            slots.append(slot)
        if slots and start and review and number(review[1]) is not None:
            return {"source_id": row["limit_id"], "source_text": text, "start": parse_date(start[1], cutoff),
                    "review_days": number(review[1]), "exclusive": bool(re.search(r"mutually exclusive", text, re.I)),
                    "slots": slots}
    return None


def assess_quote(quote, remaining, deadline):
    """Cost, capacity and result date per slot; pick the largest slot that fits all three."""
    assessed = []
    for slot in quote["slots"]:
        cost = (Decimal(str(slot["total_usd"])) if slot["total_usd"] is not None else
                2 * Decimal(str(slot["media_per_arm_usd"])) + Decimal(str(slot["setup_fee_usd"] or 0)))
        required, available, per_day = (slot[k] for k in ("required_per_arm", "available_per_arm", "assigned_per_day"))
        delivery_days = -(-required // per_day) if per_day else None
        result = (quote["start"] + timedelta(days=delivery_days + quote["review_days"])
                  if delivery_days is not None else None)
        row = {**slot, "cost_usd": float(cost), "delivery_days": delivery_days,
               "result_date": result.isoformat() if result else None,
               "capacity_ok": available >= required if available is not None else None,
               "fits_budget": cost <= Decimal(str(remaining)),
               "fits_deadline": result <= deadline if result and deadline else None}
        gaps = []
        if row["capacity_ok"] is False:
            gaps.append(f"{required - available} more eligible recipients per arm")
        if row["fits_budget"] is False:
            gaps.append(f"${cost - Decimal(str(remaining))} more test budget")
        if row["fits_deadline"] is False:
            gaps.append(f"a result deadline of {result.isoformat()} or later, or a start "
                        f"{(result - deadline).days} day(s) earlier")
        row["feasible"] = all(row[k] is True for k in ("capacity_ok", "fits_budget", "fits_deadline"))
        row["needed_to_run"] = gaps
        assessed.append(row)
    feasible = [row for row in assessed if row["feasible"]]
    chosen = max(feasible, key=lambda row: row["required_per_arm"]) if feasible else None
    return assessed, chosen


COMPETITORS = re.compile(r"\b(?:competitors?|competing|rivals?|similar (?:compan(?:y|ies)|brands?)|other brands?)\b", re.I)


# "Recommend a follow-up creative test for ad_46 only if the current cohort has a settled count of zero."
FOLLOW_UP_TEST = re.compile(r"\b(?:recommend|propose|plan|run)\s+(?:a\s+|any\s+|the\s+)?(?:follow[- ]up\s+)?"
                            r"(?:[\w-]+\s+){0,2}test\s+for\s+(ad_\d+)\s+only\s+(?:if|when|while)\b([^.!?]*)", re.I)
ZERO_SETTLED = re.compile(r"\bsettled\s+(?:confirmed\s+)?(?:outcome\s+)?count\s+(?:of|is)\s+(?:zero|0)\b", re.I)


def test_condition(question):
    """A follow-up test the request allows for one ad only under a condition, or None.

    requires_settled_count is 0 for "only if ... settled count of zero"; None when the condition is not one
    the planner can check, in which case no test is proposed and the case goes to review.
    """
    found = FOLLOW_UP_TEST.search(question)
    if not found:
        return None
    return {"ad_id": found[1].lower(), "source_text": found[0].strip(),
            "requires_settled_count": 0 if ZERO_SETTLED.search(found[2]) else None}


def plain(text):
    return re.sub(r"[’'`]", "", text or "").casefold()


def peer_extracts(source, request):
    """Peer deliveries the request points to: named delivery IDs, or a named peer brand's ads."""
    cutoff, question = request["as_of"], request["question"]
    named = set()
    for delivery_id in dict.fromkeys(DELIVERIES.findall(question)):
        delivery = source.delivery.get(delivery_id.lower())
        if not delivery or delivery["delivery_date"] > cutoff:
            continue
        ad = source.ads.get(delivery["ad_id"], {})
        if ad.get("ad_source") == "peer" and ad.get("campaign_id") == request["campaign_id"]:
            named.add(ad["ad_id"])
            yield delivery
    peers = [ad for ad in source.ads.values()
             if ad["ad_source"] == "peer" and ad["campaign_id"] == request["campaign_id"] and ad["ad_id"] not in named]
    text = plain(question)
    wanted = [ad for ad in peers if ad.get("brand") and plain(ad["brand"]) in text]
    if not wanted and COMPETITORS.search(question):
        wanted = peers
    if not wanted:
        return
    client_regions = {scope["region"] for scope in source.scopes.get((request["case_id"],), ()) if scope["eligible"]}
    deliveries_by_ad = {}
    for delivery in source.delivery.values():
        if delivery["ad_id"] in {ad["ad_id"] for ad in wanted} and delivery["delivery_date"] <= cutoff:
            deliveries_by_ad.setdefault(delivery["ad_id"], []).append(delivery)
    for ad in sorted(wanted, key=lambda ad: ad["ad_id"]):
        # One delivery per peer ad: prefer a market the client can fund, then the most recent.
        options = deliveries_by_ad.get(ad["ad_id"], [])
        if options:
            yield max(options, key=lambda d: (source.scope_by_id.get(d["scope_id"], {}).get("region") in client_regions,
                                              d["delivery_date"], d["delivery_id"]))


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
    cutoff, decision_deadline = request["as_of"], request.get("decision_deadline")
    asked_by, asked_text = question_deadline(question, cutoff)
    quote = signed_test_quote(source, scope["scope_id"], allocation["ad_variant_id"], cutoff)
    if quote:
        # The signed quote prices the slot and fixes its start, delivery rate and review days.
        assessed, chosen = assess_quote(quote, remaining, asked_by or (
            date.fromisoformat(decision_deadline) if decision_deadline else None))
        pick = chosen or assessed[0]
        result = date.fromisoformat(pick["result_date"]) if pick["result_date"] else None
        proposal["source_ids"].append(quote["source_id"])
        proposal.update(estimated_cost_usd=pick["cost_usd"], available_for_test_usd=remaining,
                        media_per_arm_usd=pick["media_per_arm_usd"], setup_fee_usd=pick["setup_fee_usd"],
                        fits_budget=pick["fits_budget"], fits_deadline=pick["fits_deadline"],
                        feasible=chosen is not None,
                        signed_quote={"source_id": quote["source_id"], "start_date": quote["start"].isoformat(),
                                      "review_days": quote["review_days"], "mutually_exclusive": quote["exclusive"],
                                      "selected_slot": chosen["name"] if chosen else None, "slots": assessed})
        proposal["timing"] = {
            "start_date": quote["start"].isoformat(), "delivery_days": pick["delivery_days"],
            "review_days": quote["review_days"], "result_date": pick["result_date"],
            "test_result_deadline": asked_by.isoformat() if asked_by else None,
            "decision_deadline": decision_deadline,
            "can_inform_current_decision": (result <= date.fromisoformat(decision_deadline)
                                            if result and decision_deadline else None),
            "source_ids": [quote["source_id"]]}
        if asked_text:
            proposal["timing"]["deadline_source_text"] = asked_text
        if not chosen:
            proposal["needed_to_run"] = {row["name"]: row["needed_to_run"] for row in assessed}
        return proposal, any(pick[key] is None for key in ("capacity_ok", "fits_budget", "fits_deadline"))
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
    timing_requested = bool(re.search(r"review date|deadline|results? by|test slot|settle by|report by|readout",
                                      question, re.I))
    deadline = asked_by and asked_by.isoformat()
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
        proposal["timing"] = {"delivery_days": run_days, "historical_reporting_or_review_days": historical,
                              "minimum_review_window_days": minimum,
                              "test_result_deadline": deadline,
                              "decision_deadline": decision_deadline,
                              "earliest_result_lower_bound": earliest.isoformat() if earliest else None,
                              "historical_lag_estimate_if_delivery_starts_now": estimate.isoformat() if estimate else None,
                              "can_inform_current_decision": (False if earliest and decision_deadline and
                                                               earliest > date.fromisoformat(decision_deadline) else None),
                              "source_ids": sorted(set(timing_refs))}
        if deadline:
            days = (asked_by - date.fromisoformat(request["as_of"])).days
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
