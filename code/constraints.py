"""Source-backed business constraints and booking economics."""
import math
import re
from decimal import Decimal

MONEY = r"\$([0-9]+(?:\.[0-9]+)?)"
CONTRIBUTION = re.compile(MONEY + r"(?: per qualifying (?:unit|order))? for (ad_\d+)\b", re.I)
BOOKING_TERMS = re.compile(r"full " + MONEY + r" booking\..*?Contribution is " + MONEY +
                           r" per qualifying order", re.I)
DIMENSIONS = ("ad_id", "scope_id", "region", "country", "audience", "channel")


def rule_constraints(text):
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        minimum = re.search(r"\bat least (\d+) confirmed outcomes\b", sentence, re.I)
        if minimum:
            yield {"kind": "minimum_confirmed_outcomes", "limit": int(minimum[1]), "source_text": sentence}
        if re.search(r"\brequire (?:zero live-mode misroutes|a clean live-mode audit)\b", sentence, re.I):
            yield {"kind": "metric_limit", "metric": "live_mode_misrouting_rate", "unit": "count",
                   "operator": "<=", "limit": 0, "source_text": sentence}
        if re.search(r"\buse at most one\b", sentence, re.I):
            yield {"kind": "maximum_allocations", "limit": 1, "source_text": sentence}
        if re.search(r"\bfull-budget alternatives\b", sentence, re.I):
            yield {"kind": "full_budget_reservation", "source_text": sentence}
        if re.search(r"\bcontribution\b", sentence, re.I):
            dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", sentence)
            for amount, ad_id in CONTRIBUTION.findall(sentence):
                yield {"kind": "ad_contribution", "ad_id": ad_id, "amount": float(amount),
                       "available_on": max(dates, default=""), "source_text": sentence}
        restriction = re.search(r"\b(do not fund|exclude|only fund|fund only)\s+(ad_\d+|scope_\d+)\b",
                                sentence, re.I)
        if restriction:
            ad_or_scope = restriction[2].lower()
            yield {"kind": "allocation_restriction", "dimension": "ad_id" if ad_or_scope.startswith("ad_")
                   else "scope_id", "mode": "allow" if "only" in restriction[1].lower() else "exclude",
                   "values": [ad_or_scope], "source_text": sentence}


# Numeric comparisons a request may state; the same set the evaluator accepts.
COMPARISONS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
               ">=": lambda a, b: a >= b, "=": lambda a, b: a == b, "!=": lambda a, b: a != b}


def canonical_constraint(item):
    if not isinstance(item, dict) or not isinstance(item.get("source_text"), str):
        return None
    quote = item["source_text"]
    kind = item.get("kind")
    result = {"kind": kind, "source_text": quote}
    if kind in ("minimum_confirmed_outcomes", "maximum_allocations", "metric_limit"):
        limit = item.get("limit")
        if type(limit) not in (int, float) or not 0 <= limit < math.inf:
            return None
        if kind == "metric_limit":
            metric, unit, operator = (item.get(key) for key in ("metric", "unit", "operator"))
            if not isinstance(metric, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", metric):
                return None
            if unit not in ("percent", "count") or operator not in COMPARISONS:
                return None
            if unit == "count" and limit == int(limit):
                # Whole counts: a strict bound is the next whole number inclusive, as the evaluator reads it.
                if operator == ">":
                    operator, limit = ">=", int(limit) + 1
                elif operator == "<" and limit > 0:
                    operator, limit = "<=", int(limit) - 1
                elif operator == "=" and limit == 0:
                    operator = "<="
            result.update(metric=metric, unit=unit, operator=operator)
        if (kind != "metric_limit" or result["unit"] == "count") and limit != int(limit):
            return None
        result["limit"] = limit
    elif kind == "ad_contribution":
        ad_id, amount = item.get("ad_id"), item.get("amount")
        if not isinstance(ad_id, str) or not re.fullmatch(r"ad_\d+", ad_id) or ad_id not in quote:
            return None
        if type(amount) not in (int, float) or amount not in {float(n) for n in re.findall(MONEY, quote)}:
            return None
        result.update(ad_id=ad_id, amount=amount,
                      available_on=max(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", quote), default=""))
    elif kind == "allocation_restriction":
        dimension, mode, values = (item.get(key) for key in ("dimension", "mode", "values"))
        if dimension not in DIMENSIONS or mode not in ("allow", "exclude"):
            return None
        if not isinstance(values, list) or not values or not all(
                isinstance(value, str) and value.strip() and value.casefold() in quote.casefold() for value in values):
            return None
        # An id restriction must name real ids: "general-guide" is a description, not a scope_id, and an allow-list
        # of it would block every placement.
        id_format = {"ad_id": r"ad_\d+", "scope_id": r"scope_\d+"}.get(dimension)
        if id_format and not all(re.fullmatch(id_format, value.strip(), re.I) for value in values):
            return None
        result.update(dimension=dimension, mode=mode, values=values)
    elif kind != "full_budget_reservation":
        return None
    return result



# A leading article or country qualifier does not change which region is named ("the West Midlands",
# "US Northeast"); dataset names that carry one ("US Pacific") still match literally first.
REGION_QUALIFIERS = ("the", "us", "usa", "u_s", "united_states", "uk", "u_k", "gb", "united_kingdom", "great_britain")


def without_qualifiers(key):
    for qualifier in REGION_QUALIFIERS:
        if key.startswith(qualifier + "_") and len(key) > len(qualifier) + 1:
            return without_qualifiers(key[len(qualifier) + 1:])
    return key


def restriction_matches(dimension, actual, values):
    """Whether a dataset value is named by a request value: exact after normalizing case and separators; for
    regions also after dropping a leading article or country qualifier; for channels a platform name also names
    its placements ("LinkedIn" -> linkedin_feed)."""
    def norm(text):
        return re.sub(r"[^0-9a-z]+", "_", str(text).casefold()).strip("_")
    actual = norm(actual)
    return any(actual == norm(v) or (dimension == "channel" and actual.startswith(norm(v) + "_")) or
               (dimension == "region" and without_qualifiers(actual) == without_qualifiers(norm(v))) for v in values)


def booking_economics(request, constraints, ad_id, limits):
    """Return the applicable per-outcome terms and their provenance."""
    reservation = any(rule["kind"] == "full_budget_reservation" for rule in constraints)
    price = Decimal(request["budget_usd"]) if reservation else None
    incentive = Decimal(request.get("incentive_cost_usd") or "0")
    shared = request.get("outcome_value_usd")
    if shared:
        return price, Decimal(shared), incentive, []
    if reservation:
        signed = [(record, match) for record in limits
                  if (match := BOOKING_TERMS.search(record["reason"] or "")) and Decimal(match[1]) == price]
        amounts = {Decimal(match[2]) for _, match in signed}
        if signed:
            return price, next(iter(amounts)) if len(amounts) == 1 else None, incentive, [
                {"source_id": record["limit_id"], "source_text": record["reason"]} for record, _ in signed]
    applicable = [rule for rule in constraints if rule["kind"] == "ad_contribution"
                  and rule["ad_id"] == ad_id and rule["available_on"] <= request["as_of"]]
    effective = max((rule["available_on"] for rule in applicable), default="")
    active = [rule for rule in applicable if rule["available_on"] == effective]
    amounts = {Decimal(str(rule["amount"])) for rule in active}
    return price, next(iter(amounts)) if len(amounts) == 1 else None, incentive, [
        {"source_id": rule["source_id"], "source_text": rule["source_text"]} for rule in active]


def net_value(count, spend, contribution, incentive, price=None):
    if count is None or contribution is None:
        return None, None
    historical_spend = Decimal(str(spend))
    if price is None:
        return float(count * (contribution - incentive) - historical_spend), None
    if historical_spend <= 0:
        return None, None
    projected = int(price * count // historical_spend)
    return float(projected * (contribution - incentive) - price), projected
