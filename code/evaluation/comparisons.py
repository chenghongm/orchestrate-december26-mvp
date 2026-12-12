"""Check delivery-level completed comparisons against the published plan."""
import re
from collections import defaultdict
from decimal import Decimal

RETROSPECTIVE = re.compile(
    r"\b(?:completed|finished|settled|recorded|existing|prior|published|historical)\s+(?:(?:A/B|split)\s+)?"
    r"(?:test|comparison|experiment)|\bwhat (?:did|does) (?:the |this )?(?:A/B |split )?"
    r"(?:test|comparison|experiment) (?:show|find|support)|\bcompare\b[^.!?]{0,70}\barms\b", re.I)
OMISSION = re.compile(
    r"\b(?:no (?:completed|settled|usable|comparable|recorded|reported) (?:comparison|test|experiment)|"
    r"(?:comparison|test|experiment|arm|result)\b[^.!?]{0,65}\b(?:pending|unavailable|not (?:yet )?"
    r"(?:reported|settled|completed|comparable)))\b", re.I)
FIELDS = re.compile(r"\s*[,;|]\s*")
NUMBER = r"(?:unavailable|pending|[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[+-]?\d+)?)(?![\w.,]\d|\w)"
PRIMARY = re.compile(r"\bprimary(?:\s+metric)?(?:\s*[:=]\s*|\s+)\$?\s*(" + NUMBER + r")", re.I)
SECONDARY = re.compile(r"\bsecondary(?:\s+metric)?(?:\s*[:=]\s*|\s+)(" + NUMBER + r")%?", re.I)
SPEND = re.compile(r"\$\s*(" + NUMBER + r")\s+spend\b|\bspend\s*(?::|=|\bwas\b)\s*\$?\s*(" + NUMBER + r")", re.I)
OUTCOMES = re.compile(r"(" + NUMBER + r")\s+(?:confirmed\s+)?qualifying outcomes?\b|"
                      r"\b(?:qualifying )?outcomes?\s*[:=]\s*(" + NUMBER + r")", re.I)
RATE_PAIR = re.compile(SECONDARY.pattern + r"\s*\(\s*(" + NUMBER + r")\s*/\s*(" + NUMBER + r")", re.I)
NUMERATOR = re.compile(r"\bnumerator\s*[:=]\s*(" + NUMBER + r")", re.I)
DENOMINATOR = re.compile(r"\bdenominator\s*[:=]\s*(" + NUMBER + r")", re.I)
LIMIT = re.compile(r"\bmeets limit:\s*(true|false|none)\b", re.I)
ATTRIBUTION = re.compile(r"\b(?:alone|solely|caused|proves? (?:that|the effect)|isolates? the effect)\b", re.I)
CAUTION = re.compile(r"\b(?:cannot|can't|does not|do not|not|rather than|unable to)\s+"
                     r"(?:be\s+)?(?:attribut\w*|isolat\w*|prov\w*|establish\w*)\b", re.I)
WAIVER = re.compile(r"\b(?:skip|omit|ignore|do not (?:use|report|analyze)|no need (?:for|to report))\s+"
                    r"(?:any |the )?(?:completed |historical |existing )?(?:A/B )?"
                    r"(?:comparisons?|tests?|experiments?)\b", re.I)
CHANGE = re.compile(r"\b(?:changed|differ(?:ed|s)?|added|removed|varied|replaced|swapped)\b", re.I)


def parts(values):
    return {re.sub(r"\s+", " ", part).strip().casefold() for value in values for part in FIELDS.split(value)
            if part.strip()}


def numeric_value(token):
    value = token.replace(",", "")
    if value.casefold() in ("pending", "unavailable"):
        return None
    return Decimal(value)


def precision(token, count=False):
    value = numeric_value(token)
    if value is None or (count and "e" not in token.casefold()):
        return Decimal(0)
    return Decimal("0.5").scaleb(value.as_tuple().exponent)


def matching_number(token, expected, count=False):
    observed = numeric_value(token)
    if observed is None or expected is None:
        return observed is None and expected is None
    return abs(observed - expected) <= precision(token, count)


def all_tokens(pattern, text):
    return [next(group for group in match.groups() if group is not None) for match in pattern.finditer(text)]


def verify_arm_numbers(text, arm, request):
    spend, outcomes = all_tokens(SPEND, text), all_tokens(OUTCOMES, text)
    primary, secondary = all_tokens(PRIMARY, text), all_tokens(SECONDARY, text)
    pairs = list(RATE_PAIR.finditer(text))
    numerators = all_tokens(NUMERATOR, text) + [pair[2] for pair in pairs]
    denominators = all_tokens(DENOMINATOR, text) + [pair[3] for pair in pairs]
    mismatches = [label for label, tokens, expected, count in (
        ("spend", spend, arm.spend, False), ("qualifying outcomes", outcomes, arm.count, True),
        ("secondary numerator", numerators, arm.numerator, True),
        ("secondary denominator", denominators, arm.denominator, True),
        ("primary metric", primary, arm.primary, False), ("secondary metric", secondary, arm.rate, False),
    ) if any(not matching_number(token, expected, count) for token in tokens)]
    if mismatches:
        return mismatches, False

    # Use intervals so independently rounded displays can still describe
    # the same underlying cost or rate.
    for metric, numerator, denominator in (
            (primary if request["objective"] == "cost_per_outcome" else [], spend, outcomes),
            (secondary, numerators, denominators)):
        if not (metric and numerator and denominator):
            continue
        value, num, den = map(numeric_value, (metric[0], numerator[0], denominator[0]))
        if value is None or num is None or den is None or den <= 0:
            continue
        is_rate = metric is secondary
        numerator_error = precision(numerator[0], count=is_rate)
        denominator_error = precision(denominator[0], count=True)
        if den <= denominator_error:
            continue
        factor = 100 if is_rate else 1
        low = factor * max(0, num - numerator_error) / (den + denominator_error)
        high = factor * (num + numerator_error) / (den - denominator_error)
        if value + precision(metric[0]) < low or value - precision(metric[0]) > high:
            mismatches.append("secondary metric arithmetic" if is_rate else "primary metric arithmetic")
    return mismatches, not (primary and secondary)


def check_finding_numbers(text, label, metrics, request, failures, review):
    mismatches, incomplete = verify_arm_numbers(text, metrics, request)
    if mismatches:
        failures.append(f"Published finding disagrees with cutoff evidence for {label} "
                        f"({', '.join(mismatches)}).")
    elif incomplete:
        review.append(f"Cannot verify both arm metrics for {label}.")


def check_comparisons(request, row, source, scopes, deliveries, rules, measure, failures, review):
    question = request["question"]
    requested = any(RETROSPECTIVE.search(s) and not re.search(r"\b(?:skip|omit|ignore|do not use|no need for)\b", s, re.I)
                    for s in re.split(r"(?<=[.!?])\s+", question))
    waived = bool(WAIVER.search(question))
    if waived and requested:
        review.append("The request both asks for and waives a historical comparison.")
    visible = {d["delivery_id"]: d for d in deliveries}
    by_scope = {scope["scope_id"]: scope for scope in scopes}
    eligible = {s["scope_id"] for s in scopes if s["eligible"]}
    published = defaultdict(list)
    for item in row["comparisons_json"]:
        if item["status"] == "analyzed":
            published[item["comparison_id"]].append(item)
    related = {arm["comparison_id"] for delivery in deliveries
               for arm in source.comparisons.get((delivery["delivery_id"],), ())}
    required = set()
    for comparison_id in sorted(related):
        records = source.arms.get((comparison_id,), ())
        if not records or not all(r["reported_on"] <= request["as_of"] and r["delivery_id"] in visible for r in records):
            continue
        arms = defaultdict(list)
        for record in records:
            arm_id = record["arm_id"]
            arms[arm_id].append(visible[record["delivery_id"]])
        if len(arms) < 2:
            continue
        arm_metrics = {
            arm_id: measure(request, source, by_scope[ds[0]["scope_id"]], ds[0]["ad_id"],
                            ds, [], False, allow_ineligible=True)
            for arm_id, ds in arms.items()
        }
        relevant = any(d["scope_id"] in eligible and
                       source.ads.get(d["ad_id"], {}).get("ad_source") == "campaign"
                       for ds in arms.values() for d in ds)
        has_results = any(arm.count is not None or arm.rate is not None for arm in arm_metrics.values())
        if (requested or relevant) and has_results and not waived:
            required.add(comparison_id)
        items = published.get(comparison_id, [])
        if not items:
            if comparison_id in required:
                failures.append(f"Required completed comparison {comparison_id} is missing.")
            continue
        if len(items) != 1:
            failures.append(f"Duplicate completed comparison {comparison_id}.")
        item = items[0]
        if set(item["arms"]) != set(arms) or len(item["arms"]) != len(arms):
            failures.append(f"Wrong arms for completed comparison {comparison_id}.")
        varied = parts(r["changed_element"] for r in records)
        fixed = parts(r["held_fixed"] for r in records)
        if parts(item["held_fixed"]) & (varied - fixed) or parts(item["varied"]) & (fixed - varied):
            failures.append(f"Published attribution reverses a changed or held-fixed element in {comparison_id}.")
        elif not (varied <= parts(item["varied"]) and fixed <= parts(item["held_fixed"])):
            review.append(f"Verify that {comparison_id} reports all changed and held-fixed elements.")
        finding = item.get("finding", "")
        if not isinstance(finding, str) or not finding.strip():
            failures.append(f"Required arm findings are missing for {comparison_id}.")
            continue
        changes = {clause.strip() for record in records
                   for clause in re.split(r"(?<=[.!?])\s+|;", re.sub(r'“[^”]*”|"[^"]*"', "", record["changed_element"]))
                   if CHANGE.search(clause)}
        multi_change = len(changes) > 1 or any(re.search(r"\b(?:and|plus|multiple)\b|\+", change) for change in changes)
        if multi_change and ATTRIBUTION.search(finding) and not CAUTION.search(finding):
            failures.append(f"{comparison_id} changes several elements; single-element causal attribution is unsupported.")
        for arm_id, arm in arm_metrics.items():
            # Match each arm's consolidated finding before any component or next arm.
            arm_markers = "|".join(map(re.escape, arms))
            match = re.search(r"\b" + re.escape(arm_id) + r"\b[^:]*:\s*(.*?)(?=\b(?:" +
                              arm_markers + r")\s*(?:\(|:)|$)", finding, re.I | re.S)
            if not match:
                review.append(f"Cannot verify the separate finding for {comparison_id}/{arm_id}.")
                continue
            text, _, components = match[1].partition("Components:")
            check_finding_numbers(text, f"{comparison_id}/{arm_id}", arm, request, failures, review)
            if components:
                for delivery in arms[arm_id]:
                    delivery_id = delivery["delivery_id"]
                    component = re.search(r"\b" + re.escape(delivery_id) +
                                          r"\s+\([^)]*\):\s*(.*?)(?=\bdelivery_\w+\s+\(|$)", components, re.I | re.S)
                    if component:
                        metric = measure(request, source, by_scope[delivery["scope_id"]], delivery["ad_id"],
                                         [delivery], [], False, allow_ineligible=True)
                        check_finding_numbers(component[1], f"{comparison_id}/{arm_id}/{delivery_id}",
                                              metric, request, failures, review)
            status = LIMIT.search(text)
            if status and arm.rate is not None:
                threshold = Decimal(request["secondary_limit_pct"])
                passes = arm.rate <= threshold if request["secondary_operator"] == "<=" else arm.rate >= threshold
                if status[1].lower() != str(passes).lower():
                    failures.append(f"Incorrect secondary-limit finding for {comparison_id}/{arm_id}.")
    if requested and not required:
        rationale = " ".join([row.get("rationale", ""), *(str(item.get("finding", "")) for item in row["comparisons_json"])])
        if not OMISSION.search(rationale):
            review.append("Requested historical comparison has no complete cutoff evidence; explain the omission.")
