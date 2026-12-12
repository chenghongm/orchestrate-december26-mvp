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
NUMBER = r"(?:unavailable|pending|[-+]?\d+(?:[.,]\d+)?)"
PRIMARY = re.compile(r"\bprimary\s+(" + NUMBER + r")\b", re.I)
SECONDARY = re.compile(r"\bsecondary\s+(" + NUMBER + r")%?", re.I)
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


def check_number(pattern, text, expected):
    match = pattern.search(text)
    if not match:
        return None
    value = match[1].replace(",", "")
    if value.casefold() in ("pending", "unavailable"):
        return expected is None
    if expected is None:
        return False
    # The plan renders rounded values. Derive tolerance from the published precision.
    places = len(value.partition(".")[2])
    return abs(Decimal(value) - expected) <= Decimal("0.5").scaleb(-places)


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
                              arm_markers + r")\s*(?:\(|:)|\bComponents:|$)", finding, re.I | re.S)
            if not match:
                review.append(f"Cannot verify the separate finding for {comparison_id}/{arm_id}.")
                continue
            text = match[1]
            checks = [check_number(PRIMARY, text, arm.primary), check_number(SECONDARY, text, arm.rate)]
            if False in checks:
                failures.append(f"Published finding disagrees with cutoff evidence for {comparison_id}/{arm_id}.")
            elif None in checks:
                review.append(f"Cannot verify both arm metrics for {comparison_id}/{arm_id}.")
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
