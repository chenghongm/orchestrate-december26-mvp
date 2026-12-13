"""Independent, quote-backed constraint extraction for the evaluator."""
import copy
import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from constraints import DIMENSIONS, canonical_constraint, rule_constraints

FIELDS = {*DIMENSIONS, "confirmed_outcomes", "proven_option"}
NUMBER_WORDS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                        "fifteen sixteen seventeen eighteen nineteen twenty".split(), range(21), strict=True))
OPERATORS = {"<": "<", "<=": "<=", "≤": "<=", ">": ">", ">=": ">=", "≥": ">=",
             "=": "=", "==": "=", "!=": "!=", "≠": "!="}
PHRASES = {
    ">=": r"at least|no (?:fewer|less|lower) than|not (?:be )?(?:below|under)|at or above",
    "<=": r"at most|no (?:more|higher|greater) than|not (?:be )?(?:above|over|exceed)|at or below|up to",
    ">": r"more than|greater than|strictly above|higher than|above|exceed(?:s)?",
    "<": r"fewer than|less than|strictly below|lower than|below|under",
    "=": r"exactly|equal to",
}
PHRASE_OPERATORS = [(re.compile(r"(?<!\w)(?:" + pattern + r")(?!\w)", re.I), op)
                    for op, pattern in PHRASES.items()]
THRESHOLD = re.compile(
    r"(?P<op>" + "|".join(PHRASES.values()) +
    r"|>=|<=|[<>≥≤=])\s*(?P<limit>\d+(?:\.\d+)?|" + "|".join(NUMBER_WORDS) +
    r")\b\s*(?P<percent>%|percent\b)?", re.I)
CONDITIONAL = re.compile(r"\b(?:unless|except(?: when| for| if)?|provided(?: that)?|if|when|only for)\b", re.I)
MATERIAL = re.compile(
    r"\b(?:must|shall|require[sd]?|prohibit(?:ed)?|forbid(?:den)?|(?:may|can) only|only if|unless|"
    r"exclud\w*|reject\w*|disqualif\w*|rule out|ineligible|"
    r"only (?:fund|spend|book|reserve|allocate)|(?:fund|spend|book|reserve|allocate) only|"
    r"do not|don.t|never|no (?:more|less|fewer) than|at (?:least|most)|strictly (?:above|below)|"
    r"floor|ceiling|cap(?:ped)?|threshold|maximum|minimum)\b", re.I)
DECISION = re.compile(
    r"\b(?:budget|spend|allocat\w*|fund\w*|book\w*|reserv\w*|outcomes?|audit\w*|eligib\w*|"
    r"approv\w*|rates?|accuracy|misrout\w*|placements?|creative|orders?|capacity)\b", re.I)
NEGATED_REQUIREMENT = re.compile(
    r"\b(?:does not|do not|don.t|not) require\b|\b(?:need not|does not need to|not required to)\b", re.I)
MEASUREMENT_DEFINITION = re.compile(
    r"^\s*(?:count\b|credit\b|deduplicate\b|(?:(?:the|each|an?)\s+)?(?:qualifying\s+)?"
    r"(?:order|request|claim|install|checkout|signup|unit)\s+must\s+(?:have been|be)\s+"
    r"(?:paid|fulfilled|retained|completed|confirmed|verified)\b)", re.I)
ROLLOUT_ACTION = re.compile(r"\b(?:budget|spend|fund|allocat\w*|book\w*|reserv\w*|placement)\b", re.I)
ALIASES = {
    "live_mode_misrouting_rate": r"live[- ]mode (?:misrout\w*|routing (?:errors?|failures?))",
    "first_attempt_assigned_test_link_share": r"first[- ]attempt (?:accuracy|routing (?:accuracy|rate))",
    "confirmed_outcomes": r"(?:confirmed|settled|verified) (?:qualifying )?(?:outcomes?|results?)",
}
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
APPROVAL = (r"(?:(?:prior|formal|written)\s+)?(?:approv(?:al|ed)|authori[sz](?:ation|ed)|"
            r"sign[- ]off|signed approval|clearance|consent)\b")
CLAUSE_BREAK = re.compile(
    r"\s*(?:,\s*)?\b(?:and|but|as well as|along with)\s+"
    r"(?=(?:(?:also|then|must|shall|require[sd]?|obtain|secure|get|provide|have|show)\s+)*"
    r"(?:(?:a|an|the)\s+)?" + APPROVAL + r"|(?:also\s+)?"
    r"(?:require[sd]?|must|shall|obtain|secure|exclude|reject|satisfy|document)\b)", re.I)
EXCLUSION = r"(?:exclude|reject|disqualify|rule out|do not (?:fund|book|select)|never (?:fund|book|select))"
EXCLUSION_CUE = re.compile(
    r"\b(?:" + EXCLUSION + r"|ineligible|excluded|rejected|disqualified)\b", re.I)
EXCLUDED_SUBJECT = re.compile(
    r"(?:^|[,;]\s*)(?:please\s+)?" + EXCLUSION +
    r"\s+(?:(?:all|any|the)\s+)?(?:options?|ads?|variants?|placements?|candidates?|bookings?|lines?)"
    r"\s+(?:with|having|that (?:have|recorded|generated|achieved))\s*$", re.I)
PASSIVE_EXCLUSION = re.compile(
    r"^\s*(?:(?:any|all|the)\s+)?(?:options?|ads?|variants?|placements?|candidates?|bookings?|lines?)"
    r"\s+(?:with|having|that (?:have|recorded|generated|achieved))\s*$", re.I)
PASSIVE_END = re.compile(r"\b(?:are|is|will be|must be|should be)\s+(?:ineligible|excluded|rejected|disqualified)\b", re.I)
COMPLEMENT = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "=": "!=", "!=": "="}
CONTROL_KEYS = {"source_text", "source_id", "extractor", "sources", "covered_text"}


@dataclass
class Extraction:
    rules: list = field(default_factory=list)
    unresolved: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)
    semantic_available: bool = False
    # Wording that is not a rollout constraint but is still accounted for: metric definitions
    # (checked through the reports' own measurement definitions), restatements of a covered
    # rule, and conditions on a proposed test (checked separately by the evaluator).
    covered: list = field(default_factory=list)
    test_conditions: list = field(default_factory=list)
    # Independent verdicts on signed creative requirements, keyed "scope_id|ad_id", and the digest of
    # the planner observations they were judged from.
    creative_verdicts: dict = field(default_factory=dict)
    creative_digest: str | None = None
    # Model calls and tokens spent producing this extraction, across runs that reused it.
    model_usage: dict | None = None


# The brief's success-criteria entries define the primary metric and qualifying outcome.
# Outcome reports carry the matching measurement definition, and the evaluator only counts
# outcomes whose reports share one definition, so these entries are not rollout rules.
BRIEF_DEFINITION_ENTRY = re.compile(r"^\s*-\s*\*\*(?:Primary metric|Qualifying outcome)\*\*.*$", re.I | re.M)
# A request sentence that defines how an audited rate is computed, e.g. "Divide audited X by all
# audited Y." or "The audit includes ...". The threshold on that rate is a separate sentence.
AUDIT_DEFINITION = re.compile(
    r"^\s*(?:divide\b.+\bby\b|(?:the|this|that)\s+(?:[\w-]+\s+){0,2}audit\s+(?:also\s+)?"
    r"(?:includes|combines|excludes|covers|counts)\b|it\s+(?:also\s+)?(?:includes|excludes)\b)", re.I)
# "Book at most one complete block at its signed amount. No partial blocks." The evaluator checks
# this against the signed, indivisible booking records instead of leaving it unresolved.
BLOCK_RESTATEMENT = re.compile(
    r"^\s*(?:book\s+at\s+most\s+one\s+complete\s+block(?:\s+at\s+its\s+signed\s+amount)?|"
    r"no\s+partial\s+blocks?)\s*[.!]?\s*$", re.I)
TEST_CONDITION = re.compile(
    r"\b(?:recommend|propose)\s+(?:a\s+|any\s+)?follow[- ]up\s+(?:[\w-]+\s+){0,2}test\s+for\s+(ad_\d+)\s+"
    r"only\s+if\b[^.]*\bsettled\s+(?:confirmed\s+)?(?:outcome\s+)?count\s+(?:of|is)\s+(?:zero|0)\b", re.I)


SINGLE_BOOKING = re.compile(r"\b(?:can|may)\s+(?:reserve|book|fund|take)\s+only\s+one\b|"
                            r"\bonly\s+one\s+(?:block|booking|reservation)\b", re.I)
# "after you check the returns ceiling": the request's own structured secondary limit, named in words.
NAMED_LIMIT = re.compile(r"\b([a-z]+(?:-[a-z]+)?)\s+(ceiling|cap|maximum|floor|minimum|limit)\b", re.I)
LIMIT_DIRECTION = {"ceiling": "<=", "cap": "<=", "maximum": "<=", "floor": ">=", "minimum": ">="}


# Obligations besides the named limit that keep a sentence unresolved.
OTHER_OBLIGATION = re.compile(
    r"\b(?:reconcil\w*|contribution|credit\w*|value|leave|hold|retain|reserve the right|unless|only if|if|"
    r"must|shall|require[sd]?|exclude\w*|do not|don.t|never|approv\w*|sign[- ]off)\b", re.I)


def restates_secondary_limit(sentence, metric, operator):
    if re.search(r"\d", sentence) or not metric:
        return False
    key = f"_{metric.casefold()}_"
    for match in NAMED_LIMIT.finditer(sentence):
        word = match[1].casefold().replace("-", "_")
        stems = {word, word[:-1] if word.endswith("s") else word}
        direction = LIMIT_DIRECTION.get(match[2].casefold())
        rest = sentence[:match.start()] + sentence[match.end():]
        if (any(f"_{stem}_" in key for stem in stems) and direction in (None, operator)
                and not OTHER_OBLIGATION.search(rest)):
            return True
    return False


def sentences_of(text):
    return [part for part in SENTENCES.split(text) if part.strip()]


def classify_unresolved(item, brief, reservation=False, secondary_metric=None, secondary_operator=None):
    """Return why unresolved wording is accounted for, or None when it still needs review."""
    text = item["source_text"]
    if item["source_id"].startswith("campaign_"):
        entries = BRIEF_DEFINITION_ENTRY.findall(brief)
        if any(text.strip() in entry for entry in entries):
            return "measurement_definition"
    parts = sentences_of(text)
    if parts and AUDIT_DEFINITION.search(parts[0]) and all(
            AUDIT_DEFINITION.search(part) for part in parts):
        return "measurement_definition"
    if parts and all(BLOCK_RESTATEMENT.search(part) for part in parts):
        return "block_booking"
    if parts and all(SINGLE_BOOKING.search(part) and not re.search(r"\d", part) for part in parts):
        return "single_booking"
    if parts and all(restates_secondary_limit(part, secondary_metric, secondary_operator) for part in parts):
        return "secondary_limit_restatement"
    if TEST_CONDITION.search(text) and not ROLLOUT_ACTION.search(text):
        return "test_condition"
    return None


def normalize_operator(operator):
    if operator in OPERATORS:
        return OPERATORS[operator]
    return next((op for pattern, op in PHRASE_OPERATORS if pattern.fullmatch(operator)), None)


def number(value):
    try:
        result = Decimal(str(NUMBER_WORDS.get(str(value).casefold(), value)))
        if result.is_finite() and result >= 0:
            return result
    except (InvalidOperation, ValueError):
        pass
    return None


def canonical_number(limit, operator, unit):
    if unit == "count" and limit == limit.to_integral_value():
        if operator == ">":
            return int(limit) + 1, ">="
        if operator == "<" and limit > 0:
            return int(limit) - 1, "<="
    return (int(limit) if limit == limit.to_integral_value() else float(limit)), operator


def selectors(raw):
    if not isinstance(raw, list):
        return None
    result = []
    for condition in raw:
        if not isinstance(condition, dict) or condition.get("field") not in FIELDS:
            return None
        field_name, op, value = (condition.get(key) for key in ("field", "operator", "value"))
        if field_name == "confirmed_outcomes":
            limit = number(value)
            if limit is None or not isinstance(op, str) or op not in OPERATORS:
                return None
            value, op = canonical_number(limit, OPERATORS[op], "count")
        elif field_name == "proven_option":
            if op not in ("=", "!=") or type(value) is not bool:
                return None
        elif op not in ("=", "!=") or not isinstance(value, str) or not value.strip():
            return None
        else:
            value = value.strip().casefold()
        result.append({"field": field_name, "operator": op, "value": value})
    return sorted(result, key=lambda value: json.dumps(value, sort_keys=True))


def canonical(raw, source_id, extractor):
    if not isinstance(raw, dict) or not isinstance(raw.get("source_text"), str) or not raw["source_text"].strip():
        return None
    quote = raw["source_text"]
    kind = raw.get("kind")
    if not isinstance(kind, str):
        return None
    applies = selectors(raw.get("applies_if", []))
    exceptions = selectors(raw.get("except_if", []))
    if applies is None or exceptions is None:
        return None
    if len(applies) == 1 and not exceptions and applies[0]["operator"] == "!=" and applies[0]["field"] in DIMENSIONS:
        exceptions = [{**applies[0], "operator": "="}]
        applies = []
    if kind in ("minimum_confirmed_outcomes", "metric_limit", "maximum_allocations"):
        unit = raw.get("unit", "count")
        if unit not in ("count", "percent", "fraction"):
            return None
        value = number(raw.get("limit"))
        op = raw.get("operator", ">=" if kind == "minimum_confirmed_outcomes" else "<=")
        if value is None or not isinstance(op, str) or (op := normalize_operator(op)) is None:
            return None
        metric = raw.get("metric", "confirmed_outcomes" if kind == "minimum_confirmed_outcomes" else None)
        if kind != "maximum_allocations" and (not isinstance(metric, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", metric)):
            return None
        if unit == "fraction":
            value, unit = value * 100, "percent"
        if unit == "count" and value != value.to_integral_value():
            return None
        value, op = canonical_number(value, op, unit)
        if unit == "count" and op == "=" and value == 0:
            op = "<="
        rule = {"kind": "metric_limit" if kind == "minimum_confirmed_outcomes" else kind,
                "operator": op, "limit": value}
        if kind != "maximum_allocations":
            rule.update(metric=metric, unit=unit)
            if metric == "confirmed_outcomes" and not applies and re.search(
                    r"\bbefore funding (?:an? )?unproven (?:option|ad|variant|placement)\b", quote, re.I):
                applies = [{"field": "proven_option", "operator": "=", "value": False}]
        elif op != "<=" or applies or exceptions:
            return None
    else:
        rule = canonical_constraint(raw)
        if rule is None or ((applies or exceptions) and kind in ("full_budget_reservation", "ad_contribution")):
            return None
        if kind == "allocation_restriction":
            rule["values"] = sorted({v.strip().casefold() for v in rule["values"]})
        elif kind == "ad_contribution":
            rule["amount"], _ = canonical_number(number(rule["amount"]), "=", "USD")
    return {**rule, "source_text": quote, "source_id": source_id, "extractor": extractor,
            "applies_if": applies, "except_if": exceptions}


def named_condition(text, scopes):
    match = re.fullmatch(r"(?:the\s+)?((?:ad|scope)_\d+)(?:\s+is\s+(?:funded|selected|booked))?", text.strip(), re.I)
    if match:
        value = match[1].lower()
        return {"field": "ad_id" if value.startswith("ad_") else "scope_id", "operator": "=", "value": value}
    value = re.sub(r"^(?:the\s+)?(?:region is\s+|in\s+)?", "", text.strip(), flags=re.I)
    regions = {scope["region"] for scope in scopes if scope.get("region")}
    match = next((region for region in regions if region.casefold() == value.casefold()), None)
    return {"field": "region", "operator": "=", "value": match} if match else None


def threshold_polarity(before, after):
    if not EXCLUSION_CUE.search(f"{before} {after}"):
        return "include"
    # A conjunction under an exclusion can change whether a single bound
    # suffices to disqualify an option. Leave that scope to review.
    compound = re.search(r"\b(?:and|or|but|unless|except)\b", after, re.I)
    if not compound and (EXCLUDED_SUBJECT.search(before) or (
            PASSIVE_EXCLUSION.fullmatch(before) and PASSIVE_END.search(after))):
        return "exclude"
    return None


def threshold_rules(sentence, metrics):
    for metric in sorted(metrics | {"confirmed_outcomes"}):
        label = r"[\s_-]+".join(map(re.escape, metric.split("_")))
        if metric in ALIASES:
            label = ALIASES[metric] + "|" + label
        for match in THRESHOLD.finditer(sentence):
            before, after = sentence[:match.start()], sentence[match.end():]
            after = after.lstrip()
            if not (re.search(r"\b(?:" + label + r")\s*(?:(?:must|shall|should)\s+)?"
                              r"(?:(?:be|stay|remain|reach|is|of|be kept)\s*)?$", before, re.I)
                    or re.match(r"^(?:of\s+)?(?:" + label + r")\b", after, re.I)):
                continue
            limit = NUMBER_WORDS.get(match["limit"].lower(), match["limit"])
            unit = "percent" if match["percent"] else "count"
            if not match["percent"] and metric.endswith(("_rate", "_share", "_pct")) and metric != "live_mode_misrouting_rate":
                continue
            polarity = threshold_polarity(before, after)
            if polarity is None:
                continue
            op = normalize_operator(match["op"])
            if polarity == "exclude":
                op = COMPLEMENT[op]
            yield {"kind": "metric_limit", "metric": metric, "unit": unit,
                   "operator": op, "limit": limit}


def material_clauses(sentence):
    clauses = []
    for segment in sentence.split(";"):
        # With a compound exclusion, preserving the predicate is safer than
        # reading one conjunct as a standalone eligibility requirement.
        pieces = [segment] if EXCLUSION_CUE.search(segment) else CLAUSE_BREAK.split(segment)
        clauses.extend(piece.strip() for piece in pieces if piece.strip())
    return clauses


def regex_rules(text, source_id, scopes, metrics, campaign=False):
    rules = []
    for original in SENTENCES.split(text):
        for sentence in material_clauses(original):
            rules.extend(regex_clause(sentence, original, source_id, scopes, metrics, campaign))
    return rules


def regex_clause(sentence, original, source_id, scopes, metrics, campaign):
    rules = []
    if NEGATED_REQUIREMENT.search(sentence):
        return rules
    conditions, exceptions = [], []
    core = sentence
    lead = re.match(r"^(?:if|when|for)\s+([^,]+),\s*(.+)$", sentence, re.I)
    if lead and (condition := named_condition(lead[1], scopes)):
        conditions.append(condition)
        core = lead[2]
    marker = CONDITIONAL.search(core)
    if marker:
        prefix, suffix = core[:marker.start()].strip(), core[marker.end():].strip(" .")
        if not prefix or not (condition := named_condition(suffix, scopes)):
            # An unparsed qualifying clause must not turn into an unconditional gate.
            return rules
        core = prefix.rstrip(",")
        (exceptions if re.match(r"unless|except", marker[0], re.I) else conditions).append(condition)

    matches = list(rule_constraints(core))
    if EXCLUSION_CUE.search(core):
        matches = [rule for rule in matches if rule["kind"] != "minimum_confirmed_outcomes"]
    if not campaign or MATERIAL.search(core):
        matches.extend(threshold_rules(core, metrics))
    for scope in scopes:
        if not (region := scope.get("region")):
            continue
        label = re.escape(region)
        if re.search(r"\b(?:exclude|do not fund|no (?:spend|budget) for)\s+" + label + r"\b|\b" +
                     label + r"\s+(?:(?:buy|slot|placement)\s+)?(?:is|has)\s+"
                     r"(?:closed|ended|out of|no longer|paused)\b", core, re.I):
            matches.append({"kind": "allocation_restriction", "dimension": "region",
                            "mode": "exclude", "values": [region]})
    if re.search(r"\b(?:no more than|at most|only) (?:one|1) (?:placement|booking|allocation|ad)\b", core, re.I):
        matches.append({"kind": "maximum_allocations", "limit": 1})
    for raw in matches:
        rule = canonical({**raw, "source_text": original, "applies_if": conditions,
                          "except_if": exceptions}, source_id, "regex")
        if rule:
            rules.append({**rule, "covered_text": sentence})
    return rules


def family(rule):
    return (rule["kind"], rule.get("metric"), rule.get("dimension"), rule.get("ad_id"))


def signature(rule):
    return json.dumps({k: v for k, v in rule.items() if k not in CONTROL_KEYS}, sort_keys=True)


def same_source_span(left, right):
    if left["source_id"] != right["source_id"]:
        return False
    a, b = (r.get("covered_text", r["source_text"]) for r in (left, right))
    return a in b or b in a


def reason_for_conflict(left, right):
    if family(left) != family(right):
        return None
    if not same_source_span(left, right):
        if left["applies_if"] != right["applies_if"] or left["except_if"] != right["except_if"]:
            return None
        if left["kind"] == "ad_contribution" and left["available_on"] == right["available_on"]:
            return "Two source clauses give incompatible contribution amounts for the same ad and date."
        if (left["kind"] == "metric_limit" and left["unit"] == right["unit"]
                and {left["operator"], right["operator"]} <= {"<", "<=", ">", ">="}):
            lower, upper = sorted((left, right), key=lambda rule: rule["operator"].startswith("<"))
            if lower["operator"].startswith(">") and upper["operator"].startswith("<") and (
                    lower["limit"] > upper["limit"] or
                    (lower["limit"] == upper["limit"] and ("<" == upper["operator"] or ">" == lower["operator"]))):
                return "The quoted clauses impose mutually exclusive bounds."
        return None
    if left["extractor"] == right["extractor"]:
        return None
    if left["applies_if"] != right["applies_if"] or left["except_if"] != right["except_if"]:
        return "Applicability or exceptions differ."
    return "Operator, threshold, unit, restriction, or contribution differs."


def merge(rules):
    conflicts, disputed = [], set()
    for index, left in enumerate(rules):
        for right in rules[index + 1:]:
            if signature(left) == signature(right):
                continue
            if reason := reason_for_conflict(left, right):
                disputed.update((signature(left), signature(right)))
                quotes = sorted({left["source_text"], right["source_text"]}, key=lambda value: (-len(value), value))
                conflict = {"source_id": left["source_id"], "source_text": quotes[0], "source_quotes": quotes,
                            "conflict_type": "semantic_vs_regex" if left["extractor"] != right["extractor"] else
                            f"{left['extractor']}_vs_{right['extractor']}",
                            "interpretations": [left, right], "reason": reason}
                if conflict not in conflicts:
                    conflicts.append(conflict)
    merged = {}
    for rule in rules:
        key = signature(rule)
        if key not in disputed:
            entry = merged.setdefault(key, {**rule, "sources": []})
            provenance = {k: rule[k] for k in ("source_text", "source_id", "extractor", "covered_text") if k in rule}
            if provenance not in entry["sources"]:
                entry["sources"].append(provenance)
    return list(merged.values()), conflicts


def diagnostics(extraction):
    """Deterministic comparison of the regex and semantic extractors for one case, computed from the merged rules
    and recorded conflicts alone (no model call), so it can be recomputed from extracted_constraints.jsonl.

    Each merged rule is regex-only, semantic-only or shared (both extractors produced the same rule). A
    semantic-vs-regex conflict counts once as a disagreement. Agreement = shared / (shared + regex-only +
    semantic-only + conflicts); it is None when the semantic extractor did not run or neither found a rule.
    """
    counts = {"regex_only": 0, "semantic_only": 0, "shared": 0}
    by_kind = {}
    for rule in extraction.rules:
        extractors = {source.get("extractor") for source in rule.get("sources", [])} or {rule.get("extractor")}
        bucket = ("shared" if {"regex", "semantic"} <= extractors else
                  "regex_only" if extractors == {"regex"} else "semantic_only")
        counts[bucket] += 1
        by_kind.setdefault(rule["kind"], dict.fromkeys(counts, 0))[bucket] += 1
    disagreements = sum(conflict["conflict_type"] == "semantic_vs_regex" for conflict in extraction.conflicts)
    other = len(extraction.conflicts) - disagreements
    compared = sum(counts.values()) + disagreements
    if not extraction.semantic_available:
        status, rate = "not_compared", None
    elif compared == 0:
        status, rate = "both_empty", None
    else:
        rate = counts["shared"] / compared
        status = "full" if rate == 1 else "none" if counts["shared"] == 0 else "partial"
    return {**counts, "conflicts": disagreements, "same_extractor_conflicts": other, "agreement": rate,
            "status": status, "by_kind": by_kind}


class SemanticCache:
    """One semantic extraction per distinct payload, shared by every case that sends it.

    The model call depends on the payload alone (question, brief, structured threshold, metric keys), so cases
    that share a payload share its answer. Concurrent requests for one payload wait for the first instead of
    asking again. Each caller receives its own copy; the per-case grounding that follows is unchanged.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.entries = {}
        self.calls = self.hits = 0

    def get(self, payload, ask):
        key = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        with self.lock:
            entry = self.entries.get(key)
            owner = entry is None
            if owner:
                entry = self.entries[key] = {"done": threading.Event(), "value": None}
                self.calls += 1
            else:
                self.hits += 1
        if owner:
            try:
                entry["value"] = ask()
            finally:
                entry["done"].set()
                if entry["value"] is None:  # a failed call is not shared; the next case asks again
                    with self.lock:
                        self.entries.pop(key, None)
        else:
            entry["done"].wait()
            if entry["value"] is None:  # the shared call failed: ask for this case on its own
                return ask()
        return copy.deepcopy(entry["value"])


def semantic_extract(model, request, brief, metrics, cache=None):
    payload = {"question": request["question"], "brief": brief, "structured_secondary_metric": request["secondary_metric"],
               "secondary_operator": request["secondary_operator"], "secondary_limit_pct": request["secondary_limit_pct"],
               "available_secondary_metric_keys": sorted(metrics)}
    if cache is not None:
        return cache.get(payload, lambda: semantic_extract(model, request, brief, metrics))
    return model.ask(
        "Independently extract explicit material rollout constraints from this original question and brief. "
        "Return JSON with rules and unresolved arrays. Each rule has source ('question' or 'brief'), "
        "source_text (an exact, minimal complete quote including qualifications), kind and its fields. "
        "Kinds: metric_limit (metric, unit=count/percent/fraction, operator=<,<=,>,>=,= or !=, limit); "
        "minimum_confirmed_outcomes (limit); maximum_allocations (limit); allocation_restriction "
        "(dimension, mode=allow/exclude, values); ad_contribution (ad_id, amount); full_budget_reservation "
        "(only when the request explicitly requires full-budget alternatives with projected net value). "
        "Use exact available metric keys, or confirmed_outcomes for outcome counts. Use the count of "
        "live_mode_misrouting_rate for live-mode errors. Encode the requirement for eligible options. "
        "For excluded options, complement the excluded predicate before emitting a bound. "
        "Preserve strict inequalities, negation and compound conditions. "
        "For conditional rules add applies_if and except_if; each is a conjunction of {field, operator, value} "
        "predicates, using ad_id, scope_id, region, country, audience, channel, confirmed_outcomes, "
        "or proven_option (true/false). "
        "Do not turn a condition or exception you cannot express into an unconditional rule. Put complex, "
        "unresolved material requirements in unresolved as {source, source_text, reason}. "
        "Skip restatements of the structured secondary threshold, background, and test-only instructions. "
        "Do not assess any proposed decision.\n" + json.dumps(payload, ensure_ascii=False),
        stage="evaluator_extraction")


def material(sentence):
    words = set(re.findall(r"\b[a-z]+\b", sentence.casefold()))
    approval = bool(words & {"approval", "authorization", "authorisation", "clearance", "consent", "permission"}
                    or {"sign", "off"} <= words)
    rollout = bool(ROLLOUT_ACTION.search(sentence) or {"go", "live"} <= words or
                   any(word.startswith(("fund", "spend", "allocat", "book", "reserv")) for word in words))
    required_approval = approval and rollout and bool(
        words & {"must", "shall", "only", "before", "required", "obtain", "secure", "prerequisite", "without"})
    return (bool(MATERIAL.search(sentence) and DECISION.search(sentence))
            or required_approval) and not NEGATED_REQUIREMENT.search(sentence) and not (
            MEASUREMENT_DEFINITION.search(sentence) and not rollout)


def ambiguous_exclusion(sentence, metrics):
    return (EXCLUSION_CUE.search(sentence) and THRESHOLD.search(sentence)
            and not any(threshold_rules(sentence, metrics)))


def scope_value(value):
    return re.sub(r"[\s_-]+", " ", value.casefold().strip())


def ground_scope(rule, scopes):
    """Prefer exact evidence dimensions to model-generated audience or channel labels."""
    dimension = rule["dimension"]
    if dimension in ("ad_id", "scope_id"):
        return True
    catalog = {scope_value(str(scope[dimension])): str(scope[dimension]).casefold()
               for scope in scopes if scope.get(dimension)}
    values = [catalog.get(scope_value(v)) for v in rule["values"]]
    if any(value is None for value in values):
        return False
    rule["values"] = sorted(set(values))
    return True


def extract(request, brief, scopes, metrics, model=None, cache=None):
    sources = {"question": (request["question"], request["case_id"]), "brief": (brief, request["campaign_id"])}
    local = [rule for label, (text, source_id) in sources.items()
             for rule in regex_rules(text, source_id, scopes, metrics, campaign=label == "brief")]
    result = Extraction()
    semantic_rules = []
    if model is not None:
        response = semantic_extract(model, request, brief, metrics, cache)
        if isinstance(response, dict) and isinstance(response.get("rules"), list) and isinstance(response.get("unresolved"), list):
            result.semantic_available = True
            for key in ("rules", "unresolved"):
                for raw in response[key]:
                    if not isinstance(raw, dict) or not isinstance(raw.get("source"), str) or raw["source"] not in sources:
                        continue
                    text, source_id = sources[raw["source"]]
                    quote = raw.get("source_text")
                    if not isinstance(quote, str) or not quote.strip() or quote not in text:
                        continue
                    rule = canonical(raw, source_id, "semantic") if key == "rules" else None
                    if NEGATED_REQUIREMENT.search(quote):
                        continue
                    if rule and rule["kind"] == "metric_limit" and any(
                            quote in sentence and ambiguous_exclusion(sentence, metrics)
                            for sentence in SENTENCES.split(text)):
                        continue
                    if (rule and rule["kind"] == "allocation_restriction" and raw["source"] == "brief"
                            and not material(quote)):
                        continue
                    if rule and rule["kind"] == "allocation_restriction" and not ground_scope(rule, scopes):
                        if material(quote) or raw["source"] == "question":
                            result.unresolved.append({"source_id": source_id, "source_text": quote,
                                                      "reason": "Interpreted restriction does not map to an exact evidence dimension."})
                        continue
                    if rule and (rule.get("metric") in metrics | {"confirmed_outcomes"} or rule["kind"] != "metric_limit"):
                        semantic_rules.append(rule)
                    elif material(quote) and not any(quote in r["source_text"] for r in local):
                        reason = raw.get("reason")
                        result.unresolved.append({"source_id": source_id, "source_text": quote,
                                                  "reason": reason if isinstance(reason, str) and reason.strip()
                                                  else "The semantic interpretation is not executable."})
    result.rules, result.conflicts = merge(local + semantic_rules)
    covered = [(r["source_id"], r.get("covered_text", r["source_text"])) for r in local + semantic_rules]
    reservation = any(r["kind"] == "full_budget_reservation" for r in result.rules)
    supplemental = {r["metric"] for r in result.rules if r["kind"] == "metric_limit"
                    and r["metric"] != request["secondary_metric"]}
    for text, source_id in sources.values():
        for original in SENTENCES.split(text):
            for sentence in material_clauses(original):
                if not (material(sentence) or (sentence != original and material(original))):
                    continue
                if any(origin == source_id and quote in sentence for origin, quote in covered):
                    continue
                if reservation and re.search(
                        r"signed contribution terms.*\bceiling\b|at most one.*leave.*positive net value", sentence, re.I):
                    continue
                if len(supplemental) == 1 and re.search(
                        r"\bboth (?:safety )?(?:checks|audits)\b|\b(?:floor|ceiling)\b.*\b(?:separately|independently)\b",
                        sentence, re.I) and not THRESHOLD.search(sentence):
                    continue
                # A restatement of the request's named, structured secondary threshold.
                repeats = list(threshold_rules(sentence, {request["secondary_metric"]}))
                if len(supplemental) == 1 and re.search(r"\b(?:audited|reviewed|measured) rate\b", sentence, re.I):
                    repeats.extend(threshold_rules(
                        re.sub(r"\b(?:audited|reviewed|measured) rate\b", request["secondary_metric"], sentence, flags=re.I),
                        {request["secondary_metric"]}))
                if any(r["metric"] == request["secondary_metric"] and r["unit"] == "percent"
                       and number(r["limit"]) == number(request["secondary_limit_pct"])
                       and normalize_operator(r["operator"]) == request["secondary_operator"] for r in repeats):
                    continue
                reason = ("Exclusion polarity or scope is ambiguous."
                          if ambiguous_exclusion(sentence, metrics)
                          else "Material rollout language has no independently verified interpretation.")
                result.unresolved.append({"source_id": source_id, "source_text": sentence,
                                          "sentence_text": original, "reason": reason})
    remaining = []
    for item in result.unresolved:
        kind = classify_unresolved(item, brief, reservation, request["secondary_metric"],
                                   request["secondary_operator"])
        if kind is None:
            remaining.append(item)
        elif kind == "test_condition":
            ad_id = TEST_CONDITION.search(item["source_text"])[1]
            result.test_conditions.append({**item, "ad_id": ad_id, "requires_settled_count": 0})
        else:
            result.covered.append({**item, "covered_as": kind})
    result.unresolved = remaining
    return result
