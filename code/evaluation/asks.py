"""Check that each specific ask in a request is answered by the specific output it calls for.

An ask is matched to the field that answers it, and the answer is checked against the ask and the records:
a test "on the rollout-ready creative" must test a funded ad, "a single creative edit" must vary one element,
"a test slot in Northeast" must use a Northeast scope, a brief for "a new still-image ad" must be a still-image
brief, a named reference extract must be cited and judged as a benchmark, and a peer idea must quote the peer's
own record. A missing answer goes to REVIEW; an answer that contradicts the ask or the records fails.
"""
import re

from evaluation.creative_check import current_limits

TEST_ASK = re.compile(r"\b(?:propose|design|recommend|plan|suggest|give)\s+(?:an?\s+|the\s+|one\s+|any\s+)?"
                      r"(?:(?:controlled|follow.up|new|next|single|clean|useful|text-only|audience-message|"
                      r"creative|A/B)\s+)*(?:test|comparison)\b|\bhow would you test\b|\bA/B design\b|"
                      r"\bassess a separate test slot\b|\bgive a clean comparison\b", re.I)
# "give a clean comparison if needed": needed when a completed comparison changed more than one element (its
# published design differences are checked against the records by check_comparisons).
IF_NEEDED = re.compile(r"\b(?:test|comparison) if needed\b", re.I)
ROLLOUT_READY = re.compile(r"\btest on the rollout-ready creative\b|\btest for the eligible edit\b", re.I)
SINGLE_CHANGE = re.compile(r"\bsingle (?:creative )?(?:edit|change|proposed change)\b|\bcontrolled next test\b|"
                           r"\bclean (?:next edit|audience-message test)\b", re.I)
KEEP_FIXED = re.compile(r"\bkeep the (?:currently approved|current|approved) (.+?) fixed\b", re.I)
TEST_SLOT = re.compile(r"\b[Tt]est slot in ((?:the )?[A-Z][\w.'-]*(?: [A-Z][\w.'-]*)*)")
TEXT_ONLY = re.compile(r"\btext-only (?:A/B )?test\b", re.I)
NAMED_CHANGE = re.compile(r"\b(?:a test|a comparison) that (?:tests whether )?(.+?)(?:[.?!]|$)", re.I)
VISUAL = re.compile(r"\b(?:image|photo|visual|video|scene|background|crop|colou?r|render|frame|shot|cut)\b", re.I)
TEXTUAL = re.compile(r"\b(?:text|copy|wording|headline|caption|line|prompt|CTA|message|title|label)\b", re.I)
DECLINE_UNFUNDED = re.compile(r"\bno placement can be funded\b|\bnothing (?:can be |is )?funded\b|"
                              r"\bno rollout-ready creative\b", re.I)

CREDIT_ASK = re.compile(r"\b(?:deck|team|report|agency|dashboard|client)\s+credits?\s+(?:one|a single|the)\s+"
                        r"(?:new\s+)?(?:creative|caption|opening|edit|version|ad)\b|\bcan we credit\b", re.I)
CREDIT_UNVERIFIED = re.compile(r"\b(?:unverified|unsupported|not (?:supported|established|verified|isolated)|"
                               r"cannot|no completed)\b", re.I)

BRIEF_ASK = re.compile(r"\b(?:a|one) (?:creative )?brief for\b|\b(?:write|draft|give|need)s? (?:a |the )?creative "
                       r"brief\b|\bif design creates a new\b", re.I)
STAY_ASK = re.compile(r"\bsay what should stay\b|\bwhat (?:must|should) (?:stay|be kept)\b", re.I)
BRIEF_FIELDS = ("format", "headline", "copy")

REFERENCE_EXTRACT = re.compile(r"\buse (delivery_\d+) as the reference extract\b", re.I)
BENCHMARK_ASK = re.compile(r"\b(?:usable benchmark|set an engagement target|benchmark)\b", re.I)
BRAND_BENCHMARK = re.compile(r"\bcan we use (.+?) to set an engagement target\b", re.I)
PEER_IDEA = re.compile(r"\bsuggest one idea from the peer creative\b|\bwhich detail is worth borrowing\b", re.I)
QUOTED = re.compile(r"[“\"]([^”\"]{3,})[”\"]")


def verdict_on(delivery_id, rationale):
    match = re.search(re.escape(delivery_id) + r" is (compatible|unsuitable) as a performance benchmark", rationale)
    return match and match[1]


def plain(text):
    return re.sub(r"\s+", " ", str(text or "")).strip().casefold()


def words(text):
    stop = {"the", "a", "an", "and", "or", "of", "to", "for", "that", "makes", "make", "gives", "give", "more",
            "less", "earlier", "later", "whether", "buyers", "people", "offer", "clearer", "easier", "is", "it"}
    return {w for w in re.findall(r"[a-z]+", plain(text)) if len(w) > 2 and w not in stop}


def check_test_asks(request, row, source, region_matches, has_condition, failures, review):
    question = request["question"]
    if not TEST_ASK.search(question):
        return
    comparisons = [c for c in row["comparisons_json"] if isinstance(c, dict)]
    proposed = [c for c in comparisons if c.get("status") == "proposed"]
    funded = {a.get("ad_variant_id") for a in row["allocations_json"] if isinstance(a, dict)}
    if not proposed and IF_NEEDED.search(question) and not any(
            len(c.get("design_differences") or []) > 1 for c in comparisons if c.get("status") == "analyzed"):
        return
    if not proposed:
        declined = [c for c in comparisons if c.get("status") == "not_proposed"
                    and isinstance(c.get("reason"), str) and c["reason"].strip()]
        explained = any(c.get("condition") for c in declined) or (
            not funded and any(DECLINE_UNFUNDED.search(c["reason"]) for c in declined))
        if declined and not explained:
            review.append("The requested test is declined for a reason that neither a request condition nor an "
                          "unfunded plan explains.")
        elif not declined and not has_condition:
            review.append("The request asks for a follow-up test, but none is proposed or declined with a reason.")
        return
    for test in proposed:
        base = test.get("base_ad_variant_id")
        varied = [v for v in test.get("varied") or [] if isinstance(v, str) and v.strip()]
        described = " ".join([*varied, *(a for a in test.get("arms") or [] if isinstance(a, str))])
        scope = source.scope_by_id.get((test.get("scope") or {}).get("scope_id"))
        if ROLLOUT_READY.search(question) and funded and base not in funded:
            failures.append(f"The request asks for a test on the rollout-ready creative, but the proposed test uses "
                            f"{base}, which receives no rollout spend ({', '.join(sorted(map(str, funded)))} do).")
        if SINGLE_CHANGE.search(question) and len(varied) != 1:
            failures.append(f"The request asks for a single change, but the proposed test varies "
                            f"{len(varied)} elements: {', '.join(varied) or 'none named'}.")
        if keep := KEEP_FIXED.search(question):
            factors = [f.strip() for f in re.split(r",\s*(?:and\s+)?|\s+and\s+", keep[1]) if f.strip()]
            fixed = plain(" ".join(h for h in test.get("held_fixed") or [] if isinstance(h, str)))
            missing = [f for f in factors if plain(f) not in fixed and plain(f) not in plain(" ".join(varied))]
            if missing:
                review.append(f"The proposed test does not state that {', '.join(missing)} stay fixed, as the "
                              "request asks.")
        if slot := TEST_SLOT.search(question):
            region = slot[1].strip()
            actual = (scope or {}).get("region")
            # "Dallas" names the Dallas–Fort Worth market: the request's name may be the first part of the region's.
            if scope is None or not (region_matches("region", actual, [region]) or
                                     re.match(re.escape(plain(region)) + r"\b", plain(actual))):
                failures.append(f"The request asks to assess a test slot in {region}, but the proposed test uses "
                                f"{(scope or {}).get('region') or 'no recorded scope'}.")
        if TEXT_ONLY.search(question) and (VISUAL.search(" ".join(varied)) or not TEXTUAL.search(" ".join(varied))):
            failures.append(f"The request asks for a text-only test, but the proposed test varies "
                            f"{', '.join(varied) or 'no named text element'}.")
        # "a test that gives buyers a size cue earlier" names the change; "a test that could qualify them earlier"
        # states only a goal, which any element could serve.
        if (named := NAMED_CHANGE.search(question)) and not re.match(r"(?:could|would|might|can|will|may)\b",
                                                                       named[1].strip(), re.I) \
                and not words(named[1]) & words(described):
            review.append(f"The proposed test ({', '.join(varied) or 'no named change'}) does not name the change "
                          f"the request asks to test: {named[1].strip()}.")


def check_credit_ask(request, row, review):
    if not CREDIT_ASK.search(request["question"]):
        return
    analyzed = [c.get("comparison_id") for c in row["comparisons_json"]
                if isinstance(c, dict) and c.get("status") == "analyzed" and c.get("comparison_id")]
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", str(row.get("rationale", ""))) if re.search(r"\bcredit", s, re.I)]
    claim = " ".join(sentences)
    if not claim:
        review.append("The request's claim crediting one creative is not assessed.")
    elif analyzed and (missing := [c for c in analyzed if c not in claim]):
        review.append(f"The credit-claim assessment does not say what {', '.join(missing)} can support.")
    elif not analyzed and not CREDIT_UNVERIFIED.search(claim):
        review.append("No completed comparison supports the credited creative, and the assessment does not say "
                      "the claim is unverified.")


def check_brief_ask(request, row, source, failures, review):
    question = request["question"]
    if not BRIEF_ASK.search(question):
        return
    briefs = [c for c in row["creative_recommendations_json"] if isinstance(c, dict) and isinstance(c.get("brief"), dict)]
    if not briefs:
        review.append("The request asks for a new-creative brief, but none is published.")
        return
    for item in briefs:
        brief = item["brief"]
        if missing := [f for f in BRIEF_FIELDS if not (isinstance(brief.get(f), str) and brief[f].strip())]:
            review.append(f"The new-creative brief lacks {', '.join(missing)}.")
        wanted = ("still image" if re.search(r"\b(?:still|image|photo)\b", question, re.I) and
                  not re.search(r"\bvideo\b", question, re.I) else
                  "video" if re.search(r"\bvideo\b", question, re.I) and
                  not re.search(r"\b(?:still|image)\b", question, re.I) else None)
        if wanted and plain(brief.get("format")) != wanted:
            failures.append(f"The request asks for a new {wanted}, but the brief's format is {brief.get('format')!r}.")
        if STAY_ASK.search(question):
            keep = [k for k in brief.get("must_keep") or [] if isinstance(k, str) and k.strip()]
            base = item.get("base_ad_variant_id")
            records = [r["reason"] or "" for scope in source.scopes.get((request["case_id"],), ())
                       for r in current_limits(source, scope["scope_id"], base, request["as_of"])]
            if not keep:
                review.append("The request asks what should stay in a new creative, but the brief keeps nothing.")
            elif ungrounded := [k for k in keep if not any(plain(k) in plain(text) or plain(text) in plain(k)
                                                          for text in records)]:
                failures.append(f"The brief's must-keep terms are not in a current signed record for {base}: "
                                + "; ".join(ungrounded) + ".")


def check_peer_asks(request, row, source, peers, failures, review):
    question = request["question"]
    rationale = str(row.get("rationale", ""))
    refs = {r.get("source_id"): str(r.get("detail") or "") for r in row["evidence_refs_json"] if isinstance(r, dict)}
    for delivery_id in dict.fromkeys(d.lower() for d in REFERENCE_EXTRACT.findall(question)):
        delivery = source.delivery.get(delivery_id)
        if delivery is None or delivery["delivery_date"] > request["as_of"]:
            continue
        verdict = verdict_on(delivery_id, rationale)
        if delivery_id not in refs:
            review.append(f"The named reference extract {delivery_id} is not cited.")
        if BENCHMARK_ASK.search(question) and not verdict:
            review.append(f"The request asks whether {delivery_id} is a usable benchmark; the rationale does not say.")
        elif verdict == "compatible" and not benchmark_possible(request, source, delivery):
            failures.append(f"{delivery_id} is called a compatible benchmark, but it has no settled "
                            f"{request['success_event']} report in an eligible scope by the cutoff.")
    if brand := BRAND_BENCHMARK.search(question):
        named = [p for p in peers if plain(source.ads[p["ad_id"]].get("brand")) and
                 plain(source.ads[p["ad_id"]]["brand"]) in plain(brand[1])]
        if named and not any(verdict_on(p["delivery_id"], rationale) for p in named):
            review.append(f"The request asks whether {brand[1]} can set an engagement target; no benchmark verdict "
                          f"is given for {', '.join(p['delivery_id'] for p in named)}.")
    if PEER_IDEA.search(question) and peers:
        peer_ads = {p["ad_id"] for p in peers}
        sources = {*peer_ads, *(p["delivery_id"] for p in peers),
                   *(source.ads[a]["media_path"] for a in peer_ads if source.ads[a].get("media_path"))}
        record = " ".join([*(f"{source.ads[a]['ad_copy']} {source.ads[a]['cta']}" for a in peer_ads),
                           *(refs.get(s, "") for s in sources)])
        ideas = []
        for item in row["creative_recommendations_json"]:
            if not isinstance(item, dict):
                continue
            cited = {item.get("source_id"), *(item.get("source_ids") or [])} & sources
            borrowed = (item.get("brief") or {}).get("borrowed_detail") if isinstance(item.get("brief"), dict) else None
            if cited or borrowed:
                ideas.append(" ".join(str(x) for x in (item.get("reference"), borrowed) if x))
        if not ideas:
            review.append("The request asks for one idea from the peer creative; no recommendation cites the peer.")
            return
        quotes = [q for idea in ideas for q in QUOTED.findall(idea)]
        if not quotes:
            review.append("The peer idea does not quote the peer detail that inspired it.")
        elif not any(plain(q) in plain(record) for q in quotes):
            failures.append("The peer detail quoted for the idea is not in the peer's catalog copy or its recorded "
                            "creative observation.")


def benchmark_possible(request, source, delivery):
    """The least a benchmark needs: a settled report of the client's success event by the cutoff, from a scope
    the request can use (for the client's own deliveries)."""
    scope = source.scope_by_id.get(delivery["scope_id"], {})
    client = source.ads.get(delivery["ad_id"], {}).get("ad_source") != "peer"
    if client and not scope.get("eligible", False):
        return False
    history = source.outcomes.get((delivery["delivery_id"], request["success_event"]), ())
    return any(r["reported_on"] <= request["as_of"] and r["count"] is not None and
               (not r["settles_on"] or r["settles_on"] <= request["as_of"]) for r in history)


def check_answered_asks(request, row, source, peers, region_matches, has_condition, failures, review):
    """Each ask the request makes is answered by the output it calls for (see the module docstring)."""
    if not isinstance(row.get("comparisons_json"), list) or not isinstance(row.get("creative_recommendations_json"), list) \
            or not isinstance(row.get("evidence_refs_json"), list) or not isinstance(row.get("allocations_json"), list):
        review.append("The published fields cannot be read, so the request's asks cannot be checked.")
        return
    check_test_asks(request, row, source, region_matches, has_condition, failures, review)
    check_credit_ask(request, row, review)
    check_brief_ask(request, row, source, failures, review)
    check_peer_asks(request, row, source, peers, failures, review)
