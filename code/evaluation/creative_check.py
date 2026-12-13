"""Independent judgement of signed creative requirements for the evaluator.

The planner records what it saw in each delivered asset. The evaluator accepts such a record only when it
belongs to the delivered asset and covers exactly the cutoff-eligible playback windows, then asks its own
question of the model. A verdict counts only when every quote it relies on appears in the recorded text.
"""
import hashlib
import json
import re
from collections import defaultdict

from creative_evidence import approval, playback_windows, reviewed_windows, signed_requirements



def inspection_digest(trace):
    """Identifies the planner observations a saved verdict was based on."""
    payload = json.dumps(trace.get("creative_inspections") or {}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def recorded_observations(source, cutoff, trace, ad, deliveries):
    """The planner's verified observations for these deliveries, or None if any cannot be matched."""
    inspections = trace.get("creative_inspections") or {}
    path = ad.get("media_path")
    found = []
    for delivery in deliveries:
        observation = inspections.get(delivery["delivery_id"])
        if not observation or observation.get("status") != "verified":
            return None
        if path and observation.get("source_id") not in (path, None):
            return None
        if path and path.lower().endswith(".mp4"):
            expected = [(w["start_ms"], w["end_ms"]) for w in playback_windows(source, delivery["delivery_id"], cutoff)]
            recorded = [(w["start_ms"], w["end_ms"]) for w in observation.get("windows", [])]
            if not expected or expected != recorded:
                return None
        found.append(observation)
    return found or None


def judge(model, requirements, observations, ad):
    sentences = list(requirements)  # already one signed creative clause each
    record = [o["detail"] for o in observations if o.get("detail")]
    record += [text for o in observations for text in o.get("visible_text", ())]
    record += [f"Ad copy: {ad.get('ad_copy')}", f"Call to action: {ad.get('cta')}"]
    answer = model.ask(
        "You are auditing a media plan. For the signed creative condition below, decide from the inspection "
        "record alone whether the shipped creative satisfies it. The signed record itself is the sign-off; "
        "judge only what the creative shows, says or leaves out. Reply in JSON: status is passes, fails or "
        "unverified; quotes lists the exact passages from the record that decide it; reason is one sentence. "
        "Choose unverified when the record is silent or ambiguous.\nCondition: "
        + json.dumps(sentences, ensure_ascii=False) + "\nInspection record: " + json.dumps(record, ensure_ascii=False),
        stage="evaluator_creative_judge")
    text = " ".join(" ".join(record).split()).casefold()

    def verdict(item):
        status = str(item.get("status", "")).strip().lower()
        quotes = item.get("quotes", item.get("evidence"))
        quotes = [q for q in quotes if isinstance(q, str) and q.strip()] if isinstance(quotes, list) else []
        if status not in ("passes", "fails", "unverified"):
            return None, quotes
        grounded = bool(quotes) and all(" ".join(q.split()).casefold() in text for q in quotes)
        return (status if grounded else "unverified"), quotes

    if not isinstance(answer, dict):
        return {"status": "unverified", "quotes": [], "reason": "No usable model judgement."}
    # Accept an overall verdict, per-condition verdicts, or both; any grounded failure fails.
    items = [i for i in answer.get("conditions", answer.get("requirements", [])) if isinstance(i, dict)] \
        if isinstance(answer.get("conditions", answer.get("requirements")), list) else []
    parts = [p for p in (verdict(i) for i in items + ([answer] if "status" in answer else [])) if p[0]]
    if not parts:
        return {"status": "unverified", "quotes": [], "reason": "No usable model judgement."}
    statuses = {status for status, _ in parts}
    return {"status": "fails" if "fails" in statuses else "passes" if statuses == {"passes"} else "unverified",
            "quotes": list(dict.fromkeys(q for _, quotes in parts for q in quotes)),
            "reason": answer.get("reason") if isinstance(answer.get("reason"), str) else None}


def current_limits(source, scope_id, ad_id, cutoff):
    """The most recently effective, then most recently reported, ad limit records at the cutoff."""
    visible = [r for r in source.limits.get((scope_id, ad_id), ())
               if r["reported_on"] <= cutoff and r["effective_on"] <= cutoff]
    version = max(((r["effective_on"], r["reported_on"]) for r in visible), default=None)
    return [r for r in visible if (r["effective_on"], r["reported_on"]) == version]


def creative_verdicts(request, trace, source, model):
    """Judge each eligible candidate's signed creative requirements that the offline rules cannot settle."""
    cutoff = request["as_of"]
    scopes, deliveries = source.case(request)
    groups = defaultdict(list)
    for delivery in deliveries:
        groups[delivery["scope_id"], delivery["ad_id"]].append(delivery)
    eligible_scopes = {scope["scope_id"] for scope in scopes if scope["eligible"]}
    verdicts = {}
    for (scope_id, ad_id), ds in sorted(groups.items()):
        ad = source.ads.get(ad_id)
        if (scope_id not in eligible_scopes or not ad or ad["ad_source"] != "campaign"
                or ad["campaign_id"] != request["campaign_id"]):
            continue
        terms = signed_requirements(request["question"], current_limits(source, scope_id, ad_id, cutoff))
        if not terms:
            continue
        facts = [reviewed_windows(source.dataset, ad["media_path"], playback_windows(source, d["delivery_id"], cutoff))
                 for d in ds] if ad["media_path"] else []
        if approval(terms, facts if all(facts) else [], ad) in ("passes", "fails"):
            continue
        observations = recorded_observations(source, cutoff, trace, ad, ds)
        if observations:
            verdict = judge(model, terms, observations, ad)
            planner = planner_judgement(trace, scope_id, ad_id)
            if verdict["status"] in ("passes", "fails") and planner in ("passes", "fails") and planner != verdict["status"]:
                # Two independent model readings of the same clauses and record disagree. That is an unresolved
                # semantic question for a reviewer, not a verified violation by either side.
                verdict = {**verdict, "status": "disputed", "own_status": verdict["status"], "planner_status": planner}
            verdicts[f"{scope_id}|{ad_id}"] = verdict
    return verdicts


def planner_judgement(trace, scope_id, ad_id):
    """The planner's published model judgement for this candidate, if it made one; its rule results are not
    readings and are left to the evaluator's own rules."""
    for check in trace.get("candidate_checks") or ():
        approval_record = check.get("creative_approval") or {}
        if (check.get("scope_id"), check.get("ad_id")) == (scope_id, ad_id) and \
                str(approval_record.get("method", "")).startswith("model"):
            return approval_record.get("status")
    return None
