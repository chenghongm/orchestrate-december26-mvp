"""Independent judgement of signed creative requirements for the evaluator.

The planner records what it saw in each delivered asset. The evaluator accepts such a record only when it
belongs to the delivered asset and covers exactly the cutoff-eligible playback windows, then asks its own
question of the model. A verdict counts only when every quote it relies on appears in the recorded text.
"""
import hashlib
import json
import re

from creative_evidence import playback_windows

REQUIREMENT_TERMS = re.compile(r"\b(?:requir\w*|approv\w*|sign\w*|clear\w*|must|visible|display\w*|show\w*|use)\b",
                               re.I)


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
    sentences = [part for text in requirements for part in re.split(r"(?<=[.!?])\s+", text)
                 if REQUIREMENT_TERMS.search(part)] or list(requirements)
    record = [o["detail"] for o in observations if o.get("detail")]
    record += [text for o in observations for text in o.get("visible_text", ())]
    record += [f"Ad copy: {ad.get('ad_copy')}", f"Call to action: {ad.get('cta')}"]
    answer = model.ask(
        "You are auditing a media plan. For the signed creative condition below, decide from the inspection "
        "record alone whether the shipped creative satisfies it. Reply in JSON: status is passes, fails or "
        "unverified; quotes lists the exact passages from the record that decide it; reason is one sentence. "
        "Choose unverified when the record is silent or ambiguous.\nCondition: "
        + json.dumps(sentences, ensure_ascii=False) + "\nInspection record: " + json.dumps(record, ensure_ascii=False))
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
