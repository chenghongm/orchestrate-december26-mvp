"""Catalog, delivered windows, and reproducible observations of local assets."""
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

NOTES_PATH = Path(__file__).with_name("observations.json")
NOTES = json.loads(NOTES_PATH.read_text()) if NOTES_PATH.is_file() else {}
SIGN_OFF = re.compile(
    r"placement approval requires|reserve only|artwork must|placement sign.off|"
    r"cannot use this booking|outside this booking|not in this booking|"
    r"(?:creative|cut|asset|artwork|footage) (?:must|required)|"
    r"signed (?:placement|production|trafficking).{0,60}(?:note|sign.off|handoff)", re.I)
QUOTED_CUE = re.compile(r'[“"]([^”"]+)[”"]\s+(?:proposition\s+)?visible', re.I)
PRICE = re.compile(r"\$\s*\d|\b\d+(?:\.\d+)?\s*(?:USD|dollars)\b", re.I)


def playback_windows(source, delivery_id, cutoff):
    """Return the union of cutoff-eligible reported segments, keeping gaps."""
    visible = {}
    for row in source.segments.get((delivery_id,), ()):
        start, end = row["segment_start_ms"], row["segment_end_ms"]
        if row["reported_on"] <= cutoff and end > start:
            key = start, end
            if key not in visible or row["reported_on"] > visible[key]["reported_on"]:
                visible[key] = row
    windows = []
    for (start, end), row in sorted(visible.items()):
        if windows and windows[-1]["end_ms"] >= start:
            windows[-1]["end_ms"] = max(windows[-1]["end_ms"], end)
            windows[-1]["segment_ids"].append(row["segment_report_id"])
        else:
            windows.append({"start_ms": start, "end_ms": end, "segment_ids": [row["segment_report_id"]]})
    return windows


def window_label(window):
    return f"{window['start_ms'] / 1000:.3f}–{window['end_ms'] / 1000:.3f}s"


def representative_times(windows):
    return [round(w["start_ms"] + fraction * (w["end_ms"] - w["start_ms"]))
            for w in windows for fraction in (0.08, 0.25, 0.5, 0.75, 0.92)]


@lru_cache(maxsize=128)
def asset_digest(path):
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def reviewed_windows(dataset, path, windows):
    annotation = NOTES.get(path, {})
    if not annotation.get("sha256") or asset_digest(dataset / path) != annotation["sha256"]:
        return None
    matches = {(review["start_ms"], review["end_ms"]): review for review in annotation["windows"]}
    selected = [matches.get((w["start_ms"], w["end_ms"])) for w in windows]
    if not selected or not all(selected):
        return None
    return {
        "status": "verified", "method": "asset-matched representative frame review",
        "detail": " ".join(review["detail"] for review in selected),
        "visible_text": [text for review in selected for text in review["visible_text"]],
        "price_visible": any(review["price_visible"] for review in selected),
        "frame_ms": [time for review in selected for time in review["frame_ms"]],
    }


SENTENCE = re.compile(r"(?<=[.!?])\s+")
# A sentence that states the sign-off itself or its scope. The signed record is that evidence; a frame cannot add to it.
RECORD_BACKED = re.compile(
    r"\b(?:signed|sign[- ]?off|handoff|clear(?:ed|ance)|inventory (?:is|was|confirmed)|approved package|"
    r"apply the limit|separate placement|cross-check|"
    # Status of the paperwork rather than of the creative: a pending renewal, a proposal, a superseded spec.
    r"pending|booking proposal|follow-up only|superseded|after this report)\b", re.I)
# A sentence that asks something of the creative: what it must use, show, keep or leave out.
CREATIVE_DEMAND = re.compile(
    r"\b(?:needs?|requires? the (?:shipped )?creative|show|keep|start on|send no|must|use the|uses? (?!the delivered)|"
    r"visible|not satisfy|outside this booking|not in this booking|cannot use this booking|only the|"
    # Clearance that names what it covers ("cleared only if the price is legible", "cleared for the silver hero").
    r"only (?:if|for)|available if|cleared (?:for|the|under)|version cleared|outside (?:its|this) clearance)\b", re.I)
PERMISSION = re.compile(r"\bmay\b|\bis fine\b|\bfor (?:production )?reference\b", re.I)


def signed_clauses(question, limits):
    """Split signed placement terms into clauses: creative conditions to check, and clauses the record carries.

    Only the "placement approval requires" sentence of the question is a term; the rest of the question is the
    request. A clause that states the sign-off, its scope or a permission is backed by the signed record itself.
    """
    sentences = [part.strip() for r in limits if SIGN_OFF.search(r["reason"] or "")
                 for part in SENTENCE.split(r["reason"].strip()) if part.strip()]
    sentences += [part.strip() for part in SENTENCE.split(question)
                  if re.search(r"\bplacement approval requires\b", part, re.I)]
    creative, record = [], []
    for sentence in dict.fromkeys(sentences):
        demand = CREATIVE_DEMAND.search(sentence)
        backed = (RECORD_BACKED.search(sentence) and not demand) or (PERMISSION.search(sentence) and not
                                                                     re.search(r"\bmust\b", sentence, re.I))
        (record if backed else creative).append(sentence)
    return {"creative": creative, "record_backed": record}


def signed_requirements(question, limits):
    """The creative conditions of the signed placement terms, one clause each."""
    return signed_clauses(question, limits)["creative"]


def approval(requirements, observations, ad):
    """Enforce only rules whose visual evidence and meaning are established."""
    if not requirements:
        return "not_required"
    if not observations or any(o.get("status") != "verified" for o in observations):
        return "unverified"
    for requirement in requirements:
        cue = QUOTED_CUE.search(requirement)
        unpriced = re.search(r"\bunpriced\b|\bno (?:displayed |visible )?pric(?:e|ing)\b", requirement, re.I)
        if not cue and not unpriced:
            return "unverified"
        if unpriced and (PRICE.search(ad.get("ad_copy") or "") or any(o.get("price_visible") for o in observations)):
            return "fails"
        if unpriced and any(o.get("price_visible") is not False for o in observations):
            return "unverified"
        if cue and not all(any(cue[1].casefold() in text.casefold() for text in o.get("visible_text", ()))
                           for o in observations):
            return "unverified"
    return "passes"
