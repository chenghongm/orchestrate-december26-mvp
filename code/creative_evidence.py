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


def signed_requirements(question, limits):
    rules = [r["reason"] for r in limits if SIGN_OFF.search(r["reason"] or "")]
    if re.search(r"\bplacement approval requires\b", question, re.I):
        rules.append(question)
    return list(dict.fromkeys(rules))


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
