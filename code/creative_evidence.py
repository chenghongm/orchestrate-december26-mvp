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


# Sentence ends: not after an initial or common abbreviation ("U.S.", "e.g."), and only before a new sentence.
SENTENCE = re.compile(r"(?<=[.!?])(?<!\b[A-Z]\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)\s+(?=[A-Z0-9“\"‘'(])")
# Within a sentence a permission and a demand can share one sentence ("X may remain, but the price requires ...").
# "While" and "though" split only after a comma: "visible while the wearer is moving" is one condition.
CLAUSE = re.compile(r"\s*;\s*|,?\s+but\s+|,\s+(?:while|whereas|although|though)\s+", re.I)
# The state of the paperwork, or an instruction on how to check: the signed record carries these.
STATUS = re.compile(r"\b(?:pending|booking proposal|follow-up only|superseded|after this report|apply the limit|"
                    r"check the media)\b", re.I)
# Wording that makes a clause mandatory. A mandatory clause is always checked, whatever else it says.
MANDATORY = re.compile(
    r"\b(?:must|requir(?:e|es|ed|ing)|needs?|cannot|can't|do not|does not|is not|are not|not approved|outside|excluded|"
    r"insufficient|reserved for|is for|legib\w*|readabl\w*)\b|(?<!-)\bonly\b", re.I)
# A clause that states the sign-off itself or its scope. The signed record is that evidence; a frame cannot add to it.
RECORD_BACKED = re.compile(
    r"\b(?:signed|sign[- ]?off|handoff|clear(?:ed|ance)|inventory (?:is|was|confirmed)|approved package|"
    r"separate placement|cross-check)\b", re.I)
# A clause that asks something of the creative: what it must use, show, keep or leave out.
CREATIVE_DEMAND = re.compile(
    r"\b(?:show|keep|start on|send no|use the|uses? (?!the delivered)|visible|"
    # Clearance that names what it covers ("cleared for the silver hero", "the version cleared under ...").
    r"available if|cleared (?:for|the|under)|version cleared)\b", re.I)
PERMISSION = re.compile(r"\bmay\b|\bis fine\b|\bfor (?:production )?reference\b", re.I)
# Keeping a served element as served is met by the delivered ad by definition; it binds recommended changes only.
UNCHANGED = re.compile(r"\b(?:stays?|remains?)\s+(?:as served|unchanged)\b", re.I)


# A condition attached to a status or keep-as-served statement means it is not met by default.
CONDITION = re.compile(r"\b(?:unless|until|except|provided|if|once|when)\b", re.I)
# The modal that belongs to a keep-as-served phrase ("must stay unchanged") is part of that phrase.
UNCHANGED_PHRASE = re.compile(r"(?:\b(?:must|should|will|to)\s+)?" + UNCHANGED.pattern, re.I)
# Places where a clause that mixes a status or keep-as-served statement with a demand may be cut in two.
JOIN = re.compile(r",?\s+(?:and|so|then|and so)\s+|,\s+", re.I)


def single_class(clause):
    """creative, unchanged, record_backed, or review when one clause both states a status or keeps something as
    served and makes a further demand: the demand is found in what is left once that statement is removed.
    """
    for marker, kind in ((STATUS, "record_backed"), (UNCHANGED_PHRASE, "unchanged")):
        if marker.search(clause):
            rest = marker.sub(" ", clause)
            return "review" if MANDATORY.search(rest) or CONDITION.search(rest) else kind
    if MANDATORY.search(clause):
        return "creative"
    if PERMISSION.search(clause) or (RECORD_BACKED.search(clause) and not CREATIVE_DEMAND.search(clause)):
        return "record_backed"
    return "creative"  # an unrecognised clause is checked rather than assumed


def classify_clause(clause):
    """(kind, text) parts of one clause. A clause that mixes a status or keep-as-served statement with a demand
    is cut where the two meet; if no cut separates them, the whole clause is kept as review.
    """
    kind = single_class(clause)
    if kind != "review":
        return [(kind, clause)]
    parts = [part.strip(" ,;") for part in JOIN.split(clause) if part.strip(" ,;")]
    if len(parts) > 1 and all(len(part.split()) >= 2 for part in parts):
        kinds = [single_class(part) for part in parts]
        if "review" not in kinds:
            return list(zip(kinds, parts))
    return [("review", clause)]


def signed_clauses(question, limits):
    """Split signed placement terms into clauses: creative conditions to check, clauses the signed record itself
    carries, keep-as-served clauses that the delivered ad meets and that bind only recommended changes, and
    review clauses that mix a status or keep-as-served statement with a demand no cut could separate.

    Only the "placement approval requires" sentence of the question is a term; the rest of the question is the
    request. Each sentence is split further where a permission and a demand share it.
    """
    sentences = [part.strip() for r in limits if SIGN_OFF.search(r["reason"] or "")
                 for part in SENTENCE.split(r["reason"].strip()) if part.strip()]
    sentences += [part.strip() for part in SENTENCE.split(question)
                  if re.search(r"\bplacement approval requires\b", part, re.I)]
    result = {"creative": [], "record_backed": [], "unchanged": [], "review": []}
    for sentence in dict.fromkeys(sentences):
        for clause in CLAUSE.split(sentence):
            clause = clause.strip(" ,;")
            if len(clause.split()) >= 2:
                for kind, part in classify_clause(clause):
                    result[kind].append(part)
    return {key: list(dict.fromkeys(values)) for key, values in result.items()}


def signed_requirements(question, limits):
    """The clauses a creative must be checked against: creative conditions and unseparated review clauses."""
    clauses = signed_clauses(question, limits)
    return clauses["creative"] + clauses["review"]


def cap_for_review(verdict, requirements):
    """A clause kept as review can fail a creative but never pass it: a pass becomes unverified."""
    if verdict == "passes" and any(kind == "review" for text in requirements for kind, _ in classify_clause(text)):
        return "unverified"
    return verdict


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
    return cap_for_review("passes", requirements)
