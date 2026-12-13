"""Derive experiment factors from delivered payloads and account design records."""
import re
from dataclasses import dataclass

from creative_evidence import playback_windows

FACTORS = {
    "opening caption": r"opening (?:caption|line|copy|text)|caption (?:opening|hook)|first line",
    "caption": r"caption|body copy|ad copy|wording|headline|copy",
    "CTA": r"CTA|call[- ]to[- ]action|button",
    "video cut": r"video|footage|playback|cut|shot|scene|segment|excerpt",
    "visual asset": r"visual|image|photo|gallery|artwork|creative format|media asset",
    "audience": r"audience|age band|targeting",
    "placement": r"placement|platform|channel",
    "offer": r"offer|discount|promotion|price",
    "destination": r"destination|landing page",
    "language": r"language|translation",
    "region": r"region|market|geography",
}


@dataclass
class Design:
    differences: tuple
    fixed: tuple
    verified: bool
    randomized: bool | None


def factors_in(text):
    factors = {name for name, pattern in FACTORS.items() if re.search(r"\b(?:" + pattern + r")\b", text, re.I)}
    if "opening caption" in factors:
        factors.discard("caption")
    if "video cut" in factors:
        factors.discard("visual asset")
    return factors


def experiment_design(source, arms, records, cutoff):
    ads = [source.ads.get(d["ad_id"]) for ds in arms.values() for d in ds]
    if any(ad is None for ad in ads) or len(arms) < 2:
        return Design((), (), False, None)
    arm_keys = list(arms)
    schedule = {key: {d["delivery_date"] for d in arms[key]} for key in arm_keys}
    changed, fixed = set(), set()
    copy = {ad["ad_copy"] or "" for ad in ads}
    if len(copy) > 1:
        base = min(copy, key=len)
        changed.add("opening caption" if all(
            variant == base or variant.partition("\n")[2] == base for variant in copy) else "caption")
    else:
        fixed.add("caption")
    (changed if len({ad["cta"] for ad in ads}) > 1 else fixed).add("CTA")
    media = {ad["media_path"] for ad in ads}
    complete_windows = True
    if len(media) > 1:
        changed.add("visual asset")
    elif any(media):
        bounds = {key: {tuple((w["start_ms"], w["end_ms"]) for w in playback_windows(source, d["delivery_id"], cutoff))
                        for d in arms[key]} for key in arm_keys}
        complete_windows = all(bounds[key] and () not in bounds[key] for key in arm_keys)
        if complete_windows:
            (changed if any(bounds[key] != bounds[arm_keys[0]] for key in arm_keys[1:]) else fixed).add("video cut")
        fixed.add("source asset")
    dimensions = {"audience": ("audience", "age_band"), "placement": ("platform", "channel", "device", "os"),
                  "language": ("language",), "region": ("country", "region")}
    scopes = [source.scope_by_id.get(d["scope_id"]) for ds in arms.values() for d in ds]
    if all(scopes):
        for name, keys in dimensions.items():
            values = {tuple(scope[k] for k in keys) for scope in scopes}
            (changed if len(values) > 1 else fixed).add(name)
    if all(schedule[key] == schedule[arm_keys[0]] for key in arm_keys[1:]):
        fixed.add("delivery dates")
    held = " ".join(r["held_fixed"] for r in records)
    fixed.update(name for name in ("offer", "destination") if re.search(r"\b" + name + r"\b", held, re.I))
    # Read explicit change clauses and exclude captions quoted as catalog excerpts.
    for record in records:
        unquoted = re.sub(r'“[^”]*”|"[^"]*"', "", record["changed_element"])
        for clause in re.split(r"(?<=[.!?])\s+|;", unquoted):
            if not re.search(r"\b(?:added|removed|swapped|changed|differ(?:ed|s)?|varied)\b", clause, re.I):
                continue
            declared = factors_in(clause)
            if "opening caption" in changed:
                declared.discard("caption")
            if "visual asset" in changed and "video cut" in declared and "video cut" not in changed:
                declared.discard("video cut")
            changed.update(declared - fixed)
    assignment = " ".join(r["assignment_method"] for r in records)
    if re.search(r"\b(?:non[- ]random|not random|self[- ]select|observational)\w*", assignment, re.I):
        randomized = False
    elif all(re.search(r"\brandom\w*\b|at random", r["assignment_method"], re.I) for r in records):
        randomized = True
    else:
        randomized = None
    video = any(path and path.lower().endswith(".mp4") for path in media)
    visual_known = (not video or len(media) > 1 or complete_windows or
                    bool(re.search(r"\b(?:media asset|same video|video held fixed|held the video fixed)\b", held, re.I)))
    verified = bool(changed and all(scopes) and all(records) and visual_known)
    return Design(tuple(sorted(changed)), tuple(sorted(fixed - changed)), verified, randomized)
