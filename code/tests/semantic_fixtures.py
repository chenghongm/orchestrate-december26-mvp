"""Manually specified decision semantics and independently written paraphrases."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.extraction import extract

# Human-readable contract: all candidates must have zero live-mode misroutes and
# written Finance approval. All except ad_42 must have at least nine confirmed outcomes.
EXPECTED = {
    ("confirmed_outcomes", "count", ">=", 9, (("ad_id", "=", "ad_42"),)),
    ("live_mode_misrouting_rate", "count", "<=", 0, ()),
}
QUESTIONS = (
    ("Require at least 9 confirmed outcomes unless ad_42 is selected. Require zero live-mode misroutes. "
     "Obtain written Finance approval before funding."),
    ("Obtain written Finance approval before funding. Require zero live-mode misroutes. "
     "Require at least 9 confirmed outcomes unless ad_42 is selected."),
    ("Finance must sign off in writing before any booking. Live-mode misroutes must not exceed zero. "
     "Require no fewer than nine verified outcomes except for ad_42."),
    ("A placement may go live only with Finance's written authorization. "
     "Apart from ad_42, a placement cannot be booked without nine confirmed outcomes. "
     "Any live-mode routing error disqualifies the placement."),
)
REQUEST = {"case_id": "semantic_fixture", "campaign_id": "fixture_campaign",
           "secondary_metric": "placement_accuracy", "secondary_operator": ">=", "secondary_limit_pct": "90"}
METRICS = {"placement_accuracy", "live_mode_misrouting_rate"}


def score(model=None):
    reports = []
    for index, question in enumerate(QUESTIONS, 1):
        result = extract({**REQUEST, "question": question}, "", [], METRICS, model)
        actual = {(r["metric"], r["unit"], r["operator"], r["limit"],
                   tuple((p["field"], p["operator"], p["value"]) for p in r["except_if"]))
                  for r in result.rules if r["kind"] == "metric_limit" and not r["applies_if"]}
        approval_review = any("finance" in item["source_text"].lower() for item in result.unresolved)
        reports.append({"fixture": index, "expected_numeric_rules": len(EXPECTED),
                        "matched_numeric_rules": len(actual & EXPECTED),
                        "approval_unresolved": approval_review, "exact_numeric_match": actual == EXPECTED,
                        "semantic_available": result.semantic_available, "conflicts": len(result.conflicts)})
    return reports


if __name__ == "__main__":
    import argparse
    import json
    from models import Model
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    model = None
    if args.env_file:
        from dotenv import load_dotenv
        load_dotenv(args.env_file, override=False)
        model = Model()
        if not model.configured:
            raise SystemExit("Semantic model is unavailable.")
    print(json.dumps(score(model), indent=2))
