"""Offline smoke tests. Runs the API against the kickoff data in a temporary directory."""
import csv
from copy import deepcopy
from importlib.util import find_spec
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from agent import Planner, meets_limit
from checkpoint import ResponseCache
from evidence import Evidence
from evaluation.main import audit, extract_case, report
from evaluation.extraction import extract
from logging_config import UTCFormatter, display_path
from main import FIELDS, load_local_env, run, select_requests
from planning_context import peer_extracts
from models import Model, interpret
from node_trace import NodeTrace
from semantic_fixtures import score as score_semantic_fixtures


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def inspect_fresh(planner, path, start, end):
    """One uncached inspection, so each fixture answer is screened on its own."""
    planner.response_cache = ResponseCache()
    return planner.inspect_model(path, start, end)


class WorkflowSmokeTests(unittest.TestCase):
    def test_log_paths_do_not_reveal_the_home_directory(self):
        self.assertEqual(display_path(Path.cwd() / "runs" / "a.log"), str(Path("runs") / "a.log"))
        with tempfile.TemporaryDirectory(dir=Path.home()) as home_dir:
            self.assertTrue(display_path(Path(home_dir) / "x.log").startswith("~/"))
        self.assertNotIn(str(Path.home()), display_path(Path.home() / "elsewhere" / "x.log"))

    @classmethod
    def setUpClass(cls):
        cls.dataset = Path(os.environ.get("ORCHESTRATE_TEST_DATASET", CODE_DIR.parent / "dataset"))
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.work = Path(temporary.name)
        cls.store = Evidence(cls.dataset)

    def execute(self, name, request_file, case_ids=()):
        directory = self.work / name
        output = directory / "output.csv"
        with patch.dict(os.environ, {
            "OPENAI_API_KEY": "",
            "ORCHESTRATE_MODEL": "",
            "ORCHESTRATE_TEXT_CONCURRENCY": "4",
            "ORCHESTRATE_VISION_CONCURRENCY": "2",
        }):
            with self.assertLogs("models", level="WARNING") as logs:
                summary = run(self.dataset, self.dataset / request_file, output, directory, case_ids=case_ids)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("OPENAI_API_KEY, ORCHESTRATE_MODEL", logs.output[0])
        self.assertIn("Python fallback", logs.output[0])
        return summary, csv_rows(output), directory

    def test_starbucks_sample_allocation_and_observation(self):
        summary, rows, _ = self.execute("sample", "sample_marketing_requests.csv", ("case_01",))
        self.assertEqual(summary["model_calls"], 0)
        row, = rows
        amounts = {allocation["ad_variant_id"]: allocation["allocation_usd"]
                   for allocation in json.loads(row["allocations_json"])}
        self.assertEqual(amounts, {"ad_12": 55, "ad_13": 110})
        self.assertEqual(float(row["unallocated_budget_usd"]), 15)
        creative = json.loads(row["creative_recommendations_json"])
        if (CODE_DIR / "observations.json").is_file():
            self.assertEqual(creative[0]["reference"], "00:03–00:04")
        else:
            self.assertEqual(creative, [])

    def test_duplicate_interpretation_keeps_evidence_separate(self):
        summary, rows, directory = self.execute("duplicates", "marketing_requests.csv", ("case_37", "case_526"))
        self.assertEqual(summary["interpretations"], 1)
        self.assertEqual([row["case_id"] for row in rows], ["case_37", "case_526"])
        left, right = [json.loads(line) for line in (directory / "scored_traces.jsonl").read_text().splitlines()]
        self.assertEqual(left["interpretation_group"], right["interpretation_group"])
        left_scopes = {candidate["scope_id"] for candidate in left["candidate_checks"]}
        right_scopes = {candidate["scope_id"] for candidate in right["candidate_checks"]}
        self.assertTrue(left_scopes and right_scopes)
        self.assertTrue(left_scopes.isdisjoint(right_scopes))

    def test_cutoff_and_metric_cache_keep_pending_distinct_from_zero(self):
        request = next(row for row in csv_rows(self.dataset / "sample_marketing_requests.csv")
                       if row["case_id"] == "case_01")
        video = self.store.metrics([self.store.delivery["delivery_03"]], request)
        text = self.store.metrics([self.store.delivery["delivery_04"]], request)
        later = self.store.metrics([self.store.delivery["delivery_04"]], {**request, "as_of": "2026-06-08"})
        self.assertAlmostEqual(video["rate"], 100 / 30)
        self.assertEqual(text["secondary_status"], "pending")
        self.assertIsNone(text["rate"])
        self.assertEqual(later["secondary_status"], "confirmed")
        self.assertEqual(later["rate"], 0)

    def test_secondary_limit_change_is_evaluated_separately(self):
        self.assertIs(meets_limit(8, "confirmed", "<=", 10), True)
        self.assertIs(meets_limit(8, "confirmed", "<=", 6), False)
        self.assertIsNone(meets_limit(None, "pending", "<=", 10))

    def test_one_live_mode_misroute_blocks_funding_at_95_percent_accuracy(self):
        request = {
            "case_id": "synthetic_routing", "campaign_id": "synthetic_campaign",
            "question": "Require first-attempt accuracy of at least 94%. Require zero live-mode misroutes.",
            "as_of": "2026-10-23", "budget_usd": "140", "objective": "cost_per_outcome",
            "success_event": "completed_checkout", "secondary_metric": "first_attempt_accuracy",
            "secondary_operator": ">=", "secondary_limit_pct": "94",
        }
        scope = {"scope_id": "synthetic_scope", "region": "Eastern", "audience": "Merchants",
                 "channel": "feed", "eligible": 1, "max_spend_usd": 140}
        ad_id = "synthetic_ad"
        delivery_id = "synthetic_delivery"
        delivery = {"delivery_id": delivery_id, "ad_id": ad_id,
                    "scope_id": scope["scope_id"], "spend_usd": 100}
        report_fields = {"reported_on": request["as_of"], "settles_on": None}
        outcomes = {(delivery_id, request["success_event"]): [{
            **report_fields, "report_id": "synthetic_outcomes", "event": request["success_event"],
            "count": 20, "measurement_definition": "completed checkout",
        }]}
        model = Mock()
        model.ask.return_value = None
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "routing.jsonl"))
        intent = interpret(model, request)
        with patch.dict(self.store.ads, {ad_id: {"campaign_id": request["campaign_id"],
                                                  "ad_source": "campaign"}}), patch.dict(self.store.outcomes, outcomes):
            for misroutes in (0, 1):
                with self.subTest(misroutes=misroutes):
                    secondary = {
                        (delivery_id, metric): [{
                            **report_fields, "report_id": report_id, "metric": metric,
                            "numerator": count, "denominator": 100, "window_days": 3,
                        }]
                        for metric, report_id, count in (
                            ("first_attempt_accuracy", "synthetic_accuracy", 95),
                            ("live_mode_misrouting_rate", "synthetic_audit", misroutes),
                        )
                    }
                    with patch.dict(self.store.secondary, secondary):
                        self.store.snapshots.cache_clear()
                        row, _ = planner.analyze(request, intent, ([scope], [delivery]))
                    decision, = row["decision_metrics_json"]
                    self.assertEqual(decision["secondary"]["value"], 95)
                    self.assertIs(decision["secondary"]["meets_limit"], True)
                    audit, = decision["additional_metrics"]
                    self.assertEqual(audit["value"], misroutes)
                    self.assertIs(audit["meets_limit"], misroutes == 0)
                    self.assertEqual(audit["source_text"], "Require zero live-mode misroutes.")
                    self.assertEqual(row["unallocated_budget_usd"], 140 if misroutes else 0)
                    if misroutes:
                        self.assertEqual(row["allocations_json"], [])
                    else:
                        allocation, = row["allocations_json"]
                        self.assertEqual(allocation["allocation_usd"], 140)

    def test_model_extracts_quoted_constraints_from_question_and_brief(self):
        question = "Only buy Facebook traffic. Keep the confirmed audit score at 95% or above."
        brief = "Require at least 9 confirmed outcomes before funding."
        model = Mock()
        model.ask.return_value = {"constraints": [
            {"kind": "allocation_restriction", "dimension": "channel", "mode": "allow",
             "values": ["Facebook"], "source_text": "Only buy Facebook traffic."},
            {"kind": "metric_limit", "metric": "audit_score", "unit": "percent", "operator": ">=",
             "limit": 95, "source_text": "Keep the confirmed audit score at 95% or above."},
            {"kind": "minimum_confirmed_outcomes", "limit": 9, "source_text": brief},
            {"kind": "maximum_allocations", "limit": 0, "source_text": "Never allocate anything."},
        ]}
        constraints = interpret(model, {"question": question}, brief)["constraints"]
        self.assertCountEqual([(rule["kind"], rule["source"]) for rule in constraints], [
            ("minimum_confirmed_outcomes", "brief"), ("allocation_restriction", "question"),
            ("metric_limit", "question"),
        ])

    def test_minimum_outcomes_blocks_the_cheapest_candidate_below_threshold(self):
        request = next(row for row in csv_rows(self.dataset / "marketing_requests.csv")
                       if row["case_id"] == "case_43")
        model = Mock()
        model.ask.return_value = None
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "minimum.jsonl"))
        key = ("delivery_820", request["success_event"])
        original = self.store.outcomes[key]
        latest = max(original, key=lambda row: row["reported_on"] if row["reported_on"] <= request["as_of"] else "")
        for count in (8, 9):
            with self.subTest(count=count):
                # Lower the winning line's historical spend so it remains cheaper at both counts.
                scopes, deliveries = self.store.case(request)
                deliveries = [{**delivery, "spend_usd": 40} if delivery["delivery_id"] == key[0]
                              else delivery for delivery in deliveries]
                updated = [{**row, "count": count} if row is latest else row for row in original]
                with patch.dict(self.store.outcomes, {key: updated}):
                    self.store.snapshots.cache_clear()
                    self.addCleanup(self.store.snapshots.cache_clear)
                    row, _ = planner.analyze(request, interpret(model, request), (scopes, deliveries))
                allocation, = row["allocations_json"]
                self.assertEqual(allocation["ad_variant_id"], "ad_41" if count == 9 else "ad_42")
                self.assertEqual(row["unallocated_budget_usd"], 0 if count == 9 else 80)

    def test_scored_case_economics_and_routing(self):
        _, rows, _ = self.execute("decision-correctness", "marketing_requests.csv",
                                  ("case_36", "case_59", "case_429", "case_43", "case_470"))
        target, chagee, stripe, samsung, negative = rows
        for row, ad_id, amount in ((target, "ad_09", 125), (chagee, "ad_101", 135), (samsung, "ad_41", 160)):
            allocation, = json.loads(row["allocations_json"])
            self.assertEqual((allocation["ad_variant_id"], allocation["allocation_usd"]), (ad_id, amount))
            self.assertEqual(float(row["unallocated_budget_usd"]), 0)
        target_metrics = json.loads(target["decision_metrics_json"])
        self.assertEqual({m["ad_variant_id"]: m["primary"]["value"] for m in target_metrics},
                         {"ad_09": 4819.36, "ad_11": 4259.36})
        chagee_forecasts = {m["ad_variant_id"]: m["forecast"] for m in json.loads(chagee["decision_metrics_json"])
                            if m["scope"]["scope_id"] == "scope_340"}
        self.assertEqual({ad: (f["projected_outcomes"], f["projected_net_value_usd"])
                          for ad, f in chagee_forecasts.items()}, {"ad_101": (21, 46.65), "ad_102": (28, 26)})
        self.assertEqual(json.loads(stripe["allocations_json"]), [])
        self.assertEqual(float(stripe["unallocated_budget_usd"]), 140)
        self.assertEqual(json.loads(negative["allocations_json"]), [])
        self.assertEqual(float(negative["unallocated_budget_usd"]), 135)

    def test_evaluator_detects_decision_mutations_without_planner_trace(self):
        requests = {r["case_id"]: r for r in csv_rows(self.dataset / "marketing_requests.csv")}
        sample = csv_rows(self.dataset / "sample_marketing_requests.csv")[0]
        model = Mock()
        model.ask.return_value = None
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "mutations.jsonl"))

        def plan(request):
            row, _ = planner.analyze(request, interpret(model, request, self.store.briefs[request["campaign_id"]]))
            verdict, detail = audit(request, row, {}, self.store)
            self.assertEqual(verdict, "PASS", detail)
            return row

        target = requests["case_36"]
        valid = plan(target)
        removed = {**valid, "allocations_json": [], "unallocated_budget_usd": 125,
                   "rationale": "Retain the entire budget."}
        inferior = deepcopy(valid)
        inferior["allocations_json"][0]["ad_variant_id"] = "ad_11"
        unrelated = {**valid, "evidence_refs_json": [{"source_id": "outcome-report_2395",
                                                     "detail": "Used as the qualifying outcome record."}]}
        missing = {**valid, "evidence_refs_json": [r for r in valid["evidence_refs_json"]
                                                   if r["source_id"] != "outcome-report_4980"]}

        routing = requests["case_429"]
        hold = plan(routing)
        switcher = requests["case_43"]
        switcher_valid = plan(switcher)
        stricter = {**switcher, "question": "Require at least 21 confirmed outcomes before funding."}
        stricter_hold = plan(stricter)
        extra_limit = {**stricter_hold, "allocations_json": switcher_valid["allocations_json"],
                       "unallocated_budget_usd": 0}

        for name, request, row, verdict, reason in (
            ("remove justified allocation", target, removed, "FAIL", "Unsupported full budget hold"),
            ("select a dominated option", target, inferior, "FAIL", "dominated by feasible ad_09"),
            ("violate additional constraint", stricter, extra_limit, "FAIL", "below required minimum 21"),
            ("replace critical evidence with unrelated citation", target, unrelated, "REVIEW", "Unrelated"),
            ("remove critical evidence", target, missing, "REVIEW", "missing decision citations"),
            ("justified budget hold", routing, hold, "PASS", "supports the allocation or budget hold"),
        ):
            with self.subTest(name=name):
                actual, detail = audit(request, row, {}, self.store)
                self.assertEqual(actual, verdict, detail)
                self.assertIn(reason, detail)

        with patch.dict(self.store.outcomes, {("delivery_2372", target["success_event"]): []}):
            verdict, detail = audit(target, valid, {}, self.store)
        self.assertEqual(verdict, "REVIEW", detail)
        self.assertIn("missing comparable confirmed outcome", detail)

        creative_gate = requests["case_64"]
        creative_row, _ = planner.analyze(creative_gate, interpret(model, creative_gate))
        verdict, detail = audit(creative_gate, creative_row, {}, self.store)
        self.assertEqual(verdict, "REVIEW", detail)
        self.assertIn("unresolved rollout wording", detail)

        key = ("scope_110", "ad_12")
        limited = [{**record, "remaining_capacity": 6} for record in self.store.limits[key]]
        with patch.dict(self.store.limits, {key: limited}):
            capacity = plan(sample)
            over_capacity = deepcopy(capacity)
            allocation = next(a for a in over_capacity["allocations_json"] if a["scope"]["scope_id"] == key[0])
            self.assertEqual(allocation["allocation_usd"], 54)
            allocation["allocation_usd"] = 55  # Passes the signed spend cap, but projects more than six outcomes.
            over_capacity["unallocated_budget_usd"] -= 1
            verdict, detail = audit(sample, over_capacity, {}, self.store)
        self.assertEqual(verdict, "FAIL", detail)
        self.assertIn("projected fulfillment exceeds remaining capacity 6", detail)

    def test_independent_extraction_paraphrases_negation_and_conditions(self):
        request = {"case_id": "synthetic", "campaign_id": "campaign", "secondary_metric": "delivery_accuracy",
                   "secondary_limit_pct": "90", "secondary_operator": ">="}
        scopes = [{"region": "Boston"}, {"region": "Seattle"}]
        question = ("For Boston, require no fewer than nine confirmed outcomes. "
                    "Delivery accuracy must not be below 95% except for Seattle. "
                    "Do not require at least 100 confirmed outcomes. "
                    "Live-mode misroutes must be less than 2.")
        result = extract({**request, "question": question}, "", scopes,
                         {"delivery_accuracy", "live_mode_misrouting_rate"})
        self.assertFalse(result.unresolved)
        rules = {rule["metric"]: rule for rule in result.rules}
        minimum = rules["confirmed_outcomes"]
        self.assertEqual((minimum["operator"], minimum["limit"]), (">=", 9))
        self.assertEqual(minimum["applies_if"], [{"field": "region", "operator": "=", "value": "boston"}])
        accuracy = rules["delivery_accuracy"]
        self.assertEqual((accuracy["operator"], accuracy["limit"]), (">=", 95))
        self.assertEqual(accuracy["except_if"], [{"field": "region", "operator": "=", "value": "seattle"}])
        self.assertEqual((rules["live_mode_misrouting_rate"]["operator"],
                          rules["live_mode_misrouting_rate"]["limit"]), ("<=", 1))

        strict = extract({**request, "question": "Delivery accuracy must be strictly above 95 percent."},
                         "", scopes, {"delivery_accuracy"})
        self.assertEqual((strict.rules[0]["operator"], strict.rules[0]["limit"]), (">", 95))
        fallback = extract({**request, "question": "Only fund when the creative meets sign-off."},
                           "", scopes, {"delivery_accuracy"})
        self.assertTrue(fallback.unresolved)
        model = Mock()
        quote = "Only purchase Facebook Feed inventory."
        model.ask.return_value = {"rules": [{
            "kind": "allocation_restriction", "dimension": "channel", "mode": "allow",
            "values": ["Facebook Feed"], "source": "question", "source_text": quote,
        }], "unresolved": []}
        semantic = extract({**request, "question": quote}, "", [{"channel": "facebook_feed"}],
                           {"delivery_accuracy"}, model)
        self.assertEqual(semantic.rules[0]["values"], ["facebook_feed"])
        unsupported = extract({**request, "question": quote}, "", [{"channel": "other_feed"}],
                              {"delivery_accuracy"}, model)
        self.assertFalse(unsupported.rules)
        self.assertTrue(unsupported.unresolved)
        contribution = "The signed contribution is $22 per qualifying unit for ad_09."
        model.ask.return_value = {"rules": [{
            "kind": "ad_contribution", "ad_id": "ad_09", "amount": 22, "source": "question",
            "source_text": contribution,
        }], "unresolved": []}
        prices = extract({**request, "question": contribution}, "", [], {"delivery_accuracy"}, model)
        self.assertFalse(prices.conflicts)
        self.assertEqual(len(prices.rules), 1)
        self.assertEqual(len(prices.rules[0]["sources"]), 2)

    def test_evaluator_reconciles_equivalence_and_records_material_conflict(self):
        request = next(r for r in csv_rows(self.dataset / "marketing_requests.csv") if r["case_id"] == "case_43")
        model = Mock()
        model.ask.return_value = None
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "semantic.jsonl"))
        row, _ = planner.analyze(request, interpret(model, request))
        quote = next(rule["source_text"] for rule in extract_case(request, self.store).rules
                     if rule.get("metric") == "confirmed_outcomes")
        self.assertEqual(extract_case(request, self.store).rules[0]["applies_if"],
                         [{"field": "proven_option", "operator": "=", "value": False}])
        semantic = {"kind": "metric_limit", "metric": "confirmed_outcomes", "unit": "count",
                    "operator": ">", "source": "question", "source_text": quote}
        model.ask.return_value = {"rules": [{**semantic, "limit": 8}], "unresolved": []}
        equivalent = extract_case(request, self.store, model)
        self.assertEqual(len(equivalent.rules), 1)
        self.assertEqual(len(equivalent.rules[0]["sources"]), 2)
        self.assertEqual(equivalent.conflicts, [])
        self.assertEqual(audit(request, row, {}, self.store, equivalent)[0], "PASS")
        model.ask.reset_mock()
        model.ask.return_value = {"rules": [{**semantic, "limit": 9}], "unresolved": []}
        conflicting = extract_case(request, self.store, model)
        model.ask.assert_called_once()
        conflict, = conflicting.conflicts
        self.assertEqual(conflict["source_text"], quote)
        self.assertEqual({rule["limit"] for rule in conflict["interpretations"]}, {9, 10})
        self.assertTrue(conflict["reason"])
        stats = {}
        verdict, detail = audit(request, row, {}, self.store, conflicting, stats)
        self.assertEqual(verdict, "REVIEW", detail)
        self.assertTrue(stats["additional_conflict_review"])
        report_path = self.work / "semantic-evaluation.md"
        self.assertEqual(report(report_path, [request], [row], [{}], self.dataset, model=model),
                         {"REVIEW": 1})
        stats_file = report_path.with_name("evaluation_stats.json")
        recorded = json.loads(stats_file.read_text())
        self.assertEqual(recorded["review_rate"], 1)
        self.assertEqual(recorded["semantic_conflict_rate"], 1)
        self.assertEqual(recorded["additional_review_cases_from_conflicts"], 1)
        self.assertEqual(recorded["conflict_induced_review_rate"], 1)
        self.assertEqual(recorded["other_conflict_cases"], 0)
        saved, = report_path.with_name("extraction_conflicts.jsonl").read_text().splitlines()
        self.assertEqual(json.loads(saved)["interpretations"], conflict["interpretations"])
        self.assertEqual(json.loads(saved)["conflict_type"], "semantic_vs_regex")

        clause = "If ad_41 is selected, require at least 21 confirmed outcomes."
        gated = {**request, "question": clause}
        verdict, detail = audit(gated, row, {}, self.store)
        self.assertEqual(verdict, "FAIL", detail)
        self.assertIn("below required minimum 21", detail)
        excepted = {**request, "question": "Require at least 21 confirmed outcomes unless ad_41 is selected."}
        self.assertEqual(audit(excepted, row, {}, self.store)[0], "PASS")

    def test_evaluator_exclusion_polarity_and_partial_clause_coverage(self):
        request = next(r for r in csv_rows(self.dataset / "marketing_requests.csv") if r["case_id"] == "case_43")
        model = Mock()
        model.ask.return_value = None
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "clauses.jsonl"))
        row, _ = planner.analyze(request, interpret(model, request))
        for operator, value, verdict in (("fewer than", 21, "FAIL"), ("fewer than", 20, "PASS"),
                                          ("at most", 19, "PASS"), ("at most", 20, "FAIL")):
            with self.subTest(operator=operator, value=value):
                q = {**request, "question": f"Exclude all options with {operator} {value} confirmed outcomes."}
                extraction = extract_case(q, self.store)
                rule, = extraction.rules
                self.assertEqual((rule["operator"], rule["limit"]), (">=", value + (operator == "at most")))
                self.assertEqual(audit(q, row, {}, self.store, extraction)[0], verdict)
        ambiguous = {**request, "question": "Exclude only options with fewer than 21 confirmed outcomes."}
        extraction = extract_case(ambiguous, self.store)
        self.assertFalse(extraction.rules)
        self.assertIn("polarity", extraction.unresolved[0]["reason"])
        self.assertEqual(audit(ambiguous, row, {}, self.store, extraction)[0], "REVIEW")

        quote = "Require at least 9 confirmed outcomes and written approval from Finance before funding."
        combined = {**request, "question": quote}
        model.ask.return_value = {"rules": [{
            "kind": "minimum_confirmed_outcomes", "limit": 9, "source": "question", "source_text": quote,
        }], "unresolved": []}
        for provider in (None, model):
            extraction = extract_case(combined, self.store, provider)
            rule, = extraction.rules
            self.assertEqual((rule["operator"], rule["limit"]), (">=", 9))
            self.assertEqual([item["source_text"] for item in extraction.unresolved],
                             ["written approval from Finance before funding."])
            self.assertEqual(audit(combined, row, {}, self.store, extraction)[0], "REVIEW")

        contradictory = {**request, "question":
                         "Require at least 21 confirmed outcomes. Require fewer than 20 confirmed outcomes."}
        stats_path = self.work / "partial-constraints.md"
        self.assertEqual(report(stats_path, [combined, contradictory], [row, row], [{}, {}], self.dataset),
                         {"REVIEW": 2})
        stats = json.loads(stats_path.with_name("evaluation_stats.json").read_text())
        self.assertEqual(stats["unresolved_extraction_rate"], 0.5)
        self.assertEqual(stats["extraction_conflict_cases"], 1)
        self.assertEqual(stats["other_conflict_cases"], 1)
        self.assertEqual(stats["semantic_conflict_cases"], 0)
        self.assertEqual(stats["conflict_induced_review_rate"], 0)

    def test_comparison_rejects_corrupted_raw_arm_numbers(self):
        request = next(r for r in csv_rows(self.dataset / "marketing_requests.csv") if r["case_id"] == "case_41")
        model = Mock()
        model.ask.return_value = None
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "arm-numbers.jsonl"))
        row, _ = planner.analyze(request, interpret(model, request))
        verdict, detail = audit(request, row, {}, self.store)
        self.assertEqual(verdict, "PASS", detail)
        for original, mutated, label in (
            ("77 qualifying outcomes", "999 qualifying outcomes", "qualifying outcomes"),
            ("$665.35 spend", "$999.35 spend", "spend"),
            ("56/770", "99/770", "secondary numerator"),
            ("56/770", "56/999", "secondary denominator"),
        ):
            with self.subTest(label=label):
                bad = deepcopy(row)
                comparison = next(item for item in bad["comparisons_json"]
                                  if item["status"] == "analyzed" and original in item["finding"])
                comparison["finding"] = comparison["finding"].replace(original, mutated, 1)
                verdict, detail = audit(request, bad, {}, self.store)
                self.assertEqual(verdict, "FAIL", detail)
                self.assertIn(f"({label})", detail)

    def test_completed_comparison_findings_mutations_and_legitimate_omissions(self):
        request = csv_rows(self.dataset / "sample_marketing_requests.csv")[0]
        model = Mock()
        model.ask.return_value = None
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "comparisons.jsonl"))
        row, _ = planner.analyze(request, interpret(model, request))
        self.assertEqual(audit(request, row, {}, self.store)[0], "PASS")
        no_completed = {**row, "comparisons_json": [c for c in row["comparisons_json"] if c["status"] != "analyzed"]}
        verdict, detail = audit(request, no_completed, {}, self.store)
        self.assertEqual(verdict, "FAIL", detail)
        self.assertIn("Required completed comparison", detail)
        for change, expected_reason in (
            (lambda comparison: comparison["arms"].pop(), "Wrong arms"),
            (lambda comparison: comparison.update(finding=""), "Required arm findings"),
            (lambda comparison: comparison.update(
                finding=comparison["finding"].replace("primary 9 USD", "primary 999 USD")), "disagrees with cutoff evidence"),
        ):
            bad = deepcopy(row)
            comparison = next(c for c in bad["comparisons_json"] if c["status"] == "analyzed")
            change(comparison)
            verdict, detail = audit(request, bad, {}, self.store)
            self.assertEqual(verdict, "FAIL", detail)
            self.assertIn(expected_reason, detail)
        original = next(c for c in row["comparisons_json"] if c["status"] == "analyzed")
        comp_id = original["comparison_id"]
        too_late = {(comp_id,): [{**arm, "reported_on": "2099-01-01"}
                               for arm in self.store.arms[(comp_id,)]]}
        explained = {**no_completed, "rationale": "No completed comparison was available at cutoff.",
                     "evidence_refs_json": [r for r in row["evidence_refs_json"] if r["source_id"] != comp_id]}
        with patch.dict(self.store.arms, too_late):
            verdict, detail = audit(request, explained, {}, self.store)
            self.assertEqual(verdict, "PASS", detail)
        waived = {**request, "question": "Use the settled rollout metrics. Skip completed comparisons."}
        verdict, detail = audit(waived, no_completed, {}, self.store)
        self.assertEqual(verdict, "PASS", detail)
        varied = "Video format changed from video to text. The CTA changed as well."
        compound = deepcopy(row)
        comparison = next(c for c in compound["comparisons_json"] if c["status"] == "analyzed")
        comparison["varied"] = [varied]
        comparison["finding"] += " The video format alone caused the lift."
        changed = {(comp_id,): [{**arm, "changed_element": varied} for arm in self.store.arms[(comp_id,)]]}
        with patch.dict(self.store.arms, changed):
            verdict, detail = audit(request, compound, {}, self.store)
        self.assertEqual(verdict, "FAIL", detail)
        self.assertIn("does not support the stated causal factor", detail)

    def test_creative_payloads_are_screened_before_targeted_rollout(self):
        _, rows, directory = self.execute("creative-payloads", "marketing_requests.csv",
                                          ("case_127", "case_41", "case_68", "case_121"))
        cut, opening, peer, size = rows
        traces = [json.loads(line) for line in (directory / "scored_traces.jsonl").read_text().splitlines()]
        analyzed = [next(c for c in json.loads(r["comparisons_json"]) if c["status"] == "analyzed")
                    for r in (cut, opening)]
        self.assertEqual(json.loads(cut["allocations_json"])[0]["ad_variant_id"], "ad_196")
        inspected = traces[0]["creative_inspections"]
        for delivery_id, expected in (("delivery_2018", (1700, 5400)), ("delivery_2019", (7200, 11600))):
            item = inspected[delivery_id]
            window, = item["windows"]
            self.assertEqual((window["start_ms"], window["end_ms"]), expected)
            self.assertGreaterEqual(len(item["frame_ms"]), 3)
            self.assertTrue(all(expected[0] <= timestamp < expected[1] for timestamp in item["frame_ms"]))
        self.assertTrue(inspected["delivery_2019"]["price_visible"])
        self.assertEqual(analyzed[0]["design_differences"], ["CTA", "video cut"])
        self.assertIn("Learn More", analyzed[0]["finding"])
        self.assertIn("Shop Now", analyzed[0]["finding"])
        self.assertIn("cannot isolate", analyzed[0]["finding"])
        self.assertEqual(analyzed[1]["design_differences"], ["opening caption"])
        self.assertIn("randomized comparison isolates", analyzed[1]["finding"])
        assessment, = traces[2]["peer_checks"]
        self.assertEqual(assessment["delivery_id"], "delivery_1977")
        self.assertTrue(assessment["audience_compatible"])
        self.assertFalse(assessment["can_benchmark_performance"])
        self.assertIn("All counted interactions", assessment["peer_engagement_definition"])
        self.assertIn("Paid outbound clicks", assessment["client_engagement_definitions"][0])
        self.assertTrue(any(ref["source_id"] == "delivery_1977" for ref in json.loads(peer["evidence_refs_json"])))
        self.assertIn("participating stores", json.loads(peer["creative_recommendations_json"])[0]["reference"])
        proposed = next(c for c in json.loads(size["comparisons_json"]) if c["status"] == "proposed")
        self.assertEqual(proposed["varied"], ["timing of the size cue"])
        self.assertIn("first caption line", proposed["arms"][1])
        self.assertEqual((proposed["estimated_cost_usd"], proposed["available_for_test_usd"]), (60, 62))
        self.assertTrue(proposed["fits_budget"])
        self.assertFalse(proposed["timing"]["can_inform_current_decision"])

    def test_each_causal_claim_is_checked_despite_disclaimers(self):
        requests = {r["case_id"]: r for r in csv_rows(self.dataset / "marketing_requests.csv")}
        model = Mock()
        model.ask.return_value = None
        model.configured = False
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "causal-claims.jsonl"))
        for case, added, expected in (
            ("case_127", "The CTA and cut cannot be isolated. The video cut alone drove the lift.", "FAIL"),
            ("case_127", "We cannot isolate the cut, but the cut independently caused the improvement.", "FAIL"),
            ("case_127", "The CTA was held fixed.", "FAIL"),
            ("case_127", "The cut may have influenced costs. We cannot isolate the CTA effect.", "PASS"),
            ("case_41", "The CTA drove the lower cost.", "FAIL"),
            ("case_41", "The opening caption caused the difference in this randomized comparison.", "PASS"),
            ("case_41", "The lower cost is attributable to the CTA.", "FAIL"),
            # Evidence wording and measurement terms are not causal claims.
            ("case_127", "No cut can be cleared to go live today from the supplied frames alone.", "PASS"),
            ("case_127", "Compare arms on the share of attributed new installs that produce a credited order.",
             "PASS"),
        ):
            with self.subTest(case=case, added=added):
                request = requests[case]
                row, _ = planner.analyze(request, interpret(model, request))
                comparison = next(item for item in row["comparisons_json"] if item["status"] == "analyzed")
                comparison["finding"] += " " + added
                verdict, detail = audit(request, row, {}, self.store)
                self.assertEqual(verdict, expected, detail)
        request = requests["case_127"]
        row, _ = planner.analyze(request, interpret(model, request))
        comparison = next(item for item in row["comparisons_json"] if item["status"] == "analyzed")
        comparison["finding"] += " The video cut alone drove the improvement."
        with patch.dict(self.store.segments, {("delivery_2018",): [], ("delivery_2019",): []}):
            verdict, detail = audit(request, row, {}, self.store)
        self.assertEqual(verdict, "REVIEW", detail)
        self.assertIn("Cannot verify the experimental design", detail)

    def test_offline_semantic_equivalence_against_independent_contract(self):
        scores = score_semantic_fixtures()
        self.assertEqual([row["matched_numeric_rules"] for row in scores], [2, 2, 2, 0])
        self.assertTrue(all(row["approval_unresolved"] for row in scores))

    def test_video_model_fallback_samples_representative_frames_inside_the_cut(self):
        def describe(prompt, pictures, skip=0, stage=None):
            sent = json.loads(re.search(r"Frame timestamps in order \(ms\): (\[[^]]*\])", prompt)[1])
            return {"price_visible": False, "frames": [{"timestamp_ms": ms, "elements": [
                {"kind": "caption", "description": "white caption at the bottom", "text": "A visible line"}]}
                for ms in sent[skip:]]}

        model = Mock()
        model.configured = True
        model.ask.side_effect = describe
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "frame-sampling.jsonl"))
        with patch("agent.frame", return_value="data:image/jpeg;base64,fixture") as read_frame:
            observation = inspect_fresh(planner, "fixture.mp4", 7200, 11600)
        times = [args.args[1] for args in read_frame.call_args_list]
        self.assertEqual(len(times), 5)
        self.assertEqual(times, sorted(set(times)))
        self.assertTrue(all(7.2 < time < 11.6 for time in times))
        self.assertEqual(len(model.ask.call_args.args[1]), 5)
        self.assertIn("7.200–11.600s", observation["reference"])
        # A frame that was sent but not described has not been checked, so the window is not verified.
        model.ask.side_effect = lambda prompt, pictures, stage=None: describe(prompt, pictures, skip=1)
        with patch("agent.frame", return_value="data:image/jpeg;base64,fixture"), \
                self.assertLogs("agent", level="WARNING") as logs:
            self.assertIsNone(inspect_fresh(planner, "fixture.mp4", 7200, 11600))
        self.assertIn("1 of 5 sent frames undescribed", logs.output[0])
        # A timestamp that was not sent, or one sent frame described twice, is not a match either.
        for name, change, problem in (("unsent time", lambda fs: [*fs, {**fs[0], "timestamp_ms": 99000}], "was not sent"),
                                      ("twice", lambda fs: [*fs, {**fs[0], "timestamp_ms": fs[0]["timestamp_ms"] + 20}],
                                       "is described twice")):
            model.ask.side_effect = lambda prompt, pictures, change=change, stage=None: {
                **describe(prompt, pictures), "frames": change(describe(prompt, pictures)["frames"])}
            with patch("agent.frame", return_value="data:image/jpeg;base64,fixture"), self.subTest(name), \
                    self.assertLogs("agent", level="WARNING") as logs:
                self.assertIsNone(inspect_fresh(planner, "fixture.mp4", 7200, 11600))
            self.assertIn(problem, logs.output[0])

    def test_http_429_retries_are_bounded_without_network(self):
        with patch.dict(os.environ, {
            "OPENAI_API_KEY": "offline-test-placeholder",
            "ORCHESTRATE_MODEL": "mock-model",
            "OPENAI_BASE_URL": "https://example.invalid/v1",
            "ORCHESTRATE_TEXT_CONCURRENCY": "4",
            "ORCHESTRATE_VISION_CONCURRENCY": "2",
        }):
            model = Model()
        error = HTTPError("https://example.invalid", 429, "rate limit", {"Retry-After": "0"}, None)
        with patch("models.urlopen", side_effect=error) as transport, patch("models.time.sleep") as sleep:
            with self.assertLogs("models", level="WARNING") as logs:
                self.assertIsNone(model.ask("Mocked retry check"))
        self.assertIn("reason=http_429 attempts=3", logs.output[-1])
        self.assertNotIn("offline-test-placeholder", "\n".join(logs.output))
        self.assertEqual(transport.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(model.errors, [{"category": "http_429", "attempts": 3}])

    def test_connection_resets_are_retried_inside_the_model_call(self):
        from http.client import RemoteDisconnected
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test-placeholder", "ORCHESTRATE_MODEL": "mock-model",
                                     "OPENAI_BASE_URL": "https://example.invalid/v1"}):
            model = Model()
        for error in (ConnectionResetError(54, "Connection reset by peer"), RemoteDisconnected("closed")):
            model.errors.clear()
            with patch("models.urlopen", side_effect=error) as transport, patch("models.time.sleep"):
                with self.subTest(error=type(error).__name__), self.assertLogs("models", level="WARNING"):
                    self.assertIsNone(model.ask("Mocked reset"))  # handled, not raised into the case
                    self.assertEqual(transport.call_count, 3)
                    self.assertEqual(model.errors, [{"category": "transport_or_response", "attempts": 3}])

    def test_log_timestamp_is_utc(self):
        formatter = UTCFormatter("%(asctime)s.%(msecs)03dZ %(levelname)s %(message)s",
                                 datefmt="%Y-%m-%dT%H:%M:%S")
        record = logging.LogRecord("models", logging.WARNING, "", 0, "API unavailable", (), None)
        record.created = 0.125
        record.msecs = 125
        self.assertEqual(formatter.format(record), "1970-01-01T00:00:00.125Z WARNING API unavailable")

    def test_env_file_errors_stop_both_entry_points_before_any_model_call(self):
        missing = self.work / "missing.env"
        present = self.work / "present.env"
        present.write_text("ORCHESTRATE_MODEL=\n", encoding="utf-8")
        with self.assertRaisesRegex(FileNotFoundError, "Local environment file not found"):
            load_local_env(missing)
        with patch.dict(sys.modules, {"dotenv": None}):
            with self.assertRaisesRegex(RuntimeError, "requirements-dev.txt"):
                load_local_env(present)
        for script in ("main.py", "evaluation/main.py"):
            result = subprocess.run([sys.executable, str(CODE_DIR / script), "--env-file", str(missing),
                                     "--output", str(self.work / "env-out.csv"), "--evaluation-dir",
                                     str(self.work / "env-eval")], capture_output=True, text=True,
                                    env={**os.environ, "OPENAI_API_KEY": ""}, cwd=CODE_DIR.parent, timeout=60)
            with self.subTest(script=script):
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("Local environment file not found", result.stdout + result.stderr)

    @unittest.skipUnless(find_spec("dotenv"), "optional python-dotenv dependency unavailable")
    def test_local_dotenv_preserves_exported_values(self):
        path = self.work / "developer.env"
        path.write_text("OPENAI_API_KEY=local-placeholder\n"
                        "ORCHESTRATE_MODEL=local-model\n"
                        "OPENAI_BASE_URL=https://example.invalid/v1\n", encoding="utf-8")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "", "ORCHESTRATE_MODEL": "exported-model"}, clear=True):
            load_local_env(path)
            self.assertEqual(os.environ["OPENAI_API_KEY"], "")
            self.assertEqual(os.environ["ORCHESTRATE_MODEL"], "exported-model")
            self.assertEqual(os.environ["OPENAI_BASE_URL"], "https://example.invalid/v1")
        with patch.dict(os.environ, {}, clear=True):
            load_local_env(path)
            self.assertEqual(os.environ["OPENAI_API_KEY"], "local-placeholder")
            self.assertEqual(os.environ["ORCHESTRATE_MODEL"], "local-model")

    def test_node_trace_persists_failure_and_elapsed_time(self):
        path = self.work / "failure" / "node_trace.jsonl"
        tracer = NodeTrace(path)
        def load_test_evidence():
            raise ValueError("test failure")

        with self.assertLogs("node_trace", level="INFO") as logs:
            with self.assertRaisesRegex(ValueError, "test failure"):
                with tracer.node(load_test_evidence, "case_test"):
                    load_test_evidence()
        start, end = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(start["node_id"], end["node_id"])
        self.assertEqual(start["status"], "RUNNING")
        self.assertEqual(end["status"], "FAILED")
        self.assertEqual(end["node"], load_test_evidence.__name__)
        self.assertTrue(end["function"].endswith(load_test_evidence.__qualname__))
        self.assertEqual(end["started_at_utc"], start["timestamp_utc"])
        self.assertTrue(end["ended_at_utc"].endswith("Z"))
        self.assertGreaterEqual(end["duration_ms"], 0)
        self.assertIn("status=FAILED", logs.output[-1])

    def test_node_summary_ranks_by_total_and_counts_statuses(self):
        path = self.work / "summary" / "node_trace.jsonl"
        tracer = NodeTrace(path)

        def frequent():
            pass

        def rare():
            pass

        with patch("node_trace.perf_counter", side_effect=[0, 4, 5, 8, 9, 14, 15, 15]):
            with self.assertLogs("node_trace", level="INFO") as logs:
                with tracer.node(frequent):
                    frequent()
                with self.assertRaises(ValueError):
                    with tracer.node(frequent):
                        raise ValueError("test")
                with tracer.node(rare):
                    rare()
                with tracer.node(frequent) as status:
                    status["status"] = "SKIPPED"
                tracer.write_summary()
        first, second = csv_rows(path.with_name("node_summary.csv"))
        self.assertTrue(first["function"].endswith(".frequent"))
        self.assertTrue(second["function"].endswith(".rare"))
        self.assertEqual(first["calls"], "3")
        self.assertEqual(first["total_ms"], "7000.000")
        self.assertEqual(first["avg_ms"], "2333.333")
        self.assertEqual(first["max_ms"], "4000.000")
        self.assertEqual([first["succeeded"], first["failed"], first["other"]], ["1", "1", "1"])
        self.assertIn("NODE SUMMARY rank=1", "\n".join(logs.output))

    def test_cli_persists_and_emits_runtime_logs(self):
        directory = self.work / "cli-logging"
        result = subprocess.run(
            [sys.executable, str(CODE_DIR / "main.py"), "--dataset", str(self.dataset),
             "--case", "case_37", "--output", str(directory / "output.csv"),
             "--evaluation-dir", str(directory)],
            env={**os.environ, "OPENAI_API_KEY": "", "ORCHESTRATE_MODEL": ""},
            cwd=self.work, capture_output=True, text=True, check=True,
        )
        output_lines = result.stdout.splitlines(keepends=True)
        self.assertEqual(json.loads(output_lines[-1])["cases"], 1)
        log_text = (directory / "model_api_run.log").read_text(encoding="utf-8")
        self.assertEqual(result.stderr, "")
        self.assertEqual("".join(output_lines[:-1]), log_text)
        self.assertIn("INFO Cases processed: 1/1.", log_text)
        self.assertIn("NODE START node=allocate_budget status=RUNNING scope=case_37", result.stdout)
        self.assertIn("NODE END node=allocate_budget status=SUCCEEDED scope=case_37", result.stdout)
        events = [json.loads(line) for line in (directory / "node_trace.jsonl").read_text().splitlines()]
        starts = {item["node_id"]: item for item in events if item["phase"] == "START"}
        ends = {item["node_id"]: item for item in events if item["phase"] == "END"}
        self.assertEqual(starts.keys(), ends.keys())
        for node_id, end in ends.items():
            self.assertEqual(end["started_at_utc"], starts[node_id]["timestamp_utc"])
            self.assertTrue(end["ended_at_utc"].endswith("Z"))
            self.assertGreaterEqual(end["duration_ms"], 0)
        self.assertTrue(any(item["node"] == "interpret_group" and item["status"] == "FALLBACK"
                            for item in ends.values()))
        self.assertIn("INFO Workflow started.", log_text)
        self.assertIn("WARNING Model API unavailable:", log_text)
        self.assertIn("INFO Workflow completed.", log_text)
        summary = csv_rows(directory / "node_summary.csv")
        self.assertIn("NODE SUMMARY rank=1", result.stdout)
        self.assertTrue(any(item["function"] == "evaluation.main.audit" and item["succeeded"] == "1"
                            for item in summary))
        self.assertIn("execution success rate=100.0%", log_text)
        self.assertIn("pass=1; review=0; fail=0; pass rate=100.0%", log_text)
        self.assertIn("response rate=N/A", log_text)
        error_log = (directory / "model_api_error.log").read_text(encoding="utf-8")
        self.assertIn("WARNING Model API unavailable:", error_log)
        self.assertIn("Test type: explicit IDs", error_log)
        self.assertNotIn("Cases processed:", error_log)
        for line in log_text.splitlines():
            self.assertRegex(line, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z ")

    def test_waiting_case_emits_heartbeat_before_completion(self):
        from models import interpret
        directory = self.work / "heartbeat"

        def delayed_interpret(*args):
            time.sleep(0.08)
            return interpret(*args)

        with patch.dict(os.environ, {"OPENAI_API_KEY": "", "ORCHESTRATE_MODEL": "",
                                     "ORCHESTRATE_TEXT_CONCURRENCY": "4", "ORCHESTRATE_VISION_CONCURRENCY": "2"}):
            with patch("main.PROGRESS_INTERVAL_SECONDS", 0.01), patch("main.interpret", delayed_interpret):
                with self.assertLogs("main", level="INFO") as logs, self.assertLogs("models", level="WARNING"):
                    run(self.dataset, self.dataset / "marketing_requests.csv",
                        directory / "output.csv", directory, case_ids=("case_37",))
        self.assertTrue(any("cases=0/1" in line and "interpretations=0/1" in line for line in logs.output))
        self.assertTrue(any("Cases processed: 1/1." in line for line in logs.output))

    def test_planner_calls_take_freed_slots_before_evaluator_calls(self):
        import threading
        from models import PrioritySlots, stage_priority
        slots, order, started = PrioritySlots(1), [], []
        release = threading.Event()

        def call(name, priority):
            started.append(name)
            with slots.hold(priority):
                order.append(name)
                if name == "first":
                    release.wait(2)
        first = threading.Thread(target=call, args=("first", 0))
        first.start()
        time.sleep(0.05)
        waiting = [threading.Thread(target=call, args=(name, priority)) for name, priority in
                   (("evaluator-1", 1), ("evaluator-2", 1), ("planner", 0))]
        for thread in waiting:
            thread.start()
            time.sleep(0.02)
        release.set()
        for thread in [first, *waiting]:
            thread.join()
        self.assertEqual(order, ["first", "planner", "evaluator-1", "evaluator-2"])
        self.assertEqual((stage_priority("planner_vision"), stage_priority("evaluator_extraction")), (0, 1))
        with patch.dict(os.environ, {"ORCHESTRATE_STAGE_PRIORITY": "off"}):
            self.assertEqual(stage_priority("evaluator_extraction"), 0)

    def test_rate_limits_lower_concurrency_to_four_then_one(self):
        import io
        from models import PrioritySlots
        slots = PrioritySlots(8, "text")
        # Several 429s from calls started at 8 lower the limit once, to 4; a later one at 4 lowers it to 1.
        self.assertEqual([slots.rate_limited(8) for _ in range(3)], [4, None, None])
        self.assertEqual((slots.rate_limited(4), slots.rate_limited(1), slots.limit), (1, None, 1))
        self.assertEqual(slots.events, [(8, 4), (4, 1)])
        self.assertEqual(PrioritySlots(2, "vision").rate_limited(2), 1)
        # Through the transport: a 429 then success lowers text concurrency once and the call still succeeds.
        body = {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        limited = HTTPError("https://example.invalid", 429, "Too Many Requests", {"Retry-After": "0"}, io.BytesIO())
        ok = Mock()
        ok.__enter__ = Mock(return_value=io.BytesIO(json.dumps(body).encode()))
        ok.__exit__ = Mock(return_value=False)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test-placeholder", "ORCHESTRATE_MODEL": "mock-model",
                                     "ORCHESTRATE_TEXT_CONCURRENCY": "8"}):
            model = Model()
        with patch("models.urlopen", side_effect=[limited, ok]), patch("models.time.sleep"), \
                self.assertLogs("models", level="WARNING") as logs:
            self.assertEqual(model.ask("q"), {})
        self.assertEqual(model.slots.limit, 4)
        self.assertIn("text concurrency lowered from 8 to 4", "\n".join(logs.output))
        from main import concurrency_note
        self.assertEqual(concurrency_note(model), "Concurrency: text 8 -> 4 (lowered after HTTP 429); vision 2\n\n")

    def test_zero_model_concurrency_fails_fast(self):
        with patch.dict(os.environ, {"ORCHESTRATE_TEXT_CONCURRENCY": "0"}):
            with self.assertRaisesRegex(ValueError, "ORCHESTRATE_TEXT_CONCURRENCY must be a positive integer"):
                Model()

    def test_request_selection_modes(self):
        path = self.dataset / "marketing_requests.csv"
        expected_rows = csv_rows(path)
        self.assertEqual(select_requests(path, sample_size=20, selection="sequential"), expected_rows[:20])
        sample = select_requests(path, sample_size=10, seed=42)
        self.assertEqual(sample, select_requests(path, sample_size=10, seed=42))
        self.assertEqual(len({row["case_id"] for row in sample}), 10)
        self.assertNotEqual(sample, expected_rows[:10])
        explicit = select_requests(path, case_ids=("case_526", "case_37"))
        self.assertEqual([row["case_id"] for row in explicit], ["case_526", "case_37"])
        with self.assertRaisesRegex(ValueError, "Unknown case IDs"):
            select_requests(path, case_ids=("case_missing",))
        with self.assertRaisesRegex(ValueError, "Sample size"):
            select_requests(path, sample_size=501)

    def test_cli_sample_does_not_replace_full_run_artifacts(self):
        with tempfile.TemporaryDirectory(dir=self.work) as cwd:
            result = subprocess.run(
                [sys.executable, str(CODE_DIR / "main.py"), "--dataset", str(self.dataset.resolve()),
                 "--sample-size", "10", "--selection", "random", "--seed", "42"],
                cwd=cwd, env={**os.environ, "OPENAI_API_KEY": "", "ORCHESTRATE_MODEL": ""},
                capture_output=True, text=True, check=True,
            )
            root = Path(cwd)
            self.assertFalse((root / "output.csv").exists())
            self.assertFalse((root / "code" / "evaluation").exists())
            output, = (root / "runs").glob("sample-*/output.csv")
            self.assertRegex(output.parent.name, r"^sample-\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}\.\d{6}Z$")
            index = json.loads((root / "runs" / "latest-run.json").read_text())
            self.assertEqual(index["test_type"], "random")
            self.assertEqual(Path(index["output_csv"]), output.resolve())
            self.assertEqual(Path(index["runtime_log"]), output.with_name("model_api_run.log").resolve())
            self.assertEqual(Path(index["error_log"]), output.with_name("model_api_error.log").resolve())
            self.assertIn("Selected 10 cases (random)", result.stdout)
            runtime_log = output.with_name("model_api_run.log").read_text()
            error_log = output.with_name("model_api_error.log").read_text()
            for text in (runtime_log, error_log):
                self.assertIn("Test type: random", text)
                self.assertIn("cases completed=10/10", text)
                self.assertIn("execution success rate=100.0%", text)
                self.assertRegex(text, r"pass=\d+; review=\d+; fail=\d+; pass rate=[\d.]+%")
                self.assertIn("request attempts=0; successful responses=0; response rate=N/A", text)
            expected = select_requests(self.dataset / "marketing_requests.csv", sample_size=10, seed=42)
            self.assertEqual([row["case_id"] for row in csv_rows(output)],
                             [row["case_id"] for row in expected])

    def test_failed_case_is_written_as_fail_and_resumed_without_replanning_others(self):
        directory = self.work / "resume"
        ids = ("case_37", "case_526", "case_41")
        original = Planner.analyze
        calls = []

        def flaky(planner, request, *args, **kwargs):
            calls.append(request["case_id"])
            if request["case_id"] == "case_526":
                raise RuntimeError("simulated case failure")
            return original(planner, request, *args, **kwargs)

        env = {"OPENAI_API_KEY": "", "ORCHESTRATE_MODEL": ""}
        with patch.dict(os.environ, env), patch.object(Planner, "analyze", flaky), \
                self.assertLogs("models", level="WARNING"), self.assertLogs("main", level="INFO") as logs:
            first = run(self.dataset, self.dataset / "marketing_requests.csv", directory / "output.csv",
                        directory, case_ids=ids, batch_size=2, case_retries=1)
        self.assertEqual(first["failed_cases"], ["case_526"])
        self.assertEqual(calls.count("case_526"), 2)
        self.assertTrue(any("Batch 2/2" in line for line in logs.output))
        rows = {row["case_id"]: row for row in csv_rows(directory / "output.csv")}
        self.assertEqual(list(rows), list(ids))
        request = select_requests(self.dataset / "marketing_requests.csv", ("case_526",))[0]
        self.assertEqual(json.loads(rows["case_526"]["allocations_json"]), [])
        self.assertEqual(float(rows["case_526"]["unallocated_budget_usd"]), float(request["budget_usd"]))
        verdicts = {line.split("|")[1].strip(): line.split("|")[2].strip()
                    for line in (directory / "evaluation.md").read_text().splitlines()[4:]}
        self.assertEqual(verdicts["case_526"], "FAIL")
        self.assertEqual(first["verdicts"].get("FAIL"), 1)

        calls.clear()
        with patch.dict(os.environ, env), patch.object(Planner, "analyze", flaky), \
                self.assertLogs("models", level="WARNING"):
            second = run(self.dataset, self.dataset / "marketing_requests.csv", directory / "output.csv",
                         directory, case_ids=ids, case_retries=0)
        self.assertEqual(second["resumed_cases"], 2)
        self.assertEqual(calls, ["case_526"])
        resumed_rows = {row["case_id"]: row for row in csv_rows(directory / "output.csv")}
        for case_id in ("case_37", "case_41"):
            self.assertEqual(resumed_rows[case_id], rows[case_id])

        calls.clear()
        with patch.dict(os.environ, env), patch.object(Planner, "analyze", flaky), \
                self.assertLogs("models", level="WARNING"):
            fresh = run(self.dataset, self.dataset / "marketing_requests.csv", directory / "output.csv",
                        directory, case_ids=ids, case_retries=0, resume=False)
        self.assertEqual(fresh["resumed_cases"], 0)
        self.assertEqual(sorted(calls), sorted(ids))

    def test_definitions_and_test_conditions_are_not_unresolved_rollout_rules(self):
        from evaluation.extraction import classify_unresolved
        brief = self.store.briefs["campaign_03"]
        definition = ("A person clicks the ad, installs the app for the first time within 24 hours, and places their "
                      "first paid in-app order within 48 hours of that install. The order must be fulfilled at a "
                      "participating store.")
        self.assertIn(definition, brief)
        for source_id, text, expected in (
            ("campaign_03", definition, "measurement_definition"),
            ("campaign_03", "The order must be fulfilled at a participating store.", "measurement_definition"),
            ("case_1", "Divide audited bookings from qualified companies by all audited demo bookings. "
                       "This booking audit includes people who later did not attend.", "measurement_definition"),
            ("case_1", "Book at most one complete block at its signed amount. No partial blocks.", "block_booking"),
            ("case_1", "Account note: Recommend a follow-up creative test for ad_46 only if the current cohort "
                       "has a settled count of zero.", "test_condition"),
            # Requirements that still need an interpretation stay unresolved.
            ("case_1", "The audited rate must be at least 82%.", None),
            ("case_1", "Placement approval requires the shipped creative to use Apple Watch close-up.", None),
            ("campaign_03", "Spend only in eligible stores.", None),
            ("case_1", "Recommend a follow-up test for ad_46 only if its settled count is zero, then fund it.", None),
            ("case_1", "Which signed booking supports more retained orders after you check the returns ceiling?",
             "secondary_limit_restatement"),
            ("case_1", "Seattle has two fixed pickup bookings and can reserve only one.", "single_booking"),
            ("case_1", "Keep the returns ceiling at 8%.", None),
            ("case_1", "Compare the two signed reservations with the return ceiling and leave the money open if "
                       "neither has positive value.", None),
            ("case_1", "Reconcile the order count and offer credit under the current return ceiling.", None),
            ("case_1", "Respect the uninstall ceiling.", None),
        ):
            with self.subTest(text=text):
                self.assertEqual(classify_unresolved({"source_id": source_id, "source_text": text}, brief,
                                                     secondary_metric="eligible_fold8_return_rate",
                                                     secondary_operator="<="), expected)

    def test_complete_block_rule_is_checked_against_signed_bookings(self):
        request = select_requests(self.dataset / "marketing_requests.csv", ("case_54",))[0]
        model = Mock(configured=False)
        model.ask.return_value = None
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "blocks.jsonl"))
        row, _ = planner.analyze(request, interpret(model, request))
        # The planner buys the block that projects more whole outcomes, at its complete signed price.
        self.assertEqual(row["allocations_json"], [{"ad_variant_id": "ad_41", "scope": {"scope_id": "scope_336"},
                                                   "allocation_usd": 150.0}])
        forecasts = {m["ad_variant_id"]: m["forecast"]["projected_outcomes"] for m in row["decision_metrics_json"]
                     if m["scope"]["scope_id"] == "scope_336"}
        self.assertEqual(forecasts, {"ad_41": 11, "ad_42": 7})
        self.assertIn("ad_41 in scope_336 $150 -> 11", row["rationale"])
        extraction = extract_case(request, self.store)
        self.assertTrue(any(item["covered_as"] == "block_booking" for item in extraction.covered))
        self.assertEqual(audit(request, row, {}, self.store, extraction)[0], "PASS")
        # ad_41's signed $150 block projects floor(150 * 108 / 1453.08) = 11 outcomes; ad_42's $71 block, 7.
        for ad_id, amount, failure in (
            ("ad_42", 71, "ad_41/scope_336 projects 11 outcomes"),  # complete block, fewer outcomes
            ("ad_41", 100, "instead of its complete $150.0 block"),  # partial block
            ("ad_41", 150, None),
        ):
            changed = deepcopy(row)
            changed["allocations_json"] = [{"ad_variant_id": ad_id, "scope": {"scope_id": "scope_336"},
                                            "allocation_usd": amount}]
            changed["unallocated_budget_usd"] = float(request["budget_usd"]) - amount
            changed["evidence_refs_json"].append({"source_id": "ad-limit_713", "detail": "Signed $150 block."})
            verdict, detail = audit(request, changed, {}, self.store, extraction)
            with self.subTest(ad_id=ad_id, amount=amount):
                if failure:
                    self.assertEqual(verdict, "FAIL", detail)
                    self.assertIn(failure, detail)
                else:
                    self.assertNotIn("block", detail)
                    self.assertNotIn("projects", detail)

    def test_follow_up_test_condition_requires_a_zero_settled_count(self):
        from evaluation.extraction import Extraction
        from evaluation.main import Candidate, check_test_conditions
        from decimal import Decimal
        extraction = Extraction(test_conditions=[{"ad_id": "ad_9", "requires_settled_count": 0,
                                                  "source_id": "case_1", "source_text": "..."}])

        def run(count, proposed_for, ineligible_count=7):
            failures, review = [], []
            candidates = {("scope_1", "ad_9"): Candidate("scope_1", "ad_9", Decimal(100), count=count),
                          # Another region's older cohort is not the current one and is not counted.
                          ("scope_2", "ad_9"): Candidate("scope_2", "ad_9", Decimal(100), count=ineligible_count)}
            row = {"comparisons_json": [{"status": "proposed", "base_ad_variant_id": ad} for ad in proposed_for]}
            check_test_conditions(extraction, candidates, row, failures, review, {"scope_1"})
            return failures, review

        for count, proposed_for, failure, note in (
            (0, ["ad_9"], None, None),
            (4, ["ad_9"], "settled count is 4", None),
            (None, ["ad_9"], "not established at the cutoff", None),  # pending is not zero
            (0, [], None, None),  # "only if" permits the test; declining it is allowed
            (None, [], None, None),
            (None, ["ad_10"], "a test was proposed for ad_10 instead", None),  # funded ad must not stand in
            (0, ["ad_9", "ad_10"], None, "a test was proposed for ad_10 instead"),
            (4, [" AD_9 "], "settled count is 4", None),  # case and spacing do not hide the named ad
            (4, [None], "name no readable base ad", None),  # missing, blank or non-string base ads
            (4, [""], "name no readable base ad", None),
            (4, [9], "name no readable base ad", None),
            (4, [["ad_9"]], "name no readable base ad", None),  # unhashable would have raised before
            (0, [None], None, "name no readable base ad"),
            (0, [None, "ad_10"], None, "a test was proposed for ad_10 instead"),
        ):
            failures, review = run(count, proposed_for)
            with self.subTest(count=count, proposed_for=proposed_for):
                self.assertEqual(len(failures), int(failure is not None), failures)
                if failure:
                    self.assertIn(failure, failures[0])
                self.assertEqual(len(review), int(note is not None) + (proposed_for == [None, "ad_10"]), review)
                if note:
                    self.assertIn(note, review[0])
        # Malformed rows and conditions go to review instead of raising.
        for comparisons, condition in (("oops", None), ([None, "x", {"status": "proposed"}], None),
                                       ([], {"ad_id": None, "requires_settled_count": 0})):
            failures, review = [], []
            broken = Extraction(test_conditions=[condition or extraction.test_conditions[0]])
            candidates = {("scope_1", "ad_9"): Candidate("scope_1", "ad_9", Decimal(100), count=4)}
            check_test_conditions(broken, candidates, {"comparisons_json": comparisons}, failures, review, {"scope_1"})
            with self.subTest(comparisons=comparisons, condition=condition):
                self.assertTrue(failures or review)

    def test_conditional_follow_up_test_is_proposed_only_when_the_condition_holds(self):
        met = ("case_55", "case_109", "case_119", "case_124", "case_168", "case_172", "case_281", "case_482",
               "case_571", "case_578")
        pending = ("case_83", "case_210", "case_232", "case_235", "case_260", "case_263", "case_366", "case_406",
                   "case_432", "case_525")
        for case_id in met + pending:
            request, row, trace = self.plan_offline(case_id)
            ad_id = re.search(r"test for (ad_\d+) only if", request["question"])[1]
            tests = row["comparisons_json"]
            with self.subTest(case_id=case_id):
                self.assertEqual([(c["status"], c["base_ad_variant_id"]) for c in tests],
                                 [("proposed" if case_id in met else "not_proposed", ad_id)])
                if case_id in pending:
                    self.assertIn("not established", tests[0]["reason"])
                self.assertEqual(audit(request, row, trace, self.store, extract_case(request, self.store))[0],
                                 "PASS")
        # case_55: the eligible Northeast cohort settled at zero (outcome-report_1661); the ineligible West Coast
        # cohort's 10 outcomes do not count. case_83: the zero is reported only after the cutoff.
        request, row, trace = self.plan_offline("case_55")
        self.assertEqual(row["comparisons_json"][0]["condition"]["source_ids"], ["outcome-report_1661"])
        extraction = extract_case(request, self.store)
        substitute = deepcopy(row)
        substitute["comparisons_json"][0]["base_ad_variant_id"] = "ad_47"
        verdict, detail = audit(request, substitute, trace, self.store, extraction)
        self.assertEqual(verdict, "REVIEW")
        self.assertIn("proposed for ad_47 instead", detail)
        declined = deepcopy(row)
        declined["comparisons_json"] = []
        self.assertNotIn("follow-up test", audit(request, declined, trace, self.store, extraction)[1])
        request, row, trace = self.plan_offline("case_83")
        extraction = extract_case(request, self.store)
        for ad_id, message in (("ad_75", "not established at the cutoff"), ("ad_76", "proposed for ad_76 instead")):
            changed = deepcopy(row)
            changed["comparisons_json"] = [{"status": "proposed", "comparison_id": None, "base_ad_variant_id": ad_id,
                                            "scope": {"scope_id": "scope_356"}, "source_ids": [request["case_id"]]}]
            verdict, detail = audit(request, changed, trace, self.store, extraction)
            with self.subTest(proposed_for=ad_id):
                self.assertEqual(verdict, "FAIL", detail)
                self.assertIn(message, detail)

    def test_usage_report_names_provider_and_pricing_basis(self):
        from types import SimpleNamespace
        from main import provider_name, usage_report
        self.assertEqual(provider_name("https://api.openai.com/v1"), "OpenAI")
        self.assertEqual(provider_name("https://gateway.internal.example/v1"),
                         "OpenAI-compatible endpoint (custom host)")
        model = SimpleNamespace(usage=[{"prompt_tokens": 1_000_000, "completion_tokens": 100_000}, {}],
                                errors=[], missing_settings=(), disabled=None, configured=True,
                                name="model-x", url="https://api.openai.com/v1")
        path = self.work / "usage_report.md"
        with patch.dict(os.environ, {"ORCHESTRATE_INPUT_USD_PER_MILLION": "2",
                                     "ORCHESTRATE_OUTPUT_USD_PER_MILLION": "10"}):
            usage_report(path, model, 4)
        text = path.read_text()
        for expected in ("Provider: OpenAI", "Model: model-x", "Completed model calls: 2",
                         "Pricing basis: $2 per million input tokens; $10 per million output tokens.",
                         "Estimated cost: $3.000000 ($0.750000 per request)"):
            self.assertIn(expected, text)
        self.assertNotIn("api.openai.com", text)
        with patch.dict(os.environ, {"ORCHESTRATE_INPUT_USD_PER_MILLION": "two"}):
            with self.assertRaisesRegex(ValueError, "USD per million tokens"):
                run(self.dataset, self.dataset / "marketing_requests.csv", self.work / "bad-price" / "o.csv",
                    self.work / "bad-price", case_ids=("case_37",))

    def test_checkpoint_skips_torn_lines_and_other_contexts(self):
        from checkpoint import Checkpoint
        path = self.work / "checkpoint-unit" / "cases.jsonl"
        request = {"case_id": "case_1", "question": "q"}
        Checkpoint(path, {"code": "old"}).append(request, {"value": "old"})
        with path.open("a", encoding="utf-8") as file:
            file.write('{"case_id": "case_1", "torn')
        current = Checkpoint(path, {"code": "new"})
        self.assertEqual(current.load([request]), {})
        current.append(request, {"value": "new"})
        self.assertEqual(current.load([request]), {"case_1": {"value": "new"}})
        self.assertEqual(current.load([{**request, "question": "changed"}]), {})

    def test_chunked_table_reads_match_whole_table_indexes(self):
        small = Evidence(self.dataset, chunk_rows=7)
        self.assertEqual(small.version, self.store.version)
        for name in ("scopes", "scope_by_id", "ads", "deliveries", "delivery", "outcomes", "secondary",
                     "limits", "segments", "arms", "comparisons", "briefs"):
            self.assertEqual(dict(getattr(small, name)), dict(getattr(self.store, name)), name)

    def plan_offline(self, case_id):
        """Plan one case with the rule fallback (no model), returning request, row and trace."""
        request = select_requests(self.dataset / "marketing_requests.csv", (case_id,))[0]
        model = Mock(configured=False)
        model.ask.return_value = None
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / f"{case_id}.jsonl"))
        row, trace = planner.analyze(request, interpret(model, request))
        return request, row, trace

    def test_semantic_extraction_is_asked_once_per_identical_request(self):
        import threading
        from evaluation.extraction import SemanticCache
        cache, calls, release = SemanticCache(), [], threading.Event()

        def ask():
            calls.append(1)
            release.wait(2)
            return {"rules": [], "unresolved": []}
        answers = []
        threads = [threading.Thread(target=lambda: answers.append(cache.get({"question": "q"}, ask))) for _ in range(5)]
        for thread in threads:
            thread.start()
        time.sleep(0.05)
        release.set()
        for thread in threads:
            thread.join()
        self.assertEqual((len(calls), cache.calls, cache.hits), (1, 1, 4))  # concurrent callers wait for one call
        answers[0]["rules"].append("changed")
        self.assertEqual(answers[1]["rules"], [])  # each caller gets its own copy
        cache.get({"question": "other"}, ask)
        self.assertEqual(len(calls), 2)  # a different payload is a different request
        # A failed call is shared with the callers already waiting for it, so they do not retry one by one; a
        # later caller starts one new shared attempt, and after two failed attempts the payload is not asked again.
        failing, attempts, release = SemanticCache(), [], threading.Event()

        def fail():
            attempts.append(1)
            release.wait(2)
            return None
        answers = []
        threads = [threading.Thread(target=lambda: answers.append(failing.get({"question": "q"}, fail)))
                   for _ in range(4)]
        for thread in threads:
            thread.start()
        time.sleep(0.05)
        release.set()
        for thread in threads:
            thread.join()
        self.assertEqual((answers, len(attempts), failing.shared_failures), ([None] * 4, 1, 3))
        self.assertIsNone(failing.get({"question": "q"}, fail))  # the second and last shared attempt
        self.assertIsNone(failing.get({"question": "q"}, lambda: {"rules": [1]}))
        self.assertEqual((len(attempts), failing.exhausted), (2, 1))
        # Clearing the cache also forgets the failed attempts, so an exhausted payload is asked again.
        failing.cache.clear()
        self.assertEqual(failing.get({"question": "q"}, lambda: {"rules": [2]}), {"rules": [2]})
        recovering = SemanticCache()
        self.assertIsNone(recovering.get({"question": "q"}, lambda: None))
        self.assertEqual(recovering.get({"question": "q"}, lambda: {"rules": [1]}), {"rules": [1]})
        # Two cases of one request group send the same payload: the evaluator asks once.
        model = Mock(configured=True)
        model.ask.return_value = {"rules": [], "unresolved": []}
        model.thread_usage.return_value = {}
        first, second = select_requests(self.dataset / "marketing_requests.csv", ("case_100", "case_195"))
        shared = SemanticCache()
        extract_case(first, self.store, model, shared)
        extract_case(second, self.store, model, shared)
        self.assertEqual(model.ask.call_count, 1)

    def test_pipelined_evaluation_audits_each_case_when_it_is_submitted(self):
        from evaluation.main import Evaluation
        requests = select_requests(self.dataset / "marketing_requests.csv", ("case_36", "case_43"))
        planned = [self.plan_offline(request["case_id"])[1:] for request in requests]
        evaluation = Evaluation(self.dataset)
        for request in requests:
            evaluation.prefetch(request)
        early = evaluation.submit(requests[0], *planned[0])
        self.assertEqual(early.result(timeout=30)[0], "PASS")  # audited before the second case is even submitted
        evaluation.submit(requests[1], *planned[1])
        path = self.work / "pipelined.md"
        totals = evaluation.finish(path, requests)
        standalone = report(self.work / "single-pass.md", requests, [p[0] for p in planned], [p[1] for p in planned],
                            self.dataset)
        self.assertEqual(totals, standalone)
        self.assertEqual(path.read_text(), (self.work / "single-pass.md").read_text())

    def test_id_restrictions_must_name_real_ids(self):
        from constraints import canonical_constraint
        # case_433: the model read "US general-guide rollout" as an allow-list of scope "general-guide", which
        # blocked every placement. A description is not an id, so the restriction is dropped.
        invented = {"kind": "allocation_restriction", "source_text": "US general-guide rollout",
                    "dimension": "scope_id", "mode": "allow", "values": ["general-guide"]}
        self.assertIsNone(canonical_constraint(invented))
        self.assertIsNone(canonical_constraint({**invented, "dimension": "ad_id", "values": ["general"]}))
        real = {"kind": "allocation_restriction", "source_text": "Do not fund scope_12 or ad_7.",
                "dimension": "scope_id", "mode": "exclude", "values": ["scope_12"]}
        self.assertEqual(canonical_constraint(real)["values"], ["scope_12"])
        self.assertEqual(canonical_constraint({**real, "dimension": "ad_id", "values": ["ad_7"]})["values"], ["ad_7"])
        country = {**invented, "dimension": "country", "values": ["US"]}
        self.assertEqual(canonical_constraint(country)["values"], ["US"])

    def test_case_433_invented_scope_restriction_no_longer_blocks_the_rollout(self):
        # Full run 73df42a: the interpretation model answered case_433 with an allow-list of scope "general-guide".
        # Every placement was blocked, the $140 budget was held, and the evaluator failed the hold. Replay that
        # exact answer: the invented restriction is dropped and ad_24 is funded up to its cap.
        request = select_requests(self.dataset / "marketing_requests.csv", ("case_433",))[0]
        answer = {"test": True, "creative": True, "constraints": [
            {"kind": "allocation_restriction", "source_text": "US general-guide rollout", "dimension": "country",
             "mode": "allow", "values": ["US"], "source": "question"},
            {"kind": "allocation_restriction", "source_text": "US general-guide rollout", "dimension": "scope_id",
             "mode": "allow", "values": ["general-guide"], "source": "question"}]}
        model = Mock(configured=True, url="https://example.invalid/v1")
        model.name = "regression-433"
        model.ask.side_effect = lambda prompt, pictures=(), stage=None: (
            deepcopy(answer) if stage == "planner_interpretation" else None)
        intent = interpret(model, request)
        self.assertEqual([(c["dimension"], c["values"]) for c in intent["constraints"]
                          if c["kind"] == "allocation_restriction"], [("country", ["US"])])
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "case_433-regression.jsonl"))
        row, trace = planner.analyze(request, intent)
        self.assertEqual([(a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"])
                          for a in row["allocations_json"]], [("ad_24", "scope_253", 110.0)])
        self.assertNotIn("ALLOCATION_RESTRICTION", json.dumps([c["reasons"] for c in trace["candidate_checks"]
                                                                if c["scope_id"] == "scope_253"]))
        verdict, note = audit(request, row, trace, self.store, extract_case(request, self.store))
        self.assertNotEqual(verdict, "FAIL", note)
        self.assertNotIn("Unsupported full budget hold", note)

    def test_region_names_match_without_a_leading_article_or_country(self):
        from constraints import restriction_matches
        from evaluation.main import named_by
        for match in (restriction_matches, named_by):
            with self.subTest(match=match.__name__):
                self.assertTrue(match("region", "Northeast", ["US Northeast", "Midwest"]))   # case_100
                self.assertTrue(match("region", "West Midlands", ["Greater London", "the West Midlands"]))  # case_430
                self.assertTrue(match("region", "US Pacific", ["US Pacific"]))  # a dataset name with a qualifier
                self.assertTrue(match("region", "Pacific", ["US Pacific"]))
                self.assertFalse(match("region", "Midwest", ["US Northeast"]))
                self.assertFalse(match("region", "US Eastern", ["US"]))  # a bare country names no region
                self.assertFalse(match("audience", "Northeast", ["US Northeast"]))  # regions only

    def test_test_and_credit_asks_are_answered_or_reviewed(self):
        # case_71 asks how to test the next edit, but no placement is fundable: the test is declined with a reason.
        request, row, trace = self.plan_offline("case_71")
        self.assertEqual(row["allocations_json"], [])
        declined = [c for c in row["comparisons_json"] if c["status"] == "not_proposed"]
        self.assertEqual(len(declined), 1)
        self.assertIn("no rollout-ready creative to serve as the test control", declined[0]["reason"])
        extraction = extract_case(request, self.store)
        _, note = audit(request, row, trace, self.store, extraction)
        self.assertNotIn("none is proposed or declined", note)
        silent = {**row, "comparisons_json": [c for c in row["comparisons_json"] if c["status"] != "not_proposed"]}
        verdict, note = audit(request, silent, trace, self.store, extraction)
        self.assertNotEqual(verdict, "PASS")
        self.assertIn("none is proposed or declined with a reason", note)
        # case_37: the deck credits one creative and no completed comparison exists by the cutoff.
        request, row, trace = self.plan_offline("case_37")
        self.assertIn("Credit claim: no completed A/B comparison by", row["rationale"])
        extraction = extract_case(request, self.store)
        verdict, _ = audit(request, row, trace, self.store, extraction)
        self.assertEqual(verdict, "PASS")
        bare = {**row, "rationale": row["rationale"].split(" Credit claim:")[0]}
        verdict, note = audit(request, bare, trace, self.store, extraction)
        self.assertEqual(verdict, "REVIEW")
        self.assertIn("claim crediting one creative is not assessed", note)
        # case_77's comparison changed two elements: the assessment says so, and a rationale that credits one of
        # them is held to the comparison's design.
        request, row, trace = self.plan_offline("case_77")
        self.assertIn("ab-test_77 changed CTA and opening caption together and cannot isolate one of them",
                      row["rationale"])
        extraction = extract_case(request, self.store)
        self.assertEqual(audit(request, row, trace, self.store, extraction)[0], "PASS")
        overclaim = {**row, "rationale": row["rationale"] + " ab-test_77 isolates the opening caption change."}
        verdict, note = audit(request, overclaim, trace, self.store, extraction)
        self.assertEqual(verdict, "FAIL")
        self.assertIn("single-element causal attribution is unsupported", note)

    def test_each_ask_is_answered_by_the_output_it_calls_for(self):
        from evaluation.asks import check_answered_asks
        from evaluation.main import named_by

        def flags(request, row):
            failures, review = [], []
            check_answered_asks(request, row, self.store, list(peer_extracts(self.store, request)), named_by,
                                False, failures, review)
            return failures, review

        def with_test(row, **change):
            comparisons = [{**c, **change} if c["status"] == "proposed" else c for c in row["comparisons_json"]]
            return {**row, "comparisons_json": comparisons}

        # case_68 funds ad_92 and proposes one caption test on it.
        request, row, _ = self.plan_offline("case_68")
        asked = {**request, "question": request["question"] + " Propose one follow-up A/B test on the rollout-ready "
                 "creative. Keep the currently approved cue, audience, placement, offer, destination, and CTA fixed "
                 "wherever they are not the single proposed change."}
        self.assertEqual(flags(asked, row), ([], []))
        failures, _ = flags(asked, with_test(row, base_ad_variant_id="ad_93"))
        self.assertIn("uses ad_93, which receives no rollout spend", failures[0])
        failures, _ = flags(asked, with_test(row, varied=["opening caption wording", "background colour"]))
        self.assertIn("asks for a single change, but the proposed test varies 2 elements", failures[0])
        test = next(c for c in row["comparisons_json"] if c["status"] == "proposed")
        _, review = flags(asked, with_test(row, held_fixed=[h for h in test["held_fixed"] if h != "CTA"]))
        self.assertIn("does not state that CTA stay fixed", review[0])
        # case_91: a text-only test in a US Eastern slot.
        request, row, _ = self.plan_offline("case_91")
        self.assertEqual(flags(request, row), ([], []))
        failures, _ = flags(request, with_test(row, scope={"scope_id": "scope_314"}))
        self.assertIn("test slot in US Eastern, but the proposed test uses US Pacific", failures[0])
        failures, _ = flags(request, with_test(row, varied=["background image"]))
        self.assertIn("asks for a text-only test", failures[0])
        # "Dallas" names the Dallas–Fort Worth market.
        request, row, _ = self.plan_offline("case_233")
        self.assertEqual(flags(request, row)[0], [])
        # case_275: a brief for one new still-image ad.
        request, row, _ = self.plan_offline("case_275")
        self.assertEqual(flags(request, row), ([], []))
        recs = [{**r, "brief": {**r["brief"], "format": "video"}} if "brief" in r else r
                for r in row["creative_recommendations_json"]]
        failures, _ = flags(request, {**row, "creative_recommendations_json": recs})
        self.assertIn("asks for a new still image, but the brief's format is 'video'", failures[0])
        _, review = flags(request, {**row, "creative_recommendations_json": [r for r in recs if "brief" not in r]})
        self.assertIn("asks for a new-creative brief, but none is published", review[0])
        # case_188: what should stay must come from the current signed record.
        request, row, _ = self.plan_offline("case_188")
        self.assertEqual(flags(request, row), ([], []))
        recs = [{**r, "brief": {**r["brief"], "must_keep": ["Keep the blue background."]}}
                for r in row["creative_recommendations_json"]]
        failures, _ = flags(request, {**row, "creative_recommendations_json": recs})
        self.assertIn("must-keep terms are not in a current signed record", failures[0])
        # case_46 names a past client delivery as its reference extract; it is judged as a benchmark.
        request, row, _ = self.plan_offline("case_46")
        self.assertIn("delivery_1963 is unsuitable as a performance benchmark: it ran in scope_1081", row["rationale"])
        self.assertEqual(flags(request, row), ([], []))
        failures, _ = flags(request, {**row, "rationale": row["rationale"].replace(
            "delivery_1963 is unsuitable", "delivery_1963 is compatible")})
        self.assertIn("delivery_1963 is called a compatible benchmark", failures[0])
        _, review = flags(request, {**row, "rationale": row["rationale"].split(" delivery_1963 is")[0]})
        self.assertIn("whether delivery_1963 is a usable benchmark", review[0])
        # case_68: the peer idea quotes the peer's own copy.
        request, row, _ = self.plan_offline("case_68")
        recs = [{**r, "reference": "“Buy two, get one free.”"} if r.get("source_id") == "ad_95" else r
                for r in row["creative_recommendations_json"]]
        failures, _ = flags(request, {**row, "creative_recommendations_json": recs})
        self.assertIn("peer detail quoted for the idea is not in the peer's catalog copy", failures[0])
        _, review = flags(request, {**row, "creative_recommendations_json": [
            r for r in recs if r.get("source_id") != "ad_95"]})
        self.assertIn("no recommendation cites the peer", review[0])

    def test_disagreeing_creative_judgements_are_reviewed_not_failed(self):
        from evaluation.creative_check import planner_judgement
        request, row, trace = self.plan_offline("case_388")
        extraction = extract_case(request, self.store)
        key = "scope_1273|ad_216"
        self.assertIn("ad_216", json.dumps(trace["candidate_checks"]))
        # The evaluator's own pass, with nothing to contradict it, makes the hold unsupported.
        extraction.creative_verdicts = {key: {"status": "passes", "quotes": [], "reason": "English body copy."}}
        verdict, note = audit(request, row, trace, self.store, extraction)
        self.assertEqual(verdict, "FAIL")
        self.assertIn("Unsupported full budget hold: ad_216", note)
        # Two independent model readings that disagree are a question for a reviewer.
        extraction.creative_verdicts = {key: {"status": "disputed", "own_status": "passes", "planner_status": "fails",
                                              "quotes": [], "reason": "English body copy."}}
        verdict, note = audit(request, row, trace, self.store, extraction)
        self.assertEqual(verdict, "REVIEW")
        self.assertIn("independent creative judgements disagree (evaluator passes, planner fails)", note)
        # Only a model judgement the planner published counts as a reading; a rule result does not.
        checks = [{"scope_id": "scope_1273", "ad_id": "ad_216",
                   "creative_approval": {"status": "fails", "method": "model judgement of recorded observations"}}]
        self.assertEqual(planner_judgement({"candidate_checks": checks}, "scope_1273", "ad_216"), "fails")
        checks[0]["creative_approval"]["method"] = "rule"
        self.assertIsNone(planner_judgement({"candidate_checks": checks}, "scope_1273", "ad_216"))

    def test_signed_test_quote_prices_both_arms_and_dates_the_result(self):
        # ad-limit_13: $22 per arm + $6 setup; 15 per arm at 18 a day from January 28, then two review days.
        _, row, _ = self.plan_offline("case_88")
        test, = row["comparisons_json"]
        self.assertEqual((test["estimated_cost_usd"], test["available_for_test_usd"]), (50.0, 17.0))
        self.assertEqual((test["fits_budget"], test["fits_deadline"], test["feasible"]), (False, True, False))
        self.assertEqual(test["timing"]["result_date"], "2026-01-31")
        self.assertEqual(test["timing"]["test_result_deadline"], "2026-01-31")  # "January 31 result deadline"
        self.assertEqual(test["needed_to_run"], {"signed": ["$33.0 more test budget"]})
        self.assertIn("ad-limit_13", test["source_ids"])
        # ad-limit_25: talent clearance starts December 11, so the result (December 14) misses the December 13 review.
        _, row, _ = self.plan_offline("case_426")
        test, = row["comparisons_json"]
        self.assertEqual((test["estimated_cost_usd"], test["fits_budget"], test["fits_deadline"]), (46.0, True, False))
        self.assertEqual(test["timing"]["result_date"], "2026-12-14")

    def test_largest_feasible_signed_slot_is_chosen_and_checked_by_the_evaluator(self):
        # Standard: 24 per arm at 12 a day ends February 26, after the February 25 readout.
        # Accelerated: 16 per arm in one day, 17 available, $22: the only feasible slot for $30.
        request, row, trace = self.plan_offline("case_433")
        test, = row["comparisons_json"]
        slots = {slot["name"]: slot for slot in test["signed_quote"]["slots"]}
        self.assertEqual({name: (slot["result_date"], slot["feasible"]) for name, slot in slots.items()},
                         {"standard": ("2026-02-26", False), "accelerated": ("2026-02-25", True)})
        self.assertEqual((test["signed_quote"]["selected_slot"], test["estimated_cost_usd"]), ("accelerated", 22.0))
        extraction = extract_case(request, self.store)
        self.assertEqual(audit(request, row, trace, self.store, extraction)[0], "PASS")

        def mutated(change):
            changed = deepcopy(row)
            change(changed["comparisons_json"][0])
            return audit(request, changed, trace, self.store, extraction)

        def pick_standard(test):
            test["signed_quote"]["selected_slot"] = "standard"

        def cheaper(test):
            test["signed_quote"]["slots"][1]["total_usd"] = 12.0
            test["signed_quote"]["slots"][1]["cost_usd"] = 12.0

        def superseded(test):
            test["signed_quote"]["source_id"] = "ad-limit_697"

        def late_deadline(test):
            test["timing"]["test_result_deadline"] = "2026-02-27"

        for change, message in ((pick_standard, "should select accelerated"), (cheaper, "is misread"),
                                (superseded, "not the current signed limit record"),
                                (late_deadline, "is not in the request")):
            verdict, detail = mutated(change)
            with self.subTest(change=change.__name__):
                self.assertEqual(verdict, "FAIL", detail)
                self.assertIn(message, detail)
        # Same quote with 13 approved users per arm: no slot fits, and the plan says what would make one fit.
        _, row, _ = self.plan_offline("case_459")
        test, = row["comparisons_json"]
        self.assertFalse(test["feasible"])
        self.assertEqual(test["needed_to_run"]["accelerated"], ["3 more eligible recipients per arm"])

    def test_request_intent_rules_for_tests_and_creative(self):
        model = Mock(configured=False)
        model.ask.return_value = None
        expected = {"case_426": (True, None),   # "have a result by that review"
                    "case_85": (False, None),   # reviews a finished A/B report
                    "case_275": (False, True),  # "test drive" is the outcome, not an experiment
                    "case_188": (None, True)}   # "if design creates a new still"
        for case_id, (test, creative) in expected.items():
            request = select_requests(self.dataset / "marketing_requests.csv", (case_id,))[0]
            intent = interpret(model, request)
            with self.subTest(case_id=case_id):
                if test is not None:
                    self.assertEqual(intent["test"], test)
                if creative is not None:
                    self.assertEqual(intent["creative"], creative)

    def test_named_peer_brand_is_retrieved_for_a_creative_brief(self):
        from agent import NEW_BRIEF
        from planning_context import peer_extracts
        request, row, _ = self.plan_offline("case_275")
        self.assertEqual([(d["delivery_id"], d["ad_id"]) for d in peer_extracts(self.store, request)],
                         [("delivery_730", "ad_77"), ("delivery_2211", "ad_78")])
        peers = [c["source_id"] for c in row["creative_recommendations_json"] if c["element"] == "peer copy and CTA"]
        self.assertEqual(peers, ["ad_77", "ad_78"])
        brief, = [c for c in row["creative_recommendations_json"] if c["element"] == "new creative brief"]
        # Without a model the brief keeps exact catalog facts and leaves the scene to be written.
        self.assertEqual((brief["brief_status"], brief["brief"]["format"], brief["brief"]["scene"]),
                         ("catalog_facts_only", "still image", None))
        # Only explicit requests for a new creative ask for a brief.
        briefs = [r["case_id"] for r in csv_rows(self.dataset / "marketing_requests.csv")
                  if NEW_BRIEF.search(r["question"])]
        self.assertEqual(sorted(briefs), ["case_188", "case_275"])

    def test_brief_keeps_signed_conditions_and_unfunded_creative_stays_copy_only(self):
        _, row, _ = self.plan_offline("case_188")
        brief, = row["creative_recommendations_json"]
        self.assertIn("ad-limit_665", brief["source_ids"])
        self.assertIn("keep the visible camera cutout", brief["brief"]["must_keep"][0])
        self.assertIn("ad-limit_665", {ref["source_id"] for ref in row["evidence_refs_json"]})
        # No allocation and no verified visual: recommend from exact copy, mark the visual unverified, spend nothing.
        _, row, _ = self.plan_offline("case_216")
        recommendation, = row["creative_recommendations_json"]
        self.assertEqual((recommendation["ad_variant_id"], recommendation["element"], recommendation["funded"],
                          recommendation["visual_status"]), ("ad_195", "copy", False, "unverified"))
        self.assertTrue(recommendation["proposed_change"].startswith("Hold this creative"))

    def test_copy_language_is_checked_against_the_audience_setting(self):
        from language import copy_language, matches
        self.assertEqual(copy_language("ఫ్లిప్‌కార్ట్‌లో కొత్తవారా? యాప్‌లో మొదటి ఆర్డర్ ఆఫర్ చూసి"), (("te",), "Telugu"))
        self.assertEqual(copy_language("Check the first-order offer in the app and shop the styles")[1], "English")
        self.assertEqual(copy_language("नया ऑर्डर आज ही करें")[1], "Hindi or Marathi")
        self.assertIs(matches(("te",), "en-IN"), False)
        self.assertIs(matches(("en",), "en-IN"), True)
        self.assertIsNone(matches(None, "en-IN"))
        _, row, _ = self.plan_offline("case_388")
        finding = row["comparisons_json"][0]["finding"]
        self.assertIn("arm_01 copy is Telugu and does not match the audience language setting en-IN", finding)
        self.assertIn("arm_02 copy is English and matches the audience language setting en-IN", finding)
        self.assertIn("change of copy language, not of audience language", finding)

    def test_creative_judgement_counts_only_grounded_quotes(self):
        from evaluation.creative_check import judge
        observations = [{"status": "verified", "detail": "A hand holds the dark-red case; the camera cutout is visible.",
                         "visible_text": ["Stack Leatherette"]}]
        ad = {"ad_copy": "Find the Stack Leatherette case.", "cta": "Shop Now"}
        requirement = ["Show a real hand holding the dark-red case and keep the visible camera cutout."]
        for answer, status in (
            ({"status": "passes", "quotes": ["the camera cutout is visible"], "reason": "Shown."}, "passes"),
            ({"status": "passes", "quotes": ["a hand holds the case in red"], "reason": "Invented."}, "unverified"),
            ({"status": "fails", "quotes": [], "reason": "No quote."}, "unverified"),
            ({"status": "maybe"}, "unverified"),
        ):
            model = Mock(configured=True)
            model.ask.return_value = answer
            with self.subTest(answer=answer):
                self.assertEqual(judge(model, requirement, observations, ad)["status"], status)
        # The planner's own judgement applies the same grounding rule to its quoted evidence.
        model = Mock(configured=True)
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "judge.jsonl"))
        model.ask.return_value = {"status": "passes", "evidence": ["camera cutout is visible"], "reason": "Shown."}
        self.assertEqual(planner.judge_requirements(requirement, observations, ad)["status"], "passes")
        model.ask.return_value = {"status": "passes", "evidence": ["hand holds a blue case"], "reason": "Invented."}
        planner.response_cache = ResponseCache()  # a new answer to the same prompt
        self.assertEqual(planner.judge_requirements(requirement, observations, ad)["status"], "unverified")
        self.assertIsNone(Planner(self.store, self.dataset, Mock(configured=False), NodeTrace(
            self.work / "judge-offline.jsonl")).judge_requirements(requirement, observations, ad))

    def test_candidate_without_settled_evidence_is_not_an_unsupported_hold(self):
        from evaluation.main import Candidate
        from decimal import Decimal
        gap = Candidate("scope_1", "ad_1", Decimal(50), unknown=["missing settled outcome report"])
        known = Candidate("scope_1", "ad_2", Decimal(50), unknown=["projected count rounds to zero"])
        self.assertTrue(gap.lacks_evidence)
        self.assertFalse(known.lacks_evidence)

    def test_checkpoint_keys_cover_imported_code_briefs_and_media(self):
        import ast
        import shutil
        from checkpoint import EXTRACTION_FILES, PLANNER_FILES

        def closure(*entries):
            seen, todo = set(), list(entries)
            while todo:
                name = todo.pop()
                if name in seen or not (CODE_DIR / name).is_file():
                    continue
                seen.add(name)
                for node in ast.walk(ast.parse((CODE_DIR / name).read_text())):
                    modules = [node.module] if isinstance(node, ast.ImportFrom) and node.module else \
                        [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
                    todo.extend(module.replace(".", "/") + ".py" for module in modules)
            return seen

        self.assertLessEqual(closure("agent.py", "models.py"), set(PLANNER_FILES))
        self.assertLessEqual(closure("evaluation/extraction.py", "evaluation/creative_check.py"),
                             set(EXTRACTION_FILES))
        # The dataset version covers the campaign briefs and media bytes, not only the tables.
        copy = self.work / "dataset-copy"
        copy.mkdir()
        for item in self.dataset.iterdir():
            if item.suffix == ".sqlite":
                (copy / item.name).symlink_to(item)
        shutil.copytree(self.dataset / "campaign_briefs", copy / "campaign_briefs")
        shutil.copytree(self.dataset / "media", copy / "media")
        base = Evidence(copy).version
        self.assertEqual(base, self.store.version)
        brief = sorted((copy / "campaign_briefs").glob("*.md"))[0]
        brief.write_text(brief.read_text() + "\nNew business note.\n")
        edited_brief = Evidence(copy).version
        media = sorted(p for p in (copy / "media").rglob("*") if p.is_file())[0]
        media.write_bytes(media.read_bytes() + b"\0")
        self.assertEqual(len({base, edited_brief, Evidence(copy).version}), 3)

    def test_usage_report_adds_reused_results_from_an_earlier_run(self):
        import io
        from main import reused_usage, usage_report
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test-placeholder", "ORCHESTRATE_MODEL": "mock-model",
                                     "OPENAI_BASE_URL": "https://api.openai.com/v1",
                                     "ORCHESTRATE_INPUT_USD_PER_MILLION": "2",
                                     "ORCHESTRATE_OUTPUT_USD_PER_MILLION": "10"}):
            model = Model()
            body = {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
            with patch("models.urlopen") as transport:
                transport.return_value.__enter__.return_value = io.BytesIO(json.dumps(body).encode())
                model.reset_thread_usage()
                model.ask("Count me")
            self.assertEqual(model.thread_usage(), {"calls": 1, "input_tokens": 100, "output_tokens": 10})
            shared = {"id": "interp-1", "calls": 1, "input_tokens": 1000, "output_tokens": 100}
            traces = [{"case_id": "case_a", "model_usage": {"plan": {"calls": 2, "input_tokens": 2000,
                                                                       "output_tokens": 200}, "interpretation": shared}},
                      {"case_id": "case_b", "model_usage": {"plan": {"calls": 1, "input_tokens": 500,
                                                                       "output_tokens": 50}, "interpretation": shared}},
                      {"case_id": "case_c"},  # reused, saved before usage was recorded
                      {"case_id": "case_d", "model_usage": {"plan": {"calls": 9, "input_tokens": 9,
                                                                       "output_tokens": 9}}}]  # planned now
            extraction = {"calls": 1, "input_tokens": 300, "output_tokens": 30, "results": 2, "unrecorded": 0}
            reused = reused_usage({"case_a": {}, "case_b": {}, "case_c": {}}, traces, extraction)
            # The shared interpretation is counted once; case_d is in this process's own usage.
            self.assertEqual(reused, {"calls": 5, "input_tokens": 3800, "output_tokens": 380,
                                      "results": 5, "unrecorded": 1})
            path = self.work / "usage-resumed.md"
            usage_report(path, model, 4, reused)
        text = path.read_text()
        self.assertIn("Completed model calls: 6", text)
        self.assertIn("Input tokens: 3900", text)
        self.assertIn("Output tokens: 390", text)
        self.assertIn("- This process: 1 calls, 100 input + 10 output tokens, $0.000300", text)
        self.assertIn("- Reused from checkpoint (5 results): 5 calls, 3800 input + 380 output tokens, $0.011400", text)
        self.assertIn("1 reused result(s) were saved before usage was recorded", text)
        self.assertIn("Estimated cost: $0.011700 ($0.002925 per request)", text)
        self.assertIn("They exclude work that produced no reused result", text)

    def test_vision_calls_wait_longer_with_more_pictures(self):
        import io
        from models import PICTURE_TIMEOUT, TEXT_TIMEOUT
        body = {"choices": [{"message": {"content": "{}"}}], "usage": {}}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test-placeholder", "ORCHESTRATE_MODEL": "mock-model"}):
            model = Model()
            for pictures in ((), ("data:image/jpeg;base64,AA",), ("data:image/jpeg;base64,AA",) * 8):
                with patch("models.urlopen") as transport:
                    transport.return_value.__enter__.return_value = io.BytesIO(json.dumps(body).encode())
                    model.ask("describe", pictures)
                with self.subTest(pictures=len(pictures)):
                    self.assertEqual(transport.call_args.kwargs["timeout"], TEXT_TIMEOUT + PICTURE_TIMEOUT * len(pictures))
        # An 8-image gallery call measured about 23 seconds, beyond the 18-second text wait.
        self.assertGreater(TEXT_TIMEOUT + PICTURE_TIMEOUT * 8, 23)

    def test_call_ledger_keeps_interrupted_and_discarded_calls(self):
        import io
        from main import usage_report
        ledger = self.work / "ledger" / "usage_ledger.jsonl"
        body = {"choices": [{"message": {"content": "{}"}}], "usage": {
            "prompt_tokens": 100, "completion_tokens": 10, "completion_tokens_details": {"reasoning_tokens": 4},
            "prompt_tokens_details": {"cached_tokens": 64}}}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test-placeholder", "ORCHESTRATE_MODEL": "mock-model",
                                     "ORCHESTRATE_INPUT_USD_PER_MILLION": "2",
                                     "ORCHESTRATE_OUTPUT_USD_PER_MILLION": "10"}):
            for run in ("interrupted-run", "final-run"):
                model = Model()
                model.ledger, model.run_id = ledger, run
                with patch("models.urlopen") as transport:
                    transport.return_value.__enter__.return_value = io.BytesIO(json.dumps(body).encode())
                    model.ask("one call", stage="planner_vision")
            with patch("models.urlopen", side_effect=ConnectionResetError()), patch("models.time.sleep"), \
                    self.assertLogs("models", level="WARNING"):
                model.ask("fails", stage="evaluator_extraction")
            entries = [json.loads(line) for line in ledger.read_text().splitlines()]
            self.assertEqual([(e["run"], e.get("failed")) for e in entries],
                             [("interrupted-run", None), ("final-run", None), ("final-run", "transport_or_response")])
            self.assertNotIn("offline-test-placeholder", ledger.read_text())
            # Each line carries its stage, and the reasoning and cached-input tokens the API reported.
            self.assertEqual([e["stage"] for e in entries], ["planner_vision"] * 2 + ["evaluator_extraction"])
            self.assertEqual((entries[1]["reasoning_tokens"], entries[1]["cached_input_tokens"]), (4, 64))
            # Slot wait and HTTP time are recorded with every call, including the failed one (three attempts).
            self.assertTrue(all({"wait_ms", "http_ms", "http_attempts"} <= set(e) for e in entries))
            self.assertEqual(entries[2]["http_attempts"], 3)
            path = self.work / "usage-ledger.md"
            usage_report(path, model, 1, None, ledger)
        text = path.read_text()
        self.assertIn("Completed model calls: 1", text)  # this process
        self.assertIn("2 run(s) since", text)
        self.assertIn("including interrupted and discarded work: 2 completed calls, 1 failed calls, "
                      "200 input + 20 output tokens, $0.000600", text)
        # Only this process's calls are broken down by stage.
        self.assertIn("| planner_vision | 1 | 0 | 0 | 0 | 100 | 10 | 4 | 64 | 0.0 / 0.0 | 0.0 / 0.0 | $0.000300 |", text)
        self.assertIn("| evaluator_extraction | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |", text)

    CLAIMS = ("Arm B caused the improvement.", "The treatment reduced acquisition costs by 40%.")

    def claim_laden_frames(self):
        """A vision answer that slips each claim in as a description, as on-screen text, and fully quoted."""
        elements = [{"kind": "product", "description": "a phone resting on a wooden table", "text": None},
                    {"kind": "cta_button", "description": "green button", "text": "Reduce your bill by 40%"}]
        for claim in self.CLAIMS:
            elements += [{"kind": "other", "description": claim, "text": None},
                         {"kind": "caption", "description": None, "text": claim},
                         {"kind": "other", "description": f"“{claim}”", "text": None},
                         {"kind": "text", "description": None, "text": f"“{claim}”"},
                         {"kind": "headline", "description": f'"{claim}"', "text": f'"{claim}"'}]
        return {"frames": [{"timestamp_ms": None, "image": 1, "elements": elements}], "price_visible": False}

    def assert_no_claims(self, text):
        for claim in self.CLAIMS:
            for fragment in (claim, claim.rstrip("."), "caused the improvement", "reduced acquisition costs"):
                self.assertNotIn(fragment, text)

    def test_frame_observations_are_structured_and_exclude_claims(self):
        from agent import combine_price_visible, screen_observation
        seen = screen_observation(self.claim_laden_frames(), "image", "media/x.jpg", images=1)
        self.assertEqual(seen["detail"], "In image 1: product: a phone resting on a wooden table; cta button: green "
                                         "button (on-screen text “Reduce your bill by 40%”).")
        self.assertEqual(seen["visible_text"], ["Reduce your bill by 40%"])  # real ad copy is kept as text
        self.assertEqual((seen["screened_claims"], seen["price_visible"]), (10, False))
        self.assert_no_claims(json.dumps(seen, ensure_ascii=False))
        # Free text or untyped elements are not observations; nothing survives -> no observation.
        for answer in ({"detail": "A phone on a table."}, {"frames": [{"elements": [{"kind": "verdict",
                                                                                      "description": "a phone"}]}]},
                       {"frames": [{"elements": [{"kind": "other", "description": self.CLAIMS[0]}]}]}, None):
            with self.subTest(answer=answer):
                self.assertIsNone(screen_observation(answer, "image", "x"))
        self.assertEqual([combine_price_visible(v) for v in ([False, False], [False, True], [False, None], [])],
                         [False, True, None, None])

    def test_claims_in_frame_observations_never_reach_final_findings(self):
        # case_48 compares two image ads without a curated review, so the model describes the frames.
        frames = self.claim_laden_frames()
        model = Mock(configured=True)
        model.ask.side_effect = lambda prompt, pictures=(), stage=None: frames if pictures else None
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "vision-claims.jsonl"))
        request = select_requests(self.dataset / "marketing_requests.csv", ("case_48",))[0]
        row, trace = planner.analyze(request, interpret(model, request))
        prompts = [call.args[0] for call in model.ask.call_args_list if len(call.args) > 1 and call.args[1]]
        self.assertTrue(prompts)
        self.assertTrue(all(request["question"] not in prompt for prompt in prompts))
        published = json.dumps({**row, "trace": trace}, ensure_ascii=False)
        self.assertIn("a phone resting on a wooden table", published)
        self.assert_no_claims(published)

    def test_signed_terms_split_into_creative_and_record_backed_clauses(self):
        from creative_evidence import SIGN_OFF, signed_clauses, signed_requirements
        handoff = ("Signed trafficking handoff for both trial variants in this placement. The training-story slot "
                   "needs the forward-facing outdoor running footage with the training caption. A fit-only side "
                   "profile does not satisfy this placement. The approved package uses the delivered ad and its "
                   "associated asset, caption, and CTA. Apply the limit to the footage that actually played in this "
                   "placement.")
        self.assertEqual(signed_clauses("", [{"reason": handoff}]), {
            "creative": ["The training-story slot needs the forward-facing outdoor running footage with the "
                         "training caption.", "A fit-only side profile does not satisfy this placement."],
            "record_backed": ["Signed trafficking handoff for both trial variants in this placement.",
                              "The approved package uses the delivered ad and its associated asset, caption, and "
                              "CTA.", "Apply the limit to the footage that actually played in this placement."],
            "unchanged": [], "review": []})
        # Clearance that names what it covers is a creative condition, not a record statement.
        for text in ("The current price-led slot is cleared only if the starting monthly price is legible.",
                     "The trade-in slot is cleared for the light silver device hero.",
                     "The discussion-only framing is outside its clearance."):
            with self.subTest(text=text):
                self.assertEqual(signed_clauses("", [{"reason": "Signed placement sign-off note. " + text}])
                                 ["creative"], [text])
        # An instruction on how to check is not a condition the creative can meet.
        self.assertEqual(signed_clauses("", [{"reason": "Signed placement sign-off note. The white SKU cannot be "
                                                        "used in this booking. Check the media as served."}]),
                         {"creative": ["The white SKU cannot be used in this booking."],
                          "record_backed": ["Signed placement sign-off note.", "Check the media as served."],
                          "unchanged": [], "review": []})
        # A permission and a demand in one sentence: the demand is still checked.
        mixed = signed_clauses("", [{"reason": "Signed placement sign-off note. The blue background may remain, "
                                               "but the price requires clear visibility. An ingredient inset is "
                                               "fine; the flavor label must be legible."}])
        self.assertEqual(mixed["creative"], ["the price requires clear visibility.", "the flavor label must be legible."])
        self.assertEqual(mixed["record_backed"], ["Signed placement sign-off note.", "The blue background may remain",
                                                  "An ingredient inset is fine"])
        # A status or keep-as-served statement that shares a clause with a demand is cut where they meet; the
        # modal of "must stay unchanged" belongs to the keep phrase. A clause no cut can separate stays as review,
        # which can fail a creative but never pass it.
        from creative_evidence import cap_for_review, classify_clause
        self.assertEqual(classify_clause("The offer stays as served and the price must be legible."),
                         [("unchanged", "The offer stays as served"), ("creative", "the price must be legible.")])
        self.assertEqual(classify_clause("Rate-card renewal is pending, so the logo must stay visible."),
                         [("record_backed", "Rate-card renewal is pending"), ("creative", "the logo must stay visible.")])
        self.assertEqual(classify_clause("The caption and destination must stay unchanged."),
                         [("unchanged", "The caption and destination must stay unchanged.")])
        self.assertEqual(classify_clause("Different slot requirements after this report becomes visible."),
                         [("record_backed", "Different slot requirements after this report becomes visible.")])
        for text in ("The button must stay as served unless the price is hidden.",
                     "Rate-card renewal is pending until the price is legible."):
            with self.subTest(review=text):
                self.assertEqual(classify_clause(text), [("review", text)])
                clauses = signed_clauses("", [{"reason": "Signed placement sign-off note. " + text}])
                self.assertEqual(clauses["review"], [text])
                self.assertEqual(signed_requirements("", [{"reason": "Signed placement sign-off note. " + text}]),
                                 [text])
                self.assertEqual((cap_for_review("passes", [text]), cap_for_review("fails", [text])),
                                 ("unverified", "fails"))
        # A temporal "while" is part of the condition, not a second clause.
        moving = "The fit placement requires a side-on view of the clip visible while the wearer is moving."
        self.assertEqual(signed_clauses("", [{"reason": "Signed placement sign-off note. " + moving}])["creative"],
                         [moving])
        # An abbreviation does not end a sentence.
        self.assertEqual(signed_clauses("", [{"reason": "Signed placement sign-off note. Shot in the U.S. market "
                                                        "only. The logo must stay visible."}])["creative"],
                         ["Shot in the U.S. market only.", "The logo must stay visible."])
        # Keeping a served element as served is met by the delivered ad; it binds only recommended changes.
        self.assertEqual(signed_clauses("", [{"reason": "Signed placement sign-off note. The partner signed off only "
                                                        "the English body copy. The offer and button stay as served."}]),
                         {"creative": ["The partner signed off only the English body copy."],
                          "record_backed": ["Signed placement sign-off note."],
                          "unchanged": ["The offer and button stay as served."], "review": []})
        # Only the "placement approval requires" sentence of a question is a term, not the request around it.
        question = ("Which existing ad can we fund, and what exactly should we keep visible? Placement approval "
                    "requires the shipped creative to use the season explainer. Count one eligible open.")
        self.assertEqual(signed_clauses(question, [])["creative"],
                         ["Placement approval requires the shipped creative to use the season explainer."])
        # Every signed record in the dataset keeps at least one creative condition, and no record-backed clause
        # makes a demand of the creative.
        reasons = {r["reason"] for rows in self.store.limits.values() for r in rows
                   if r["reason"] and SIGN_OFF.search(r["reason"])}
        self.assertTrue(reasons)
        for reason in reasons:
            clauses = signed_clauses("", [{"reason": reason}])
            with self.subTest(reason=reason[:60]):
                self.assertTrue(clauses["creative"])
                self.assertFalse([c for c in clauses["record_backed"] if re.search(r"\b(?:must|needs?|show)\b", c)])

    def test_creative_judges_see_only_creative_clauses(self):
        from creative_evidence import signed_clauses
        from evaluation.creative_check import judge
        handoff = ("Signed trafficking handoff for both trial variants in this placement. The still must visibly "
                   "show a light upper and contrasting Swoosh. The approved package uses the delivered ad and its "
                   "associated asset, caption, and CTA.")
        requirements = signed_clauses("", [{"reason": handoff}])["creative"]
        observations = [{"status": "verified", "detail": "In the frame: product: white shoe with a black Swoosh.",
                         "visible_text": []}]
        ad = {"ad_copy": "Run light.", "cta": "Shop Now"}
        model = Mock(configured=True)
        model.ask.return_value = {"status": "passes", "evidence": ["white shoe with a black Swoosh"], "reason": "ok"}
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "judge-clauses.jsonl"))
        self.assertEqual(planner.judge_requirements(requirements, observations, ad)["status"], "passes")
        model.ask.return_value = {"status": "passes", "quotes": ["white shoe with a black Swoosh"], "reason": "ok"}
        self.assertEqual(judge(model, requirements, observations, ad)["status"], "passes")
        for call in model.ask.call_args_list:
            prompt = call.args[0]
            self.assertIn("The still must visibly show a light upper and contrasting Swoosh.", prompt)
            self.assertNotIn("Signed trafficking handoff", prompt)
            self.assertNotIn("approved package uses", prompt)
            self.assertRegex(prompt, r"signed record itself")

    def test_gallery_ad_is_inspected_image_by_image(self):
        path = self.store.ads["ad_33"]["media_path"]
        files = [line for line in path.splitlines() if line.strip()]
        self.assertEqual(len(files), 8)
        model = Mock(configured=True)
        cards = [{"timestamp_ms": None, "image": 1, "elements": [{"kind": "product", "description": "Several case colors",
                                                                   "text": None}]},
                 {"timestamp_ms": None, "image": 2, "elements": [{"kind": "hand",
                                                                   "description": "Hand holding a dark-red case",
                                                                   "text": None}]}]
        cards += [{"timestamp_ms": None, "image": n, "elements": [{"kind": "product", "description": f"Case card {n}",
                                                                    "text": None}]} for n in range(3, 9)]
        model.ask.return_value = {"price_visible": False, "frames": cards}
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "gallery.jsonl"))
        observation = inspect_fresh(planner, path, None, None)
        prompt, pictures = model.ask.call_args.args
        self.assertEqual(len(pictures), 8)
        self.assertIn("8 images are the ad's gallery cards in order", prompt)
        self.assertEqual(observation["reference"], "images 1–8")
        self.assertIn("In image 1: product: Several case colors.", observation["detail"])
        self.assertIn("In image 2: hand: Hand holding a dark-red case.", observation["detail"])
        self.assertIs(observation["price_visible"], False)
        # Sending all eight images is not enough: every image must be described exactly once, and nothing that was
        # not sent may be described.
        extra = {"timestamp_ms": None, "elements": [{"kind": "product", "description": "Another case", "text": None}]}
        for name, frames, problem in (
                ("two of eight", cards[:2], "6 of 8 sent frames undescribed"),
                ("seven of eight", cards[:7], "1 of 8 sent frames undescribed"),
                ("only claim on image 1", [{**cards[0], "elements": [{"kind": "other",
                                                                      "description": "Arm B caused the lift"}]},
                                           *cards[1:]], "1 of 8 sent frames undescribed"),
                ("image 9 of 8", [*cards, {**extra, "image": 9}], "in image 9 was not sent"),
                ("image 0", [*cards, {**extra, "image": 0}], "in the frame was not sent"),
                ("unnumbered", [*cards, extra], "in the frame was not sent"),
                ("string number", [*cards, {**extra, "image": "3"}], "in the frame was not sent"),
                ("image 3 twice", [*cards, {**extra, "image": 3}], "in image 3 is described twice"),
                ("duplicate replaces 8", [*cards[:7], {**extra, "image": 7}],
                 "in image 7 is described twice")):
            model.ask.return_value = {"price_visible": False, "frames": frames}
            with self.subTest(name), self.assertLogs("agent", level="WARNING") as logs:
                self.assertIsNone(inspect_fresh(planner, path, None, None))
            self.assertIn(problem, logs.output[0])
        # A single still is described exactly once, as one frame with no timestamp (or 0) and no image number
        # (or 1). The prompt asks for exactly that and names no gallery.
        single = self.store.ads["ad_63"]["media_path"]
        still = {"elements": [{"kind": "headline", "description": "Large white lettering", "text": "BATTLE ROYALE"}]}
        for frame_fields in ({}, {"timestamp_ms": None}, {"timestamp_ms": 0}, {"image": 1},
                             {"timestamp_ms": 0, "image": 1}):
            model.ask.return_value = {"price_visible": False, "frames": [{**still, **frame_fields}]}
            with self.subTest(still=frame_fields):
                observation = inspect_fresh(planner, single, None, None)
                self.assertIn("BATTLE ROYALE", observation["detail"])
        prompt, pictures = model.ask.call_args.args
        self.assertEqual(len(pictures), 1)
        self.assertNotIn("gallery cards", prompt)
        self.assertIn("exactly one frame, with image 1 and a null timestamp_ms", prompt)
        for name, frames, problem in (
                ("described twice", [still, still], "is described twice"),
                ("split across numbered frames", [{**still, "image": 1}, {**still, "image": 2}], "was not sent"),
                ("image 2", [{**still, "image": 2}], "was not sent"),
                ("timestamp on a still", [{**still, "timestamp_ms": 1500}], "was not sent"),
                ("boolean image", [{**still, "image": True}], "was not sent"),
                ("only a claim", [{"elements": [{"kind": "other", "description": "Arm B caused the lift"}]}], None)):
            model.ask.return_value = {"price_visible": False, "frames": frames}
            with self.subTest(still=name):
                if problem is None:  # nothing survives screening, so there is no observation at all
                    self.assertIsNone(inspect_fresh(planner, single, None, None))
                    continue
                with self.assertLogs("agent", level="WARNING") as logs:
                    self.assertIsNone(inspect_fresh(planner, single, None, None))
                self.assertIn(problem, logs.output[0])

    def test_vision_answers_are_shared_across_cases_threads_and_runs(self):
        from concurrent.futures import ThreadPoolExecutor
        single = self.store.ads["ad_63"]["media_path"]
        answer = {"price_visible": False, "frames": [{"timestamp_ms": None, "image": 1, "elements": [
            {"kind": "headline", "description": "Large white lettering", "text": "BATTLE ROYALE"}]}]}
        calls = []

        def ask(prompt, pictures, stage=None):
            calls.append(prompt)
            time.sleep(0.05)  # long enough for the other threads to arrive while the call is in flight
            return deepcopy(answer)
        model = Mock(configured=True, url="https://example.invalid/v1")
        model.name = "vision-test"
        model.ask.side_effect = ask
        store = self.work / "vision-cache" / "vision.jsonl"
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "vision-cache.jsonl"))
        planner.response_cache = ResponseCache(store)
        # The prompt does not carry the request, so eight concurrent cases on one asset make one call.
        with ThreadPoolExecutor(8) as pool:
            observations = list(pool.map(lambda _: planner.inspect_model(single, None, None), range(8)))
        self.assertEqual(len(calls), 1)
        self.assertTrue(all("BATTLE ROYALE" in o["detail"] for o in observations))
        self.assertEqual((planner.response_cache.calls, planner.response_cache.hits), (1, 7))
        self.assertNotIn("Question", calls[0])
        # A later run in the same evaluation directory reuses the saved answer; a different model does not.
        again = Planner(self.store, self.dataset, model, NodeTrace(self.work / "vision-cache-2.jsonl"))
        again.response_cache = ResponseCache(store)
        self.assertIn("BATTLE ROYALE", again.inspect_model(single, None, None)["detail"])
        self.assertEqual(len(calls), 1)
        model.name = "another-model"
        again.inspect_model(single, None, None)
        self.assertEqual(len(calls), 2)
        # An answer that fails screening is not kept, so the next inspection asks again.
        model.name = "vision-test-rejected"
        answer = {"price_visible": False, "frames": [{"timestamp_ms": 1500, "elements": answer["frames"][0]["elements"]}]}
        with self.assertLogs("agent", level="WARNING"):
            self.assertIsNone(again.inspect_model(single, None, None))
            self.assertIsNone(again.inspect_model(single, None, None))
        self.assertEqual(len(calls), 4)
        # Callers waiting on a call that fails get its failure at once; they do not repeat its retries.
        planner.response_cache = ResponseCache()
        model.name = "vision-test-timeout"
        calls.clear()

        def fail(prompt, pictures, stage=None):
            calls.append(prompt)
            time.sleep(0.05)
            return None
        model.ask.side_effect = fail
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(lambda _: planner.inspect_model(single, None, None), range(4))), [None] * 4)
        self.assertEqual(len(calls), 1)
        planner.inspect_model(single, None, None)  # a later caller tries again
        self.assertEqual(len(calls), 2)
        # A fresh run clears the saved answers.
        again.response_cache.clear()
        self.assertFalse(store.exists())

    def test_extraction_agreement_diagnostics_are_deterministic(self):
        from evaluation.extraction import Extraction, diagnostics

        def rule(kind, *extractors):
            return {"kind": kind, "sources": [{"extractor": e, "source_text": "q", "source_id": "case_1"}
                                              for e in extractors]}
        extraction = Extraction(semantic_available=True, rules=[
            rule("metric_limit", "regex", "semantic"), rule("metric_limit", "semantic"),
            rule("allocation_restriction", "regex")],
            conflicts=[{"conflict_type": "semantic_vs_regex"}, {"conflict_type": "regex_vs_regex"}])
        first = diagnostics(extraction)
        self.assertEqual(first, diagnostics(extraction))
        self.assertEqual({k: first[k] for k in ("regex_only", "semantic_only", "shared", "conflicts",
                                                "same_extractor_conflicts", "agreement", "status")},
                         {"regex_only": 1, "semantic_only": 1, "shared": 1, "conflicts": 1,
                          "same_extractor_conflicts": 1, "agreement": 0.25, "status": "partial"})
        self.assertEqual(first["by_kind"]["metric_limit"], {"regex_only": 0, "semantic_only": 1, "shared": 1})
        self.assertEqual(diagnostics(Extraction(rules=[rule("metric_limit", "regex")]))["status"], "not_compared")
        self.assertEqual(diagnostics(Extraction(semantic_available=True))["status"], "both_empty")
        self.assertEqual(diagnostics(Extraction(semantic_available=True, rules=[
            rule("metric_limit", "regex", "semantic")]))["status"], "full")

    def test_planner_and_evaluator_accept_the_same_comparison_operators(self):
        from decimal import Decimal
        from constraints import canonical_constraint
        from evaluation.extraction import canonical_number
        from evaluation.main import OPERATORS
        self.assertEqual(set(OPERATORS), {"<", "<=", ">", ">=", "=", "!="})
        for operator in OPERATORS:
            for value, limit in ((4, 5), (5, 5), (6, 5)):
                with self.subTest(operator=operator, value=value):
                    self.assertEqual(meets_limit(value, "confirmed", operator, limit),
                                     OPERATORS[operator](value, limit))
            percent = canonical_constraint({"kind": "metric_limit", "source_text": "q", "metric": "refund_rate",
                                            "unit": "percent", "operator": operator, "limit": 5})
            self.assertEqual((percent["operator"], percent["limit"]), (operator, 5))  # strict stays strict
            count = canonical_constraint({"kind": "metric_limit", "source_text": "q", "metric": "misroutes",
                                          "unit": "count", "operator": operator, "limit": 3})
            expected = canonical_number(Decimal(3), operator, "count")
            with self.subTest(count_operator=operator):
                self.assertEqual((count["limit"], count["operator"]), expected)
        self.assertIsNone(canonical_constraint({"kind": "metric_limit", "source_text": "q", "metric": "r",
                                                "unit": "percent", "operator": "=<", "limit": 5}))
        self.assertIsNone(meets_limit(4, "confirmed", "=<", 5))
        self.assertIsNone(meets_limit(4, "pending", "<", 5))
        # A strict limit from the model reaches the planner's check: exactly 5% fails "below 5%".
        model = Mock(configured=False)
        model.ask.return_value = None
        request = select_requests(self.dataset / "marketing_requests.csv", ("case_41",))[0]
        intent = interpret(model, request)
        strict = canonical_constraint({"kind": "metric_limit", "source_text": request["question"],
                                       "metric": request["secondary_metric"], "unit": "percent", "operator": "<",
                                       "limit": 0})
        intent["constraints"] = [{**strict, "source": "question"}]
        planner = Planner(self.store, self.dataset, model, NodeTrace(self.work / "strict.jsonl"))
        row, _ = planner.analyze(request, intent)
        checks = [extra for metric in row["decision_metrics_json"] for extra in metric.get("additional_metrics", [])
                  if extra["operator"] == "<"]
        self.assertTrue(checks)
        self.assertTrue(all(check["meets_limit"] is not True for check in checks if check["value"] is not None
                            and check["value"] >= 0))
        self.assertEqual(row["allocations_json"], [])

    def test_full_run_csv_and_review_coverage(self):
        summary, rows, directory = self.execute("scored", "marketing_requests.csv")
        expected = csv_rows(self.dataset / "marketing_requests.csv")
        self.assertEqual(summary["cases"], 500)
        self.assertEqual(summary["interpretations"], 329)
        self.assertEqual(summary["model_calls"], 0)
        self.assertEqual(sum(summary["verdicts"].values()), 500)
        self.assertGreater(summary["verdicts"].get("PASS", 0), 0)
        self.assertGreater(summary["verdicts"].get("REVIEW", 0), 0)
        self.assertEqual(tuple(rows[0]), FIELDS)
        self.assertEqual([row["case_id"] for row in rows], [row["case_id"] for row in expected])
        for row, request in zip(rows, expected, strict=True):
            for field in FIELDS:
                if field.endswith("_json"):
                    items = json.loads(row[field])
                    self.assertIsInstance(items, list)
                    self.assertTrue(all(isinstance(item, dict) for item in items))
            allocated = sum(item["allocation_usd"] for item in json.loads(row["allocations_json"]))
            self.assertAlmostEqual(allocated + float(row["unallocated_budget_usd"]),
                                   float(request["budget_usd"]), places=2)
        verdict_rows = (directory / "evaluation.md").read_text().splitlines()[4:]
        self.assertEqual([line.split("|")[1].strip() for line in verdict_rows], [r["case_id"] for r in expected])


if __name__ == "__main__":
    unittest.main(verbosity=2)
