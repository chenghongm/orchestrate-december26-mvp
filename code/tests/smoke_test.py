"""Offline smoke tests. Runs the API against the kickoff data in a temporary directory."""
import csv
from copy import deepcopy
from importlib.util import find_spec
import json
import logging
import os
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
from evidence import Evidence
from evaluation.main import audit
from logging_config import UTCFormatter
from main import FIELDS, load_local_env, run, select_requests
from models import Model, interpret
from node_trace import NodeTrace


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


class WorkflowSmokeTests(unittest.TestCase):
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
        stricter = {**switcher, "question": switcher["question"].replace("at least 9", "at least 21")}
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

    def test_log_timestamp_is_utc(self):
        formatter = UTCFormatter("%(asctime)s.%(msecs)03dZ %(levelname)s %(message)s",
                                 datefmt="%Y-%m-%dT%H:%M:%S")
        record = logging.LogRecord("models", logging.WARNING, "", 0, "API unavailable", (), None)
        record.created = 0.125
        record.msecs = 125
        self.assertEqual(formatter.format(record), "1970-01-01T00:00:00.125Z WARNING API unavailable")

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
