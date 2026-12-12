"""Offline smoke tests. Runs the API against the kickoff data in a temporary directory."""
import csv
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
from unittest.mock import patch
from urllib.error import HTTPError

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from agent import meets_limit
from evidence import Evidence
from logging_config import UTCFormatter
from main import FIELDS, load_local_env, run
from models import Model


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
        self.assertEqual(json.loads(row["creative_recommendations_json"])[0]["reference"], "00:03–00:04")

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

    def test_cli_persists_and_emits_runtime_logs(self):
        directory = self.work / "cli-logging"
        result = subprocess.run(
            [sys.executable, str(CODE_DIR / "main.py"), "--dataset", str(self.dataset),
             "--case", "case_37", "--output", str(directory / "output.csv"),
             "--evaluation-dir", str(directory)],
            env={**os.environ, "OPENAI_API_KEY": "", "ORCHESTRATE_MODEL": ""},
            capture_output=True, text=True, check=True,
        )
        output_lines = result.stdout.splitlines(keepends=True)
        self.assertEqual(json.loads(output_lines[-1])["cases"], 1)
        log_text = (directory / "model_api_run.log").read_text(encoding="utf-8")
        self.assertEqual(result.stderr, "")
        self.assertEqual("".join(output_lines[:-1]), log_text)
        self.assertIn("INFO Cases processed: 1/1.", log_text)
        self.assertIn("INFO Workflow started.", log_text)
        self.assertIn("WARNING Model API unavailable:", log_text)
        self.assertIn("INFO Workflow completed.", log_text)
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

    def test_full_run_csv_and_review_coverage(self):
        summary, rows, directory = self.execute("scored", "marketing_requests.csv")
        expected = csv_rows(self.dataset / "marketing_requests.csv")
        self.assertEqual(summary, {"cases": 500, "interpretations": 329,
                                   "verdicts": {"REVIEW": 500}, "model_calls": 0})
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
        self.assertEqual((directory / "evaluation.md").read_text().count("| REVIEW |"), 500)


if __name__ == "__main__":
    unittest.main(verbosity=2)
