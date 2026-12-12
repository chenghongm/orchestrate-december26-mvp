"""Offline smoke tests. Runs the API against the kickoff data in a temporary directory."""
import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from agent import meets_limit
from evidence import Evidence
from main import FIELDS, run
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
            summary = run(self.dataset, self.dataset / request_file, output, directory, case_ids=case_ids)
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
            self.assertIsNone(model.ask("Mocked retry check"))
        self.assertEqual(transport.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(model.errors, [{"category": "http_429", "attempts": 3}])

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
