"""Append-only JSONL checkpoints that let an interrupted run resume finished work."""
import hashlib
import json
import logging
import os
from pathlib import Path
from threading import Lock

LOGGER = logging.getLogger(__name__)
CODE_DIR = Path(__file__).resolve().parent
# Files whose content determines a case plan or a saved extraction. A change to any of them invalidates the
# saved results; tests check that each list covers every project module its entry points import.
PLANNER_FILES = ("agent.py", "checkpoint.py", "constraints.py", "creative_evidence.py", "evidence.py", "experiment_design.py",
                 "language.py", "models.py", "planning_context.py", "observations.json")
EXTRACTION_FILES = ("evaluation/extraction.py", "evaluation/creative_check.py", "checkpoint.py", "constraints.py",
                    "creative_evidence.py", "evidence.py", "models.py", "observations.json")


def fingerprint(names):
    hasher = hashlib.sha256()
    for name in names:
        path = CODE_DIR / name
        hasher.update(name.encode())
        hasher.update(path.read_bytes() if path.is_file() else b"<missing>")
    return hasher.hexdigest()


def request_digest(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


class Checkpoint:
    """One record per finished case, keyed by the case's request and the run context.

    A record is reused only when the dataset version, code fingerprint, model settings
    and the exact request all match. A torn final line from an interrupted write is skipped.
    """

    def __init__(self, path, context):
        self.path = Path(path)
        self.context = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
        self.lock = Lock()

    def load(self, requests):
        wanted = {request["case_id"]: request_digest(request) for request in requests}
        found, stale, corrupt = {}, 0, 0
        if not self.path.is_file():
            return found
        with self.path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    record = json.loads(line)
                    case_id = record["case_id"]
                except (ValueError, KeyError, TypeError):
                    corrupt += 1
                    continue
                if record.get("context") != self.context or wanted.get(case_id) != record.get("request"):
                    stale += case_id in wanted
                    continue
                found[case_id] = record["payload"]
        if corrupt:
            LOGGER.warning("Checkpoint %s: skipped %d unreadable line(s).", self.path, corrupt)
        if stale:
            LOGGER.info("Checkpoint %s: ignored %d record(s) from a different dataset, code or model version.",
                        self.path, stale)
        return found

    def append(self, request, payload):
        line = json.dumps({"context": self.context, "case_id": request["case_id"],
                           "request": request_digest(request), "payload": payload},
                          ensure_ascii=False, allow_nan=False) + "\n"
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a+b") as file:
                # Terminate a torn line left by an interrupted write before appending.
                if file.seek(0, os.SEEK_END):
                    file.seek(-1, os.SEEK_END)
                    if file.read(1) != b"\n":
                        file.write(b"\n")
                file.write(line.encode("utf-8"))
                file.flush()
                os.fsync(file.fileno())

    def clear(self):
        with self.lock:
            self.path.unlink(missing_ok=True)


class ResponseCache:
    """Model answers keyed by the exact request sent (prompt, pictures and model), shared by every case.

    Concurrent askers of one key wait for a single call (single-flight). Only answers that `accept` approves
    are kept, in memory and, with a path, in an append-only JSONL file that later runs in the same evaluation
    directory reuse. A failed or rejected answer goes to the callers already waiting for it; a later caller
    starts one new shared attempt, up to max_rounds attempts per key in a run.
    """

    # Shared attempts per key in one run. Each attempt is one model call with its own transport retries; after
    # this many failed attempts the key is answered with a failure without another call.
    MAX_ROUNDS = 2

    def __init__(self, path=None, max_rounds=MAX_ROUNDS):
        self.path = Path(path) if path else None
        self.lock = Lock()
        self.entries, self.pending, self.failed = {}, {}, {}
        self.max_rounds = max_rounds
        self.calls = self.hits = self.shared_failures = self.exhausted = 0
        self.by_stage = {}
        if self.path and self.path.is_file():
            with self.path.open(encoding="utf-8") as file:
                for line in file:
                    try:
                        record = json.loads(line)
                        self.entries[record["key"]] = record["answer"]
                    except (ValueError, KeyError, TypeError):
                        continue

    @staticmethod
    def key(payload):
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def count(self, stage, name):
        """Per-stage counters for the usage report (called with the lock held)."""
        totals = self.by_stage.setdefault(stage or "unlabelled", {"calls": 0, "hits": 0, "shared_failures": 0,
                                                                   "exhausted": 0})
        totals[name] += 1
        setattr(self, name, getattr(self, name) + 1)

    def get(self, key, ask, accept=lambda answer: True, stage=None):
        """The saved answer for key, or the answer of the one call made for it. Callers that arrive while that
        call is in flight get its answer, even a failed or rejected one: its retries are already spent, and
        repeating them one waiter after another only adds latency. Only accepted answers are saved."""
        import copy
        from threading import Event
        with self.lock:
            if key in self.entries:
                self.count(stage, "hits")
                return copy.deepcopy(self.entries[key])
            flight = self.pending.get(key)
            if flight is None and self.failed.get(key, 0) >= self.max_rounds:
                self.count(stage, "exhausted")
                return None
            if flight is None:
                flight = self.pending[key] = {"done": Event(), "answer": None, "accepted": False}
                owner = True
            else:
                owner = False
        if not owner:
            flight["done"].wait()
            with self.lock:
                self.count(stage, "hits" if flight["accepted"] else "shared_failures")
            return copy.deepcopy(flight["answer"])
        answer = None
        try:
            with self.lock:
                self.count(stage, "calls")
            answer = ask()
            if isinstance(answer, dict) and accept(answer):
                flight["accepted"] = True
                with self.lock:
                    self.entries[key] = copy.deepcopy(answer)
                    if self.path:
                        self.path.parent.mkdir(parents=True, exist_ok=True)
                        with self.path.open("a", encoding="utf-8") as file:
                            file.write(json.dumps({"key": key, "answer": answer}, ensure_ascii=False) + "\n")
            return answer
        finally:
            with self.lock:
                flight["answer"] = copy.deepcopy(answer)
                if not flight["accepted"]:
                    self.failed[key] = self.failed.get(key, 0) + 1
                self.pending.pop(key)
            flight["done"].set()

    def clear(self):
        """Forget saved answers and failed-attempt counts, so every key can be asked again. A call still in flight
        finishes and is shared with its waiters as usual."""
        with self.lock:
            self.entries.clear()
            self.failed.clear()
            if self.path:
                self.path.unlink(missing_ok=True)
