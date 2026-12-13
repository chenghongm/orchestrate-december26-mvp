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
PLANNER_FILES = ("agent.py", "constraints.py", "creative_evidence.py", "evidence.py", "experiment_design.py",
                 "language.py", "models.py", "planning_context.py", "observations.json")
EXTRACTION_FILES = ("evaluation/extraction.py", "evaluation/creative_check.py", "constraints.py",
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
