"""Observable lifecycle records for workflow nodes."""
import csv
import json
import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import count
from threading import Lock
from time import perf_counter

from logging_config import display_path

LOGGER = logging.getLogger(__name__)
SUMMARY_FIELDS = ("function", "calls", "total_ms", "avg_ms", "max_ms",
                  "succeeded", "failed", "other")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class NodeTrace:
    def __init__(self, path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self.lock = Lock()
        self.ids = count(1)

    def _emit(self, record):
        with self.lock:
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, separators=(",", ":")) + "\n")
            suffix = "" if record["phase"] == "START" else f" duration_ms={record['duration_ms']:.3f}"
            if record.get("detail"):
                suffix += f" detail={record['detail']}"
            LOGGER.log(logging.ERROR if record["status"] == "FAILED" else logging.INFO,
                       "NODE %s node=%s status=%s scope=%s id=%d timestamp_utc=%s function=%s%s",
                       record["phase"], record["node"], record["status"], record["scope"],
                       record["node_id"], record["timestamp_utc"], record["function"], suffix)

    def write_summary(self):
        """Aggregate completed invocations by qualified function name."""
        aggregates = {}
        with self.path.open(encoding="utf-8") as file:
            for line in file:
                event = json.loads(line)
                if event["phase"] != "END":
                    continue
                function = event["function"]
                row = aggregates.setdefault(function, {
                    "function": function, "calls": 0, "total_ms": 0.0, "max_ms": 0.0,
                    "succeeded": 0, "failed": 0, "other": 0,
                })
                row["calls"] += 1
                elapsed = event["duration_ms"]
                row["total_ms"] += elapsed
                row["max_ms"] = max(row["max_ms"], elapsed)
                outcome = {"SUCCEEDED": "succeeded", "FAILED": "failed"}.get(event["status"], "other")
                row[outcome] += 1

        path = self.path.with_name("node_summary.csv")
        ordered = sorted(aggregates.values(), key=lambda row: (-row["total_ms"], row["function"]))
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, SUMMARY_FIELDS, lineterminator="\n")
            writer.writeheader()
            LOGGER.info("Node timing summary (descending total_ms). CSV: %s", display_path(path))
            for rank, row in enumerate(ordered, start=1):
                row["avg_ms"] = row["total_ms"] / row["calls"]
                for field in ("total_ms", "avg_ms", "max_ms"):
                    row[field] = f"{row[field]:.3f}"
                writer.writerow(row)
                LOGGER.info("NODE SUMMARY rank=%d function=%s calls=%d total_ms=%s avg_ms=%s max_ms=%s "
                            "succeeded=%d failed=%d other=%d",
                            rank, *(row[field] for field in SUMMARY_FIELDS))

    @contextmanager
    def node(self, function, scope="run"):
        with self.lock:
            node_id = next(self.ids)
        identity = {"node_id": node_id, "node": function.__name__, "scope": scope,
                    "function": f"{function.__module__}.{function.__qualname__}"}
        started_at = utc_now()
        started = perf_counter()
        self._emit({**identity, "phase": "START", "status": "RUNNING",
                    "timestamp_utc": started_at, "started_at_utc": started_at})
        result = {"status": "SUCCEEDED"}
        try:
            yield result
        except BaseException as error:
            result.update(status="FAILED", detail=type(error).__name__)
            raise
        finally:
            ended_at = utc_now()
            self._emit({**identity, **result, "phase": "END", "timestamp_utc": ended_at,
                        "started_at_utc": started_at, "ended_at_utc": ended_at,
                        "duration_ms": round((perf_counter() - started) * 1000, 3)})
