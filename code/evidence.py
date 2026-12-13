"""Read-only data access and cutoff-aware metric computation."""
import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from itertools import chain

TABLES = ("case_scopes", "ads", "delivery_report", "outcome_reports",
          "secondary_reports", "ab_tests", "ad_limits", "video_segment_metrics")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def index(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result


def report_state(report, field, cutoff):
    if report and report[field] is not None:
        return "confirmed"
    if report and report["settles_on"] and report["settles_on"] > cutoff:
        return "pending"
    return "unavailable"


def latest(rows, cutoff, date="reported_on"):
    return max((row for row in rows if row[date] <= cutoff),
               key=lambda row: row[date], default=None)


CHUNK_ROWS = 5000
# Lookups built from each table: (attribute, key). A tuple key groups rows in lists; a field name maps one row per key.
INDEXES = {
    "case_scopes": (("scopes", ("case_id",)), ("scope_by_id", "scope_id")),
    "ads": (("ads", "ad_id"),),
    "delivery_report": (("deliveries", ("scope_id",)), ("delivery", "delivery_id")),
    "outcome_reports": (("outcomes", ("delivery_id", "event")),),
    "secondary_reports": (("secondary", ("delivery_id", "metric")),),
    "ad_limits": (("limits", ("scope_id", "ad_id")),),
    "video_segment_metrics": (("segments", ("delivery_id",)),),
    "ab_tests": (("arms", ("comparison_id",)), ("comparisons", ("delivery_id",))),
}


def read_chunks(path, table, chunk_rows=CHUNK_ROWS):
    """Yield a read-only table as lists of at most chunk_rows rows."""
    uri = (path / f"{table}.sqlite").resolve().as_uri()
    with closing(sqlite3.connect(f"{uri}?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        cursor = connection.execute(f"SELECT * FROM {table}")
        while chunk := cursor.fetchmany(chunk_rows):
            yield [dict(row) for row in chunk]


class Evidence:
    def __init__(self, path, chunk_rows=CHUNK_ROWS):
        self.dataset = path
        for structures in INDEXES.values():
            for name, key in structures:
                setattr(self, name, defaultdict(list) if isinstance(key, tuple) else {})
        # The version hash and the lookups are built one chunk at a time, so no full
        # table copy or whole-dataset serialization is held in memory.
        hasher = hashlib.sha256()
        for table in TABLES:
            hasher.update(f"<table {table}>".encode())
            for chunk in read_chunks(path, table, chunk_rows):
                for row in chunk:
                    hasher.update(json.dumps(row, sort_keys=True).encode() + b"\n")
                for name, key in INDEXES[table]:
                    target = getattr(self, name)
                    for row in chunk:
                        if isinstance(key, tuple):
                            target[tuple(row[field] for field in key)].append(row)
                        else:
                            target[row[key]] = row
        self.briefs = {}
        for brief in sorted((path / "campaign_briefs").glob("*.md")):
            content = brief.read_text()
            hasher.update(f"<brief {brief.name}>".encode() + content.encode())
            match = re.search(r"`(campaign_\d+)`", content)
            if match:
                self.briefs[match.group(1)] = content
        # Creative files are evidence too: a replaced asset must not reuse an old observation.
        for media in sorted(p for p in (path / "media").rglob("*") if p.is_file()):
            hasher.update(f"<media {media.relative_to(path).as_posix()}>".encode())
            with media.open("rb") as file:
                for block in iter(lambda: file.read(1 << 20), b""):
                    hasher.update(block)
        self.version = hasher.hexdigest()

    def case(self, request):
        scopes = self.scopes.get((request["case_id"],), ())
        deliveries = list(chain.from_iterable(self.deliveries.get((s["scope_id"],), ()) for s in scopes))
        deliveries = [d for d in deliveries if d["delivery_date"] <= request["as_of"]]
        return scopes, deliveries

    @lru_cache(maxsize=16000)
    def snapshots(self, delivery_id, cutoff, event, metric):
        return (latest(self.outcomes.get((delivery_id, event), ()), cutoff),
                latest(self.secondary.get((delivery_id, metric), ()), cutoff))

    def metrics(self, deliveries, request):
        parameters = tuple(request.get(key, "") for key in (
            "objective", "success_event", "secondary_metric", "outcome_value_usd", "incentive_cost_usd"))
        snapshots = []
        for delivery in sorted(deliveries, key=lambda d: d["delivery_id"]):
            outcome, secondary = self.snapshots(delivery["delivery_id"], request["as_of"],
                                                request["success_event"], request["secondary_metric"])
            snapshots.append((delivery["delivery_id"], delivery["spend_usd"], outcome, secondary))
        # This instance is bound to an immutable dataset version. Serialized inputs
        # retain every selected report, its window, and the delivery it belongs to.
        return compute_metrics(json.dumps(snapshots, sort_keys=True), request["as_of"], parameters)

    def ad_constraints(self, scope_id, ad_id, cutoff):
        visible = [r for r in self.limits.get((scope_id, ad_id), ())
                   if r["reported_on"] <= cutoff and r["effective_on"] <= cutoff]
        if not visible:
            return []
        effective = max(r["effective_on"] for r in visible)
        reported = max(r["reported_on"] for r in visible if r["effective_on"] == effective)
        return [r for r in visible if (r["effective_on"], r["reported_on"]) == (effective, reported)]


@lru_cache(maxsize=16000)
def compute_metrics(snapshot_json, cutoff, parameters):
    objective, _, _, unit_value, incentive = parameters
    snapshots = json.loads(snapshot_json)
    spend = sum(row[1] for row in snapshots)
    outcomes = [row[2] for row in snapshots]
    secondary = [row[3] for row in snapshots]
    outcome_states = [report_state(row, "count", cutoff) for row in outcomes]
    secondary_states = [report_state(row, "numerator", cutoff) for row in secondary]
    definitions = {row["measurement_definition"] for row in outcomes if row}
    windows = {row["window_days"] for row in secondary if row}
    count = sum(row["count"] for row in outcomes) if all(
        state == "confirmed" for state in outcome_states) and len(definitions) == 1 else None
    can_pool_rate = (all(state == "confirmed" and row["denominator"] is not None
                         for row, state in zip(secondary, secondary_states)) and len(windows) == 1)
    numerator = sum(row["numerator"] for row in secondary) if can_pool_rate else None
    denominator = sum(row["denominator"] for row in secondary) if can_pool_rate else None
    rate = 100 * numerator / denominator if denominator else None

    primary = None
    unit = "count" if objective == "max_confirmed_outcomes" else "USD"
    if objective == "cost_per_outcome" and count:
        primary = spend / count
    elif objective == "max_confirmed_outcomes":
        primary = count
    elif objective == "net_value" and count is not None and unit_value:
        primary = count * (float(unit_value) - float(incentive or 0)) - spend

    return {
        "primary": primary, "unit": unit,
        "primary_status": "confirmed" if primary is not None else (
            "pending" if "pending" in outcome_states else "unavailable"),
        "rate": rate, "secondary_status": "confirmed" if rate is not None else (
            "pending" if "pending" in secondary_states else "unavailable"),
        "count": count, "spend": spend, "numerator": numerator, "denominator": denominator,
        "outcomes": outcomes, "secondary": secondary,
    }
