# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# Run: python3 analyze.py
import json
import sqlite3
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
prior = root.parent / "operator-a"
original = json.loads((prior / "device-result.json").read_text())
current = json.loads((root / "device-result.json").read_text())
assert current["correctness"] == original["correctness"]
assert current["timing"]["fixture_sha256"] == original["timing"]["fixture_sha256"]
assert current["ptx_sha256"] == original["ptx_sha256"]
envelopes = {}
for label, report in (("original", original), ("profiled", current)):
    envelopes[label] = {}
    for name, scope in report["timing"]["scopes"].items():
        values = scope["ab_us"] + scope["ba_us"]
        assert len(values) == 120
        envelopes[label][name] = {"samples": len(values), "min_us": min(values),
                                  "median_us": median(values), "max_us": max(values)}
with sqlite3.connect(f"file:{root / 'trace.sqlite'}?mode=ro", uri=True) as db:
    schema = list(db.execute("SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"))
    (root / "schema.sql").write_text(";\n".join(row[1] for row in schema) + ";\n")
    tables = {row[0] for row in schema}
    counts = {name: db.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
              for name in tables}
    names = dict(db.execute("SELECT id,value FROM StringIds"))
    apis = {}
    for table in sorted(tables):
        if table.startswith("CUPTI_ACTIVITY_KIND_"):
            columns = [row[1] for row in db.execute(f'PRAGMA table_info("{table}")')]
            ordering = " ORDER BY start" if "start" in columns else ""
            rows = [dict(zip(columns, row)) for row in db.execute(f'SELECT * FROM "{table}"{ordering}')]
            for row in rows:
                for field in ("nameId", "shortName", "demangledName"):
                    if field in row:
                        row[field + "_text"] = names.get(row[field], "")
            (root / (table + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
            if "nameId" in columns:
                for row in rows:
                    name = row["nameId_text"]
                    apis[name] = apis.get(name, 0) + 1
    (root / "api-counts.json").write_text(json.dumps(apis, indent=2) + "\n")
    (root / "analysis-initial.json").write_text(json.dumps({
        "five_correctness_objects_identical": True, "timing_fixture_identical": True,
        "envelopes": envelopes, "table_counts": counts,
        "exact_event_pair_attribution": "INCOMPLETE pending API/timestamp inspection",
    }, indent=2) + "\n")
