"""Reuse complete and compact benchmark reports without inventing timings."""

import json
from pathlib import Path

from scripts.benchmark_2_0_release import assemble_workloads
from scripts.benchmark_2_0_release import merge_replicates
from scripts.benchmark_2_0_release import strip_none


def test_untimed_replicates_survive_report_serialization():
    record = {"status": "ok", "result": {"timings": None, "info": {"available": False}}}
    compact = strip_none(record)
    timed = {
        "status": "ok",
        "result": {"timings": {"cold": 0.1, "warm": []}, "info": {}},
    }
    assert merge_replicates([compact], "first_call") == compact
    assert merge_replicates([compact, timed], "first_call") == timed
    # Missing timings must not turn an unavailable baseline into a zero time.
    for baseline in (record, compact):
        rows = assemble_workloads(
            {
                ("sia_fig7", "candidate"): timed,
                ("sia_fig7", "baseline"): baseline,
            }
        )
        row = next(r for r in rows if r["id"] == "sia_fig7")
        assert row["status"] == "baseline_untimed"
        assert "speedup" not in row and "baseline_seconds" not in row


def test_archived_raw_runs_can_be_merged():
    archive = Path(__file__).resolve().parents[1] / "docs/_static/pyphi-2.0-metrics.json"
    runs = json.loads(archive.read_text(encoding="utf-8"))["raw_runs"]
    for run in runs:
        assert merge_replicates([run], "first_call") == run
