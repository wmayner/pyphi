"""Render the extended development archive and the standard harness schema."""

import json

import matplotlib
import pytest

from scripts.build_release_figures import METRICS_PATH
from scripts.build_release_figures import _baseline_label
from scripts.build_release_figures import build_performance_figure


@pytest.mark.parametrize("archive", [True, False])
def test_release_figure_uses_report_date_and_measured_workloads(tmp_path, archive):
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    if archive:
        date = metrics["generated"]
        last, count = 16, 10
    else:
        # The standard harness stops at ten units. A capped run supplies a
        # lower bound on the baseline time, unsuitable for this panel.
        date = "2026-12-08T13:16:49Z"
        metrics["generated"] = {"started_utc": date}
        metrics["sia_scaling"] = [
            row for row in metrics["sia_scaling"] if row["units"] <= 10
        ]
        metrics.pop("large_system_frontier")
        cost = next(w for w in metrics["workloads"] if w["id"] == "estimate_analysis")
        cost.update(
            provenance="measured_extrapolated_baseline", speedup_is_lower_bound=True
        )
        last, count = 10, 9

    with matplotlib.rc_context():
        svg, png = build_performance_figure(metrics, tmp_path, "DejaVu Sans")
    text = svg.read_text(encoding="utf-8")
    assert f"<dc:date>{date}</dc:date>" in text
    assert f"Report dated {date[:10]}" in text
    assert f"3\u2013{last} units" in text
    assert f"Time comparisons across {count} workloads" in text
    assert ("Cost estimate, 10 units" in text) is archive
    assert png.stat().st_size > 0


def test_baseline_follows_the_runs_when_reusing_measurements():
    metrics = {"trees": {"baseline": {"commit": "aaaaaaaabbbb"}}}
    assert _baseline_label(metrics) == "aaaaaaaa"
    runs = [{"tree": "baseline", "commit": "bbbbbbbbcccc"}]
    assert _baseline_label({**metrics, "raw_runs": runs}) == "bbbbbbbb"
    runs.append({"tree": "baseline", "commit": "ddddddddaaaa"})
    assert _baseline_label({**metrics, "raw_runs": runs}) == "mixed baselines"
