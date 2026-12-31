"""Ensure nightly ASV benchmarking isolates revisions and formats alerts."""

from __future__ import annotations

import importlib.util
import io
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest


def _load_formatter():
    script = Path(__file__).resolve().parents[2] / "scripts" / "format_asv_regression.py"
    spec = importlib.util.spec_from_file_location("format_asv_regression", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["format_asv_regression"] = module
    spec.loader.exec_module(module)
    return module


def test_fixtures_do_not_shadow_benchmarked_revision(tmp_path):
    root = Path(__file__).resolve().parents[2]
    bridge = Path("benchmarks/benchmarks/_fixtures.py")
    # Simulate ASV's separate checkout with a competing PyPhi module.
    target = tmp_path / bridge
    target.parent.mkdir(parents=True)
    shutil.copyfile(root / bridge, target)
    (tmp_path / "pyphi.py").write_text("raise AssertionError('loaded checkout')")

    # A fresh interpreter keeps pytest's already-imported pyphi out of the way.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import runpy, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "runpy.run_path(sys.argv[2])",
            str(root),
            str(target),
        ],
        check=True,
    )


def test_format_asv_regression_extracts_worsened_rows_and_honors_last_sentinel(
    tmp_path,
):
    fmt = _load_formatter()
    log = (
        "\x1b[31m| Change | Before [11111111] | After [22222222] | Ratio | Benchmark |\r\n"
        "| --- | --- | --- | --- | --- |\r\n"
        "| + | 10ms | 25ms | 2.50 | layers.Layers.time_grain(basic, sia) |\r\n"
        "| ! | 12ms | failed | n/a | edges.Scale.time_compute(macro|pairs) |\r\n"
        "| - | 5ms | 2ms | 0.40 | micro.Emd.time_emd(4) |\x1b[0m\r\n"
        "PERFORMANCE DECREASED.\r\n"
    )
    verdict, rows = fmt.parse_asv_log(log)
    assert verdict == "decreased"
    assert rows == [
        ("+", "10ms", "25ms", "2.50", "layers.Layers.time_grain(basic, sia)"),
        ("!", "12ms", "failed", "n/a", "edges.Scale.time_compute(macro | pairs)"),
    ]

    log_file = tmp_path / "asv.log"
    # Write raw bytes so Windows text mode does not turn \r\n into \r\r\n.
    log_file.write_bytes(log.encode("utf-8"))
    body_out = tmp_path / "body.md"
    gh_out = tmp_path / "gh.out"
    rc = fmt.main(
        [
            "--log",
            str(log_file),
            "--base",
            "1" * 40,
            "--head",
            "2" * 40,
            "--run-url",
            "https://example.invalid/runs/1",
            "--body-out",
            str(body_out),
            "--github-output",
            str(gh_out),
        ]
    )
    assert rc == 0
    assert gh_out.read_text(encoding="utf-8").strip() == "regressed=true"
    body = body_out.read_text(encoding="utf-8")
    assert f"`{'1' * 40}...{'2' * 40}`" in body
    assert "layers.Layers.time_grain(basic, sia)" in body
    assert r"macro \| pairs" in body
    assert "micro.Emd.time_emd" not in body

    # Last standalone completion line wins; substrings in errors do not match.
    noisy_clean = "PERFORMANCE DECREASED.\nBENCHMARKS NOT SIGNIFICANTLY CHANGED.\n"
    assert fmt.parse_asv_log(noisy_clean)[0] == "unchanged"
    assert (
        fmt.parse_asv_log("RuntimeError: BENCHMARKS NOT SIGNIFICANTLY CHANGED.\n")[0]
        == "incomplete"
    )
    assert fmt.parse_asv_log("RuntimeError: PERFORMANCE DECREASED.\n")[0] == "incomplete"


def test_format_asv_regression_fails_loud_on_incomplete_and_keeps_excerpt(tmp_path):
    fmt = _load_formatter()
    bad_log = tmp_path / "bad.log"
    bad_log.write_text("asv: build failed\n", encoding="utf-8")
    rc = fmt.main(
        [
            "--log",
            str(bad_log),
            "--base",
            "a" * 40,
            "--head",
            "b" * 40,
            "--run-url",
            "https://example.invalid/runs/2",
            "--body-out",
            str(tmp_path / "unused.md"),
        ]
    )
    assert rc == 1

    # Whitespace fallback and empty-row excerpt fallback.
    plain = "+ 10ms 20ms 2.00 micro.Emd.time_emd(8)\nPERFORMANCE DECREASED.\n"
    assert fmt.parse_asv_log(plain) == (
        "decreased",
        [("+", "10ms", "20ms", "2.00", "micro.Emd.time_emd(8)")],
    )
    excerpt_body = fmt.format_regression_comment(
        "a" * 40,
        "b" * 40,
        "https://example.invalid/runs/3",
        [],
        "some diagnostic\nPERFORMANCE DECREASED.\n",
    )
    assert "some diagnostic" in excerpt_body


def test_format_asv_regression_matches_live_asv_compare_table(monkeypatch):
    pytest.importorskip("asv")
    from asv.commands import compare

    fmt = _load_formatter()
    monkeypatch.setattr(compare.Benchmarks, "load", staticmethod(lambda _c: {}))
    monkeypatch.setattr(compare.log, "flush", lambda: None)

    def rows_iter(items):
        for name, params, val in items:
            yield (name, params, [val], [None], [None], 1, "mach", "py")

    before_sha = "1" * 40
    after_sha = "2" * 40
    buf = io.StringIO()
    with redirect_stdout(buf):
        worsened, _ = compare.Compare.print_table(
            object(),
            before_sha,
            after_sha,
            resultset_1=rows_iter(
                [
                    ("edges.Scale.time_compute", (("macro_pairs",),), 0.012),
                    ("micro.Emd.time_emd", (("4",),), 0.004),
                ]
            ),
            resultset_2=rows_iter(
                [
                    ("edges.Scale.time_compute", (("macro_pairs",),), 0.036),
                    ("micro.Emd.time_emd", (("4",),), 0.001),
                ]
            ),
            factor=1.5,
            split=False,
            only_changed=True,
            sort="ratio",
            use_stats=False,
            commit_names={before_sha: "main", after_sha: "main"},
        )
    assert worsened is True
    verdict, rows = fmt.parse_asv_log(buf.getvalue() + "\nPERFORMANCE DECREASED.\n")
    assert verdict == "decreased"
    assert len(rows) == 1
    assert rows[0][0] == "+"
    assert rows[0][4] == "edges.Scale.time_compute(macro_pairs)"
