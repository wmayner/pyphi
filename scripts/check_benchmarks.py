"""Check installed benchmark dependencies and coverage of ASV comparisons."""

import itertools
import math
import re
import subprocess
import sys
from importlib import import_module
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def wheel_extras():
    """Read the extras directly from ASV's wheel installation command."""
    command = (BENCHMARKS / "asv.conf.json").read_text()
    (extras,) = re.findall(r"\{wheel_file\}(\[[\w,-]+\])", command)
    return extras


def smoke():
    """Import each workload and run conversion and rendering checks on the wheel."""
    import pyphi

    if Path(pyphi.__file__).resolve().parent == BENCHMARKS.parent / "pyphi":
        raise RuntimeError("Run this check outside the editable source environment")
    for entry in ("pyphi-campaign", "pyphi-mcp"):
        subprocess.run(
            [entry, "--help"], check=True, stdout=subprocess.DEVNULL, timeout=30
        )
    sys.path.insert(0, str(BENCHMARKS))
    for path in sorted((BENCHMARKS / "benchmarks").glob("[a-z]*.py")):
        import_module("benchmarks." + path.stem)
    conversions = import_module("benchmarks.measures_primitives").Conversions()
    conversions.setup()
    conversions.time_state_by_state2state_by_unit_8u()
    renderers = import_module("benchmarks.visualize").CESRenderers()
    renderers.setup()
    try:
        methods = [n for n in dir(renderers) if n.startswith("time_")]
        if len(methods) < 6:
            raise RuntimeError("CES renderer benchmark coverage decreased")
        for name in methods:
            getattr(renderers, name)()
    finally:
        renderers.teardown()


def workloads(results):
    """Identify completed measurements, including parameter combinations."""
    completed = set()
    for result in results:
        for key in result.get_all_result_keys():
            params = result.get_result_params(key)
            values = result.get_result_value(key, params)
            for case, value in zip(itertools.product(*params), values, strict=True):
                if value is not None and not (
                    isinstance(value, float) and not math.isfinite(value)
                ):
                    completed.add((result.env_name, key, case))
    return completed


def coverage(base, head, results):
    """Require nonempty measurements and report absent or new workloads."""
    rows = [r for r in results if r.commit_hash in {base, head}]
    previous, current = (
        workloads(r for r in rows if r.commit_hash == ref) for ref in (base, head)
    )
    if not previous or not current:
        raise SystemExit("No successful ASV measurements at one or both endpoints")
    sys.stdout.write(
        f"ASV measured {len(previous)} base and {len(current)} head workloads. "
        f"{len(current - previous)} new.\n"
    )
    missing = previous - current
    if missing:
        raise SystemExit(
            f"{len(missing)} measurements missing at HEAD: {sorted(missing)[:20]}"
        )


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["extras"]:
            sys.stdout.write(wheel_extras())
        case ["smoke"]:
            smoke()
        case ["coverage", base, head]:
            from asv.results import iter_results

            coverage(base, head, iter_results(str(BENCHMARKS / "results")))
        case _:
            raise SystemExit("expected extras, smoke or coverage BASE HEAD")
