"""Run the focused mutmut campaign and check each outcome against review."""

import os
import subprocess
import sys
from difflib import unified_diff
from fnmatch import fnmatchcase
from pathlib import Path

from pytest import ExitCode

KERNELS = (
    "integrated_information",
    "subset_minima",
    "binary_source_weights",
    "subset_weights",
    "mixed_cut_weights",
    "partition_margin",
    "first_reducible",
    "nearest_rows",
)
TARGETS = (
    "pyphi.numerics.*",
    *(f"pyphi.formalism.iit4._kernels.x_{name}__mutmut_*" for name in KERNELS),
)
REVIEW = Path("test/data/mutation-equivalents.txt")


def edit(key: str, path: Path) -> str:
    """Identify a survivor by function and edit, independent of numbering."""
    from mutmut.mutation.diff_apply import get_diff_for_mutant

    function = key.rsplit("__mutmut_", 1)[0].replace(".x_", ".")
    diff = get_diff_for_mutant(key, path=path).splitlines()[2:]
    changes = [line for line in diff if line.startswith(("-", "+"))]
    if not changes:
        raise ValueError(f"No source change found for {key}")
    return "\n".join([function, *changes])


def check_results(results) -> bool:
    # mutmut exits successfully even with survivors. Its headline counts also
    # include unselected functions and can count pytest internal errors as kills.
    missing = [
        target
        for target in TARGETS
        if not any(fnmatchcase(key, target) for _, key, _ in results)
    ]
    for target in missing:
        print(f"No mutations generated for {target}")

    survivors = {}
    killed = 0
    for source, key, code in results:
        if code == ExitCode.TESTS_FAILED:
            killed += 1
        elif code == ExitCode.OK:
            survivors[key] = edit(key, source.path)
        else:
            print(f"Incomplete mutation {key} (exit code {code})")

    expected = [
        line
        for line in REVIEW.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    actual = "\n".join(sorted(survivors.values())).splitlines()
    incomplete = len(results) - killed - len(survivors)
    print(
        f"{len(results)} selected, {killed} killed, {len(survivors)} survived, "
        f"{incomplete} incomplete."
    )
    if expected != actual:
        print(
            "\n".join(
                unified_diff(expected, actual, str(REVIEW), "observed", lineterm="")
            )
        )
        for key in survivors:
            print(f"Survived: {key}")
        return False
    return not missing and not incomplete


def main() -> None:
    from mutmut.__main__ import collect_source_file_mutation_data

    # Explicit selectors rerun even previously killed mutants.
    workers = str(min(4, os.process_cpu_count() or 1))
    subprocess.run(
        [sys.executable, "-m", "mutmut", "run", "--max-children", workers, *TARGETS],
        check=True,
    )
    results, _ = collect_source_file_mutation_data(mutant_names=TARGETS)
    if not check_results(results):
        sys.exit("Mutation review required. See docs/contributing.md.")


if __name__ == "__main__":
    main()
