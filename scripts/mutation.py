"""Run the focused mutmut campaign and check each outcome against review."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from difflib import unified_diff
from fnmatch import fnmatchcase
from pathlib import Path
from typing import NamedTuple

from pytest import ExitCode

from scripts.mutation_survey import evaluate

FUNCTIONS = {
    "pyphi.core.tpm._unit_ops": ("subset_table",),
    "pyphi.formalism._ranking": ("tie_width", "ties"),
    "pyphi.formalism.iit4._minimum": ("deciding_rule",),
    "pyphi.formalism.iit4._phi_terms": ("_distinct_rows",),
    "pyphi.formalism.iit4._search": (
        "_subset_minima",
        "_superset_minima",
        "_renumbered",
        "_cheapest_divisions",
    ),
    "pyphi.distribution": ("normalize", "marginal", "flatten"),
    "pyphi.relations": ("_max_phi_from_bitmasks",),
    "pyphi.resolve_ties": ("_is_inexact", "_tied_with_extremum"),
}
TARGETS = (
    "pyphi.numerics.*",
    *(f"{mod}.x_{name}__mutmut_*" for mod, names in FUNCTIONS.items() for name in names),
)
REVIEW = Path("test/data/mutation-equivalents.txt")


class Fault(NamedTuple):
    """One plausible scientific error and the test that must distinguish it."""

    file: str
    before: str
    after: str
    witness: str

    def apply(self, source: str) -> str:
        if self.before == self.after or source.count(self.before) != 1:
            raise ValueError(f"Expected one distinct edit in {self.file}: {self.before}")
        return source.replace(self.before, self.after)


SCIENCE = "test/formalism/test_scientific_mutations.py::"
PHI_TERMS = "formalism/iit4/_phi_terms.py"
SEARCH = "formalism/iit4/_search.py"
UPPER_BOUND = "formalism/iit4/_upper_bound_mip.py"
FAULTS = {
    "normalize ternary cuts as bits": Fault(
        UPPER_BOUND,
        "np.log2([sizes[unit] for unit in units])",
        "np.log2([2 for unit in units])",
        "test/formalism/test_upper_bound_mip.py::"
        "test_a_unit_with_three_states_counts_log2_of_3_bits",
    ),
    "leave out what the least probable effect states could have": Fault(
        "formalism/iit4/_large_systems.py",
        "max(limit, second.specification if second else 0.0)",
        "second.specification if second else 0.0",
        "test/formalism/test_large_systems.py::"
        "test_a_noisy_system_has_too_many_states_to_evaluate",
    ),
    "rank nearly tied partitions by rounded values": Fault(
        "formalism/iit4/_minimum.py",
        "self._refine(uncertain)",
        "pass",
        "test/formalism/test_selection_margins.py::"
        "test_partitions_that_differ_by_less_than_rounding_are_ranked",
    ),
    "normalize by peak": Fault(
        "distribution.py",
        "sum_a = a.sum()",
        "sum_a = a.max()",
        SCIENCE + "test_normalize_by_total_mass",
    ),
    "reverse repertoire axes": Fault(
        "distribution.py",
        "repertoire.squeeze().ravel(order=order)",
        'repertoire.squeeze().ravel(order="C")',
        SCIENCE + "test_first_unit_varies_fastest",
    ),
    "reverse state bits": Fault(
        "convert.py",
        "index |= int(unit_state) << shift",
        "index |= int(unit_state) << (len(state) - shift - 1)",
        SCIENCE + "test_first_unit_varies_fastest",
    ),
    "reverse the sign of φ": Fault(
        PHI_TERMS,
        "np.log2(factors[:, -1:] / factors)",
        "np.log2(factors / factors[:, -1:])",
        "test/formalism/test_phi_terms.py::test_mechanisms[binary4]",
    ),
    "round a very small φ to zero": Fault(
        PHI_TERMS,
        "size = max(selectivity * abs(bits), numerics.SMALLEST_NORMAL)",
        "size = selectivity * abs(bits)",
        "test/formalism/test_ranking.py::test_tiny_phi_is_not_zero",
    ),
    "take a rounding error for a difference": Fault(
        PHI_TERMS,
        "if abs(bits) <= numerics.STORAGE_TOLERANCE:",
        "if not bits:",
        "test/formalism/test_ranking.py::test_exact_value_decides_zero",
    ),
    "exclude a float tie at integer zero": Fault(
        "resolve_ties.py",
        "if _is_inexact(extremum) or any(_is_inexact(k) for k in keys):",
        "if _is_inexact(extremum):",
        "test/test_resolve_ties.py::TestTiedKeys::test_which_objects_tie",
    ),
    "compare rounded values of possible ties": Fault(
        SEARCH,
        "near = normalized <= least + rounding + self.tie_width(least)",
        "near = normalized <= least",
        "test/formalism/test_search.py::"
        "test_ties_that_rounding_would_break[cause-3x3-121]",
    ),
    "admit an unsplit cause": Fault(
        SEARCH,
        "(rows[:, 0] == 0) | (rows != rows[:, :1]).any(axis=1)",
        "(rows[:, 0] == 0) | rows.any(axis=1)",
        "test/formalism/test_search.py::test_lists_every_partition_once[cause-3x3-121]",
    ),
    "use the larger relation density": Fault(
        "relations.py",
        "overlap.bit_count() * (di if di < dj else dj)",
        "overlap.bit_count() * max(di, dj)",
        SCIENCE + "test_relation_maximum_from_intersections",
    ),
}


def detect(fault: Fault) -> bool:
    path = Path("pyphi") / fault.file
    modified = fault.apply(path.read_text(encoding="utf-8"))
    status, detail = evaluate(path, modified, [fault.witness])
    if status == "killed" and detail.startswith(("assert ", "AssertionError")):
        return True
    print(
        f"{fault.witness} did not detect {fault.before!r} "
        f"by assertion ({status}) {detail}"
    )
    return False


def check_science(workers: int) -> bool:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(detect, FAULTS.values()))
    for name, passed in zip(FAULTS, results, strict=True):
        print(f"{'Detected' if passed else 'Review'}: {name}")
    return all(results)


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
    workers = min(4, os.process_cpu_count() or 1)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mutmut",
            "run",
            "--max-children",
            str(workers),
            *TARGETS,
        ],
        check=True,
    )
    results, _ = collect_source_file_mutation_data(mutant_names=TARGETS)
    reviewed = check_results(results)
    if not check_science(workers) or not reviewed:
        sys.exit("Mutation review required. See docs/contributing.md.")


if __name__ == "__main__":
    main()
