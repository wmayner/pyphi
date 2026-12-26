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
    "pyphi.formalism.iit4._kernels": (
        "integrated_information",
        "subset_minima",
        "binary_source_weights",
        "subset_weights",
        "mixed_cut_weights",
        "partition_margin",
        "first_reducible",
        "nearest_rows",
    ),
    "pyphi.formalism.iit4._lagrangian_mip": ("_legal_assignment",),
    "pyphi.formalism.iit4._product_bounds": ("_exact_intact_product",),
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
KERNELS = "formalism/iit4/_kernels.py"
UPPER_BOUND = "formalism/iit4/_upper_bound_mip.py"
TERNARY = (
    "test/formalism/test_upper_bound_mip.py::"
    "test_two_ternary_units_find_the_exhaustive_cut_and_use_trits"
)
FAULTS = {
    "normalize ternary cuts as bits": Fault(
        UPPER_BOUND,
        "None if all(s == 2 for s in tables.alphabet_sizes) else tables.alphabet_sizes",
        "None if all(s != 2 for s in tables.alphabet_sizes) else tables.alphabet_sizes",
        TERNARY,
    ),
    "multiply the precision exponent by ten": Fault(
        UPPER_BOUND,
        "tol = 10.0 ** -int(config.numerics.precision)",
        "tol = 10.0 * -int(config.numerics.precision)",
        TERNARY,
    ),
    "subtract rounded scores for a close margin": Fault(
        "formalism/iit4/__init__.py",
        "replay.margin(mip_sia, others) if replay else max(0.0, gap)",
        "max(0.0, gap)",
        "test/formalism/test_partition_scores.py::"
        "test_cycle_minimum_agrees_across_searches_and_strides[13]",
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
        "index |= bit << shift",
        "index |= bit << (len(state) - shift - 1)",
        SCIENCE + "test_first_unit_varies_fastest",
    ),
    "reverse loss sign": Fault(
        KERNELS,
        "return np.asarray(selectivity) * pointwise_mutual_information_vector(",
        "return -np.asarray(selectivity) * pointwise_mutual_information_vector(",
        SCIENCE + "test_signed_losses_before_clipping",
    ),
    "exclude a float tie at integer zero": Fault(
        "resolve_ties.py",
        "if _is_inexact(extremum) or any(_is_inexact(k) for k in keys):",
        "if _is_inexact(extremum):",
        "test/test_resolve_ties_precision.py::TestMixedIntegerAndFloatKeys"
        "::test_integer_extremum_ties_float_keys_within_tolerance",
    ),
    "prune ambiguous runners-up": Fault(
        KERNELS,
        "normalized <= least + roundoff + 1e-12 * abs(least)",
        "normalized <= least",
        "test/formalism/test_partition_kernels.py::test_nearest_rows_exclude_the_winner_and_keep_possible_ties",
    ),
    "admit an unsplit cause": Fault(
        "formalism/iit4/_lagrangian_mip.py",
        "not cause or slots[0] == 0 or any(slot != slots[0] for slot in slots)",
        "not cause or slots[0] == 0 or any(slots)",
        SCIENCE + "test_assignment_must_split_the_mechanism",
    ),
    "certify a rounded product": Fault(
        "formalism/iit4/_product_bounds.py",
        "if odd_prod.bit_length() > 53:",
        "if odd_prod.bit_length() > 54:",
        SCIENCE + "test_exact_product_requires_every_significand_bit",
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
