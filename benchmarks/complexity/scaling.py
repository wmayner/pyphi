r"""Empirical scaling of PyPhi computations across formalisms.

Times the per-stage cost of PyPhi's IIT computations on systems of growing size
``n``, fits the exponential growth rate, and writes the raw per-trial timings,
aggregates, fitted rates, and a figure. The purpose is to *confirm* the published
IIT 3.0 complexity ``O(n**5 3**n)`` (Mayner et al., 2018) and to measure the
unpublished scaling of the IIT 4.0 and actual-causation paths.

Three families of systems are available with ``--family``. All units are ON.

- ``ring`` (the default): ``n`` stochastic majority gates in a ring with
  bidirectional edges and self-loops. Each unit's next state is a logistic
  function of the summed spins of its two neighbours and itself. The construction
  is deterministic in ``(n, beta)``.
- ``sparse``: each unit has three inputs, one of them the previous unit, and each
  of its transition probabilities is drawn uniformly at random. Trial ``t`` uses
  seed ``t``.
- ``random``: the same, but every unit is an input to every unit.

Wall-clock timing is noisy, so several trials are recorded per point and the raw
values are all saved.

Run::

    uv run python benchmarks/complexity/scaling.py --max-seconds 120

Results are written to ``benchmarks/complexity/results/``. The timings in
``docs/theory/computational-complexity.md`` come from two runs, with ``sparse`` and
``random`` in place of ``FAMILY``::

    OMP_NUM_THREADS=1 uv run python benchmarks/complexity/scaling.py \
        --family FAMILY --formalisms IIT_4_0_2026 --stages sia ces complexes \
        --n-max 20 --max-seconds 120 --run-label docs_2.0

from two runs for the ring, whose complexes can't be found for 17 units, because 17
overlapping systems of 14 units tie and their structures have to be compared::

    OMP_NUM_THREADS=1 uv run python benchmarks/complexity/scaling.py \
        --family ring --formalisms IIT_4_0_2026 --stages sia ces \
        --n-max 20 --max-seconds 120 --run-label docs_2.0
    OMP_NUM_THREADS=1 uv run python benchmarks/complexity/scaling.py \
        --family ring --formalisms IIT_4_0_2026 --stages complexes \
        --n-max 16 --max-seconds 120 --run-label docs_2.0_complexes

from one run for more structures of sparse networks::

    OMP_NUM_THREADS=1 uv run python benchmarks/complexity/scaling.py \
        --family sparse --formalisms IIT_4_0_2026 --stages ces \
        --n-min 7 --n-max 9 --trials 12 --max-seconds 600 \
        --run-label docs_2.0_structures

and from one run for the older formalisms::

    OMP_NUM_THREADS=1 uv run python benchmarks/complexity/scaling.py \
        --family ring --formalisms IIT_3_0 AC_2019 --stages sia ces complexes \
        --n-max 9 --max-seconds 120 --run-label docs_iit3_ac

The page reads the aggregate files when the documentation is built. The script
itself is never run at that time.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import string
import subprocess
import sys
import time
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import pyphi
from pyphi import utils
from pyphi.exceptions import UnresolvedCompositionError
from pyphi.substrate import Substrate

RESULTS_DIR = Path(__file__).parent / "results"

# Formalism version names understood by ``pyphi.analyze``.
IIT_FORMALISMS = ("IIT_3_0", "IIT_4_0_2023", "IIT_4_0_2026")
ACTUAL_CAUSATION = "AC_2019"
PRESETS = {
    "IIT_3_0": pyphi.iit3,
    "IIT_4_0_2023": pyphi.iit4_2023,
    "IIT_4_0_2026": pyphi.iit4_2026,
}
# Analyses of one system with ``pyphi.analyze``, and the search for complexes
# among all systems with ``Substrate.complexes``.
STAGES = ("sia", "ces", "complexes")


def majority_ring(n: int, beta: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """State-by-node TPM and connectivity matrix of a majority-gate ring.

    Each of the ``n`` units takes its two ring neighbours and itself as inputs
    (a strongly connected, bidirectional ring with self-loops). Its next-state
    probability is ``logistic(beta * sum of input spins)`` with spin ``2s - 1``,
    a stochastic majority gate. States are enumerated in PyPhi's little-endian
    order via :func:`pyphi.utils.all_states`.
    """
    inputs = [((i - 1) % n, i, (i + 1) % n) for i in range(n)]
    states = list(utils.all_states(n))
    tpm = np.zeros((len(states), n))
    for row, state in enumerate(states):
        for i in range(n):
            total = sum(2 * state[j] - 1 for j in inputs[i])
            tpm[row, i] = 1.0 / (1.0 + np.exp(-beta * total))
    cm = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in inputs[i]:
            cm[j, i] = 1
    return tpm, cm


def ring_substrate(n: int, beta: float = 4.0) -> Substrate:
    tpm, cm = majority_ring(n, beta)
    return Substrate(tpm, cm=cm, unit_labels=string.ascii_uppercase[:n])


def random_substrate(n: int, seed: int) -> Substrate:
    """Fully connected substrate with uniformly random transition probabilities."""
    tpm = np.random.default_rng(seed).random((2**n, n))
    return Substrate(tpm, unit_labels=string.ascii_uppercase[:n])


def sparse_substrate(n: int, seed: int, n_inputs: int = 3) -> Substrate:
    """Substrate in which each unit has a few inputs and random probabilities.

    One input is the previous unit, which makes the network strongly connected. The
    others are drawn at random from the remaining units.
    """
    rng = np.random.default_rng(seed)
    factors, parents = [], []
    for unit in range(n):
        previous = (unit - 1) % n
        others = [i for i in range(n) if i != previous]
        drawn = rng.choice(others, size=min(n_inputs, n) - 1, replace=False)
        inputs = sorted({previous, *(int(i) for i in drawn)})
        p_on = rng.random((2,) * len(inputs))
        factors.append(np.stack([1 - p_on, p_on], axis=-1))
        parents.append(inputs)
    return Substrate.from_factors(
        factors, parents, unit_labels=string.ascii_uppercase[:n]
    )


SEEDED_FAMILIES = {"random": random_substrate, "sparse": sparse_substrate}


@dataclass
class Trial:
    """One timed computation."""

    formalism: str
    stage: str
    n: int
    trial: int
    seconds: float
    n_distinctions: int
    n_relations: int
    phi: float | None = None
    family: str = "ring"
    seed: int | None = None
    peak_rss_mb: float | None = None


def _peak_rss_mb() -> float:
    """Largest resident memory of this process so far, in megabytes."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1e6 if sys.platform == "darwin" else 1e3)


def _counts(result: object) -> tuple[int, int]:
    """Distinction and relation counts from a CES/SIA result (−1 if absent)."""
    distinctions = getattr(result, "distinctions", None)
    n_d = len(distinctions) if distinctions is not None else -1
    relations = getattr(result, "relations", None)
    n_r = relations.num_relations() if relations is not None else -1
    return n_d, n_r


def _phi(result: object) -> float | None:
    """φₛ of an analyzed system, or the largest φₛ among the complexes."""
    if isinstance(result, tuple | list):
        return max((float(complex_.phi) for complex_ in result), default=0.0)
    phi = getattr(result, "phi", None)
    return None if phi is None else float(phi)


def time_stage(
    formalism: str,
    stage: str,
    n: int,
    trials: int,
    family: str = "ring",
    beta: float = 4.0,
) -> Iterator[Trial]:
    """Time a stage for ``trials`` fresh evaluations.

    A fresh :class:`Substrate` is built each trial, so no cache carries over and
    every trial pays the full cost. Every unit is on.
    """
    state = (1,) * n
    for t in range(trials):
        seed = t if family in SEEDED_FAMILIES else None
        substrate = (
            SEEDED_FAMILIES[family](n, t)
            if family in SEEDED_FAMILIES
            else ring_substrate(n, beta)
        )
        start = time.perf_counter()
        if stage == "complexes":
            with pyphi.config.override(**PRESETS[formalism]):
                result = substrate.complexes(state)
        else:
            result = pyphi.analyze(substrate, state, formalism=formalism, compute=stage)
        elapsed = time.perf_counter() - start
        n_d, n_r = _counts(result)
        yield Trial(
            formalism,
            stage,
            n,
            t,
            elapsed,
            n_d,
            n_r,
            phi=_phi(result),
            family=family,
            seed=seed,
            peak_rss_mb=_peak_rss_mb(),
        )


def time_actual_causation(n: int, beta: float, trials: int) -> Iterator[Trial]:
    """Time an actual-causation account of the ring's all-on fixed point."""
    substrate = ring_substrate(n, beta)
    on = tuple([1] * n)
    units = tuple(range(n))
    for t in range(trials):
        with pyphi.config.override(**pyphi.iit3):
            transition = pyphi.actual.Transition(substrate, on, on, units, units)
            start = time.perf_counter()
            pyphi.actual.account(transition)
            elapsed = time.perf_counter() - start
            yield Trial(ACTUAL_CAUSATION, "account", n, t, elapsed, -1, -1)


def run(
    max_seconds: float,
    beta: float,
    trials: int,
    n_min: int,
    n_max: int,
    formalisms: Iterable[str] = (*IIT_FORMALISMS, ACTUAL_CAUSATION),
    family: str = "ring",
    stages: Iterable[str] = ("sia", "ces"),
) -> list[Trial]:
    """Sweep ``n`` per (formalism, stage), stopping each once a trial is slow.

    A (formalism, stage) sweep advances to the next ``n`` only while the median
    trial time stays under ``max_seconds``; this keeps the whole run bounded
    without hand-tuning a separate ``n`` ceiling per stage.
    """
    pyphi.config.progress_bars = False
    results: list[Trial] = []
    sweeps = [
        (formalism, stage)
        for formalism in formalisms
        for stage in (("account",) if formalism == ACTUAL_CAUSATION else stages)
    ]
    # Load everything that is imported on first use before timing anything.
    pyphi.analyze(ring_substrate(2), (1, 1))
    for formalism, stage in sweeps:
        for n in range(n_min, n_max + 1):
            if stage == "account":
                gen = time_actual_causation(n, beta, trials)
            else:
                gen = time_stage(formalism, stage, n, trials, family, beta)
            # Consume trials lazily so a single over-budget trial stops the
            # remaining (equally slow) trials at this n immediately.
            trs: list[Trial] = []
            over = False
            try:
                for trial in gen:
                    trs.append(trial)
                    if trial.seconds > max_seconds:
                        over = True
                        break
            except UnresolvedCompositionError:
                print(
                    f"  -> stop {formalism}/{stage} at n={n}: unresolved ties",
                    flush=True,
                )
                break
            results.extend(trs)
            median = float(np.median([t.seconds for t in trs]))
            print(
                f"{formalism:14s} {stage:8s} n={n}  median={median:8.3f}s  "
                f"(d={trs[0].n_distinctions}, r={trs[0].n_relations})",
                flush=True,
            )
            if over or median > max_seconds:
                print(
                    f"  -> stop {formalism}/{stage}: exceeded {max_seconds}s", flush=True
                )
                break
    return results


def _fit_base(ns: np.ndarray, logs: np.ndarray) -> tuple[float, float]:
    """Least-squares fit of ``logs = a + b ns``; return (base = exp(b), R²)."""
    slope, intercept = np.polyfit(ns, logs, 1)
    predicted = intercept + slope * ns
    ss_res = float(np.sum((logs - predicted) ** 2))
    ss_tot = float(np.sum((logs - logs.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(np.exp(slope)), r2


def fit_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Fit exponential growth per (formalism, stage).

    Two fits over the per-point median times (``n >= 3``; small ``n`` is
    dominated by fixed overhead):

    - ``base``: the raw factor from ``log(time) = a + b n``.
    - ``base_div_n5``: the factor from ``log(time) - 5 log n = a + b n``, i.e.
      after dividing out an ``n**5`` polynomial. For the IIT 3.0 SIA the
      published complexity is ``O(n**5 3**n)``, so this should approach 3, while
      the raw ``base`` is inflated by the polynomial factor over the small-``n``
      range measured here.
    """
    rows = []
    for formalism in df["formalism"].unique():
        stages = df.loc[df["formalism"] == formalism, "stage"].unique()
        for stage in stages:
            grp = df.loc[(df["formalism"] == formalism) & (df["stage"] == stage)]
            med = grp.groupby("n")["seconds"].median()
            ns = np.asarray(med.index, dtype=float)
            secs = np.asarray(med.to_numpy(), dtype=float)
            mask = ns >= 3
            ns, secs = ns[mask], secs[mask]
            if len(secs) < 2:
                continue
            logs = np.log(secs)
            base, r2 = _fit_base(ns, logs)
            base_div_n5, _ = _fit_base(ns, logs - 5.0 * np.log(ns))
            rows.append(
                {
                    "formalism": formalism,
                    "stage": stage,
                    "n_points": len(secs),
                    "n_max": int(ns.max()),
                    "base": base,
                    "base_div_n5": base_div_n5,
                    "r2": r2,
                }
            )
    return pd.DataFrame(rows)


def _versioned_path(base: Path) -> Path:
    """Return ``base``, or ``base`` with a ``_v2``/``_v3``… suffix if it exists."""
    if not base.exists():
        return base
    stem, suffix = base.stem, base.suffix
    v = 2
    while (candidate := base.with_name(f"{stem}_v{v}{suffix}")).exists():
        v += 1
    return candidate


def write_records(path: Path, header: dict, key: str, records: list[dict]) -> None:
    """Write a JSON object with ``header`` and, under ``key``, one record per line."""
    lines = ",\n".join(json.dumps(record) for record in records)
    text = json.dumps(header, indent=1).removesuffix("\n}")
    path.write_text(f'{text},\n "{key}": [\n{lines}\n]\n}}\n')


def _cpu_model() -> str:
    """The processor's model name, or an empty string if it can't be read."""
    try:
        if sys.platform == "darwin":
            command = ["sysctl", "-n", "machdep.cpu.brand_string"]
            return subprocess.run(
                command, capture_output=True, text=True, check=True
            ).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def save(
    results: list[Trial],
    beta: float,
    trials: int,
    family: str = "ring",
    run_label: str = "",
) -> dict[str, Path]:
    """Write raw per-trial JSON, aggregate CSV, fitted rates, and metadata."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([asdict(t) for t in results])
    label = f"beta{beta:g}_trials{trials}"
    if family != "ring":
        label = f"{family}_trials{trials}"
    if run_label:
        label = f"{label}_{run_label}"

    raw_path = _versioned_path(RESULTS_DIR / f"scaling_{label}.raw.json")
    meta = {
        "beta": beta,
        "trials": trials,
        "family": family,
        "construction": {
            "ring": "stochastic majority ring (deterministic in n, beta)",
            "random": "fully connected, uniformly random probabilities (seed = trial)",
            "sparse": "3 inputs per unit, uniformly random probabilities (seed = trial)",
        }[family],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu": _cpu_model(),
        "python": platform.python_version(),
        "pyphi_version": getattr(pyphi, "__version__", "unknown"),
    }
    write_records(raw_path, {"meta": meta}, "trials", [asdict(t) for t in results])

    agg = (
        df.groupby(["family", "formalism", "stage", "n"])
        .agg(
            n_trials=("seconds", "size"),
            seconds_median=("seconds", "median"),
            seconds_min=("seconds", "min"),
            seconds_max=("seconds", "max"),
            n_distinctions=("n_distinctions", "first"),
            n_relations=("n_relations", "first"),
        )
        .reset_index()
    )
    agg_path = _versioned_path(RESULTS_DIR / f"scaling_{label}.agg.csv")
    agg.to_csv(agg_path, index=False)

    fits = fit_rates(df)
    fits_path = _versioned_path(RESULTS_DIR / f"scaling_{label}.fits.csv")
    fits.to_csv(fits_path, index=False)

    print(f"\nwrote {raw_path.name}, {agg_path.name}, {fits_path.name}")
    print("\nfitted per-unit growth factors:")
    print(fits.to_string(index=False))
    return {"raw": raw_path, "agg": agg_path, "fits": fits_path}


# Okabe-Ito without black, so curves read on the light and dark docs grounds.
PALETTE = ["#0072B2", "#D55C00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
FORMALISM_LABELS = {
    "IIT_3_0": "IIT 3.0",
    "IIT_4_0_2026": "IIT 4.0",
    "AC_2019": "Actual causation",
}
STAGE_LABELS = {
    "sia": "SIA",
    "ces": "CES",
    "complexes": "complexes",
    "account": "account",
}


def set_plot_theme() -> None:
    """Seaborn theme matched to the docs: transparent ground, muted mid-grey
    text and grid that read on both the light and dark site themes, Okabe-Ito
    curves, IBM Plex Sans when installed."""
    import seaborn as sns

    sns.set_theme(
        style="whitegrid",
        palette=PALETTE,
        rc={
            "font.family": "sans-serif",
            "font.sans-serif": ["IBM Plex Sans", "Helvetica Neue", "DejaVu Sans"],
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "savefig.facecolor": "none",
            "savefig.dpi": 200,
            "text.color": "#80858c",
            "axes.labelcolor": "#80858c",
            "axes.titlecolor": "#80858c",
            "axes.titleweight": "medium",
            "xtick.color": "#80858c",
            "ytick.color": "#80858c",
            "axes.edgecolor": "#80858c",
            "grid.color": "#80858c",
            "grid.alpha": 0.3,
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.8,
            "lines.markersize": 5,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.title_fontsize": 9,
        },
    )


def plot(agg_path: Path) -> Path:
    """Draw log-scale runtime-vs-n curves per formalism/stage from an agg CSV."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    agg = pd.read_csv(agg_path)
    # IIT 4.0 as published in 2023 is timed too, but its curves coincide with
    # the current ones, so the figure leaves them out.
    agg = agg[agg["formalism"] != "IIT_4_0_2023"]
    agg["analysis"] = agg["formalism"].map(FORMALISM_LABELS).fillna(agg["formalism"])
    agg["stage"] = agg["stage"].map(STAGE_LABELS).fillna(agg["stage"])
    set_plot_theme()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.lineplot(
        data=agg,
        x="n",
        y="seconds_median",
        hue="analysis",
        style="stage",
        markers=True,
        dashes=False,
        markeredgewidth=0,
        ax=ax,
    )
    ax.set_yscale("log")
    ax.set_xticks(sorted(agg["n"].unique()))
    ax.set_xlabel("system size n (units)")
    ax.set_ylabel("median seconds")
    ax.legend(ncols=2)
    sns.despine(fig, left=True, bottom=True)
    fig.tight_layout()
    fig_path = _versioned_path(agg_path.with_suffix("").with_suffix(".png"))
    fig.savefig(fig_path)
    print(f"wrote {fig_path.name}")
    return fig_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-seconds", type=float, default=120.0)
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--n-min", type=int, default=2)
    parser.add_argument("--n-max", type=int, default=9)
    parser.add_argument(
        "--formalisms",
        nargs="+",
        choices=(*IIT_FORMALISMS, ACTUAL_CAUSATION),
        default=(*IIT_FORMALISMS, ACTUAL_CAUSATION),
    )
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=("sia", "ces"))
    parser.add_argument("--family", choices=("ring", *SEEDED_FAMILIES), default="ring")
    parser.add_argument("--run-label", default="", help="added to the file names")
    parser.add_argument("--plot-only", type=Path, default=None)
    args = parser.parse_args()

    if args.plot_only is not None:
        plot(args.plot_only)
        return

    results = run(
        args.max_seconds,
        args.beta,
        args.trials,
        args.n_min,
        args.n_max,
        args.formalisms,
        args.family,
        args.stages,
    )
    paths = save(results, args.beta, args.trials, args.family, args.run_label)
    plot(paths["agg"])


if __name__ == "__main__":
    main()
