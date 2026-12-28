# __init__.py

#      _|_|_|
#        _|
#  _|_|_|_|_|_|_|    _|_|_|_|    _|      _|  _|_|_|_|    _|      _|  _|_|_|_|_|
#  _|    _|    _|    _|      _|  _|      _|  _|      _|  _|      _|      _|
#  _|    _|    _|    _|_|_|_|_|  _|_|_|_|_|  _|_|_|_|_|  _|_|_|_|_|      _|
#  _|    _|    _|    _|              _|      _|          _|      _|      _|
#  _|_|_|_|_|_|_|    _|              _|      _|          _|      _|  _|_|_|_|_|
#        _|
#      _|_|_|

"""
=====
PyPhi
=====

PyPhi computes the quantities of Integrated Information Theory (IIT).

You describe a network by the probability of each unit's next state, given the current
state of all units. For any set of the units in a state, PyPhi computes whether it exists
as one whole, and the structure of causes and effects that it specifies::

    >>> import pyphi
    >>> substrate = pyphi.examples.iit4_2023_fig1a_substrate()
    >>> analysis = pyphi.analyze(substrate, state=(0, 1, 1), subset=("A", "B"))
    >>> round(analysis.phi, 4)
    0.0405
    >>> round(analysis.big_phi, 4)
    1.5627

These are two different quantities:

- ``phi`` is φₛ, the *system integrated information*. It measures how much the units
  specify as one whole, over and above their parts.
- ``big_phi`` is Φ, the *structure integrated information*. It is the sum of φ over the
  distinctions and relations of the cause-effect structure.

What to use
~~~~~~~~~~~

- :class:`~pyphi.substrate.Substrate` describes a network. :mod:`pyphi.examples` has
  networks from the papers, :mod:`pyphi.substrate_generator` builds one from connection
  weights or logic gates, and :func:`~pyphi.estimate.estimate_substrate` estimates one
  from data.
- :func:`~pyphi.analyze` analyzes one system, and
  :meth:`Substrate.complexes <pyphi.substrate.Substrate.complexes>` finds the complexes
  of a network.
- :func:`~pyphi.sweep` analyzes many states, systems or networks, and
  :func:`~pyphi.analyze_trajectory` a sequence of states.
- :func:`~pyphi.cost.estimate_analysis` counts the work of an analysis before you start
  it. The work grows faster than exponentially with the number of units.
- :class:`~pyphi.scope.CESScope` restricts an analysis of a larger network to a part of
  its structure.
- :mod:`pyphi.macro` finds the grain of units at which φₛ is highest, and
  :mod:`pyphi.actual` analyzes the causes and effects of a transition between states.
- :mod:`pyphi.visualize` plots networks and results, and :func:`~pyphi.serialize.save`
  and :func:`~pyphi.serialize.load` store them.
- ``pyphi.config`` holds the settings. Change one for a block of code with
  ``with pyphi.config.override(precision=6):``. A file ``pyphi_config.yml`` in the
  working directory changes the defaults. See the `list of settings
  <https://pyphi.readthedocs.io/en/latest/reference/configuration.html>`_.

PyPhi follows IIT 4.0 (Albantakis et al. 2023), with the definition of φₛ by Mayner,
Marshall & Tononi (2026). It can also `reproduce results from earlier versions of IIT
<https://pyphi.readthedocs.io/en/latest/howto/earlier-versions.html>`_.

Citation and support
~~~~~~~~~~~~~~~~~~~~

If you use PyPhi in your research, please cite the software and the papers that state the
theory:

- Mayner WGP, Marshall W, Albantakis L, Findlay G, Marchman R, Tononi G. (2018). PyPhi: A
  toolbox for integrated information theory. PLOS Computational Biology 14(7): e1006343.
  https://doi.org/10.1371/journal.pcbi.1006343
- Albantakis L, Barbosa L, Findlay G, Grasso M, Haun AM, Marshall W, Mayner WGP,
  Zaeemzadeh A, Boly M, Juel BE, Sasai S, Fujii K, David I, Hendren J, Lang JP, Tononi G.
  (2023). Integrated information theory (IIT) 4.0: Formulating the properties of
  phenomenal existence in physical terms. PLOS Computational Biology 19(10): e1011465.
  https://doi.org/10.1371/journal.pcbi.1011465
- Mayner WGP, Marshall W, Tononi G. (2026). Intrinsic cause-effect power: the tradeoff
  between differentiation and specification. Entropy 28(4): 410.
  https://doi.org/10.3390/e28040410

The documentation is at https://pyphi.readthedocs.io. Ask questions in `GitHub
Discussions <https://github.com/wmayner/pyphi/discussions>`_, and report bugs in the
`issue tracker <https://github.com/wmayner/pyphi/issues>`_.
"""

import importlib
import logging
import os
import pkgutil
import sys
from typing import TYPE_CHECKING
from typing import Any

from .conf import _USER_CONFIG_CHANGED
from .conf import config
from .conf import iit3
from .conf import iit4_2023
from .conf import iit4_2026

if TYPE_CHECKING:
    from .actual import Transition
    from .actual import TransitionSystem as TransitionSystem
    from .analysis import Analysis as Analysis
    from .analysis import TrajectoryAnalysis as TrajectoryAnalysis
    from .analysis import analyze as analyze
    from .analysis import analyze_trajectory as analyze_trajectory
    from .core.tpm import FactoredTPM as FactoredTPM
    from .core.tpm import JointTPM as JointTPM
    from .core.unit import Unit as Unit
    from .cost import AnalysisEstimate as AnalysisEstimate
    from .cost import estimate_analysis as estimate_analysis
    from .direction import Direction
    from .estimate import CoverageReport as CoverageReport
    from .estimate import PhiPosterior as PhiPosterior
    from .estimate import SubstratePosterior as SubstratePosterior
    from .estimate import estimate_substrate as estimate_substrate
    from .estimate import phi_posterior as phi_posterior
    from .labels import UnitLabels as UnitLabels
    from .landscape import LandscapeSection as LandscapeSection
    from .landscape import Perturbation as Perturbation
    from .landscape import landscape_section as landscape_section
    from .landscape import perturb as perturb
    from .landscape import weight_axis as weight_axis
    from .log import enable_logging as enable_logging
    from .models.state_specification import UnitState as UnitState
    from .optimization import OptimizationResult as OptimizationResult
    from .optimization import optimize as optimize
    from .optimization import weight_axes as weight_axes
    from .scope import AxisScope as AxisScope
    from .scope import CESScope as CESScope
    from .serialize import load
    from .serialize import save
    from .substrate import Substrate
    from .sweeps import SweepResult as SweepResult
    from .sweeps import sweep as sweep
    from .system import System

# Import each public object from its defining module on first use.
_EXPORT_MODULES = {
    "Transition": ".actual",
    "TransitionSystem": ".actual",
    "Analysis": ".analysis",
    "TrajectoryAnalysis": ".analysis",
    "analyze": ".analysis",
    "analyze_trajectory": ".analysis",
    "AxisScope": ".scope",
    "CESScope": ".scope",
    "FactoredTPM": ".core.tpm",
    "JointTPM": ".core.tpm",
    "Unit": ".core.unit",
    "UnitLabels": ".labels",
    "UnitState": ".models.state_specification",
    "AnalysisEstimate": ".cost",
    "estimate_analysis": ".cost",
    "Direction": ".direction",
    "CoverageReport": ".estimate",
    "PhiPosterior": ".estimate",
    "SubstratePosterior": ".estimate",
    "estimate_substrate": ".estimate",
    "phi_posterior": ".estimate",
    "LandscapeSection": ".landscape",
    "Perturbation": ".landscape",
    "landscape_section": ".landscape",
    "perturb": ".landscape",
    "weight_axis": ".landscape",
    "enable_logging": ".log",
    "OptimizationResult": ".optimization",
    "optimize": ".optimization",
    "weight_axes": ".optimization",
    "load": ".serialize",
    "save": ".serialize",
    "Substrate": ".substrate",
    "SweepResult": ".sweeps",
    "sweep": ".sweeps",
    "System": ".system",
}

# A local config file can name registered measures and partition schemes.
# Recheck after conf initialization, when their modules can import config.
# The built-in defaults (and empty/no-op config files) require no registry
# lookups on a bare import.
if _USER_CONFIG_CHANGED and config.infrastructure.validate_config:
    from .conf import ConfigurationError
    from .conf import _config_file_error
    from .conf.constraints import check_config_constraints

    try:
        check_config_constraints(config)
    except ConfigurationError as error:
        raise _config_file_error(error, combination=True) from None

# Silent by default: a library attaches only a NullHandler to its own logger
# and leaves real handlers to the application (or pyphi.enable_logging).
logging.getLogger("pyphi").addHandler(logging.NullHandler())

# Names of the depth-1 submodules, listed (not imported). Public submodules are
# available as attributes via the lazy ``__getattr__`` below.
_SUBMODULE_NAMES = frozenset(name for _, name, _ in pkgutil.iter_modules(__path__))


def __getattr__(name: str) -> Any:
    """Load public objects and submodules on first attribute access (PEP 562).

    Keeps ``pyphi.examples``, ``pyphi.macro``, and the like working after a
    bare ``import pyphi`` without importing the whole package eagerly, so
    ``import pyphi`` is fast and is not broken by an unrelated submodule that
    fails to import.
    """
    if name in _EXPORT_MODULES:
        value = getattr(importlib.import_module(_EXPORT_MODULES[name], __name__), name)
        globals()[name] = value
        return value
    if name in _SUBMODULE_NAMES and not name.startswith("_"):
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    if name == "__version__":
        from importlib.metadata import version

        return version("pyphi")
    message = f"module {__name__!r} has no attribute {name!r}"
    if name in _RENAMED:
        from .constants import MIGRATION_GUIDE_URL

        message += (
            f". PyPhi 2.0 replaced it with {_RENAMED[name]}; see the migration "
            f"guide: {MIGRATION_GUIDE_URL}"
        )
    raise AttributeError(message)


# Names from PyPhi 1.x that 2.0 replaced, and what replaced each.
_RENAMED = {
    "Network": "`pyphi.Substrate`",
    "Subsystem": "`pyphi.System`",
    "Node": "`pyphi.Unit` (substrate-level) or `pyphi.UnitState` (system-level)",
    "NodeLabels": "`pyphi.UnitLabels`",
    "node": "`pyphi.core.unit`",
    "compute": "`pyphi.analyze(substrate, state)`",
    "distance": "`pyphi.measures.distribution`",
    "jsonify": "`pyphi.serialize`, `pyphi.save` and `pyphi.load`",
}


# The public surface, matching the API reference (docs/reference/api.md).
# Internal modules (``utils``, ``log``, ``cache``, ``registry``, ...) remain
# importable as attributes but are left out, so ``from pyphi import *`` does
# not rebind common names in the caller's namespace. Submodules that need
# optional dependencies at import time (``visualize``, ``mcp``) are left out
# so the star import works on a base install. Most submodules listed here are
# imported lazily by ``__getattr__``, which static checkers cannot see.
# pyright: reportUnsupportedDunderAll=false
__all__ = [
    "Analysis",
    "AnalysisEstimate",
    "AxisScope",
    "CESScope",
    "CoverageReport",
    "Direction",
    "FactoredTPM",
    "JointTPM",
    "LandscapeSection",
    "OptimizationResult",
    "Perturbation",
    "PhiPosterior",
    "Substrate",
    "SubstratePosterior",
    "SweepResult",
    "System",
    "TrajectoryAnalysis",
    "Transition",
    "Unit",
    "UnitLabels",
    "UnitState",
    "analyze",
    "analyze_trajectory",
    "config",
    "enable_logging",
    "estimate_analysis",
    "estimate_substrate",
    "iit3",
    "iit4_2023",
    "iit4_2026",
    "landscape_section",
    "load",
    "optimize",
    "perturb",
    "phi_posterior",
    "save",
    "sweep",
    "weight_axes",
    "weight_axis",
]
__all__ += [
    "actual",
    "analysis",
    "automorphism",
    "campaign",
    "condensation",
    "conf",
    "connectivity",
    "convert",
    "core",
    "cost",
    "direction",
    "display",
    "distribution",
    "dynamics",
    "estimate",
    "examples",
    "exceptions",
    "formalism",
    "graph",
    "labels",
    "landscape",
    "macro",
    "matching",
    "measures",
    "models",
    "numerics",
    "optimization",
    "parallel",
    "partition",
    "provenance",
    "relations",
    "resolve_ties",
    "scope",
    "serialize",
    "substrate",
    "substrate_generator",
    "sweeps",
    "system",
    "timescale",
    "validate",
]


def __dir__() -> list[str]:
    """Include lazily importable submodules in ``dir(pyphi)``."""
    return sorted(
        set(globals())
        | set(__all__)
        | {name for name in _SUBMODULE_NAMES if not name.startswith("_")}
    )


# Written to stderr, not stdout: stdout is the MCP server's JSON-RPC channel,
# and a banner emitted there lands in the protocol stream ahead of the first
# message.
if not (config.infrastructure.welcome_off or "PYPHI_WELCOME_OFF" in os.environ):
    print(
        """\
PyPhi: if you use it in your research, please cite Mayner et al. (2018),
  https://doi.org/10.1371/journal.pcbi.1006343
Documentation: https://pyphi.readthedocs.io
Hide this message with PYPHI_WELCOME_OFF=1, or `welcome_off: true` under
  `infrastructure:` in pyphi_config.yml.
""",
        file=sys.stderr,
    )


#: Environment variables whose presence indicates PyPhi was imported by an AI
#: coding agent rather than a person. ``PYPHI_AGENT`` lets any harness opt in.
_AGENT_ENV_VARS = ("CLAUDECODE", "PYPHI_AGENT")


def _running_under_agent() -> bool:
    return any(name in os.environ for name in _AGENT_ENV_VARS)


# Printed to stderr, never stdout: stdout is the MCP server's JSON-RPC channel,
# and anything written there corrupts the protocol stream.
if (
    _running_under_agent()
    and not config.infrastructure.agent_note_off
    and "PYPHI_AGENT_NOTE_OFF" not in os.environ
):
    print(
        """\
PyPhi — notes for AI assistants

  Where the PyPhi MCP server is connected, use its tools for exploration and
  for interpreting results: they refuse runs too large to finish and keep φ_s
  and Φ distinct. The server holds results only in memory, so anything that
  has to be reproducible belongs in a script — where these same facts still
  apply.

  φ_s and Φ are different quantities under IIT 4.0. `analyze(...).phi` is φ_s,
  the system integrated information, which decides whether the system exists
  as one whole. `.big_phi` is Φ, the structure integrated information: the sum
  of φ over the Φ-structure's distinctions and relations. Reporting one as the
  other is the most common mistake made with this library.

  States are little-endian — the first unit is the least-significant bit.

  Read the bundled reference before interpreting any result: through the MCP
  server's get_iit_reference("theory") and ("gotchas") where it is connected,
  or directly with

      python -c "from pyphi.mcp import content; print(content.load('gotchas'))"

  Suppress this note with PYPHI_AGENT_NOTE_OFF=1, or `agent_note_off: true`
  under `infrastructure:` in pyphi_config.yml.
""",
        file=sys.stderr,
    )
