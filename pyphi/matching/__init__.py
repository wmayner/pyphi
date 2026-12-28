"""Perception and matching: how much of a system's structure a stimulus triggers.

Implements Mayner, Juel & Tononi (2024). In IIT, the content of an experience
is the cause-effect structure that a complex specifies in its current state.
A stimulus from the environment can trigger that state, and so be responsible
for part of the structure. The quantities of the paper are:

- the *triggering coefficient* t(x, m), how far a stimulus x caused the state
  of a mechanism m (:class:`TriggeringCoefficient`);
- *perceptual richness* P, the sum of the φ of a structure's distinctions and
  relations, each weighted by its triggering coefficient
  (:class:`Perception`);
- *perceptual differentiation* D_p, the same sum over all the structures that
  a sequence of stimuli triggers, in which a distinction or relation that
  several structures share counts once (:class:`Differentiation`);
- *matching* M, how much more perceptual differentiation is triggered by
  sequences of stimuli from an environment than by random sequences
  (:func:`exact_matching` and :func:`matching`).

An analysis has three steps. Choose the units of the system and of its sensory
interface (:class:`PerceptualSystem`, which has an example). Compute the
perception that each stimulus triggers (:meth:`.PerceptualSystem.perceptions`).
Then pass the perceptions to :func:`exact_matching` together with a *world*,
which is a dictionary of the probability of each stimulus in the environment.
:func:`segment`, :func:`point`, :func:`noise`, :func:`superpose` and
:func:`mixture` make worlds.

Equation and section numbers in this package refer to:

Mayner WGP, Juel BE, Tononi G (2024). Intrinsic meaning, perception, and
matching. arXiv:2412.21111.
"""

from .differentiation import Differentiation
from .environment import mixture
from .environment import noise
from .environment import point
from .environment import sample
from .environment import segment
from .environment import superpose
from .matching import ExactMatchingResult
from .matching import MatchingAnalysis
from .matching import MatchingResult
from .matching import exact_matching
from .matching import matching
from .perception import Perception
from .system import PerceptualSystem
from .triggered_tpm import TriggeredTPM
from .triggered_tpm import build_triggered_tpm
from .triggering import TriggeringCoefficient
from .triggering import triggering_coefficient

__all__ = [
    "Differentiation",
    "ExactMatchingResult",
    "MatchingAnalysis",
    "MatchingResult",
    "Perception",
    "PerceptualSystem",
    "TriggeredTPM",
    "TriggeringCoefficient",
    "build_triggered_tpm",
    "exact_matching",
    "matching",
    "mixture",
    "noise",
    "point",
    "sample",
    "segment",
    "superpose",
    "triggering_coefficient",
]
