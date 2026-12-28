# pyright: strict
# metrics/__init__.py
"""Measures of difference and information that φ values are computed with.

:mod:`pyphi.measures.distribution` compares probability distributions, and
explains how to add a measure. :mod:`pyphi.measures.ces` compares cause-effect
structures, as IIT 3.0 does.
"""

from . import ces
from . import distribution

__all__ = ["ces", "distribution"]
