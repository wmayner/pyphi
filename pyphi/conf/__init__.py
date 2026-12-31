"""PyPhi's settings: the ``pyphi.config`` object, the options, and the presets.

``pyphi.config`` has an attribute for each option. An option can be read by its name, set
by assignment, or changed for one block of code::

    pyphi.config.precision
    pyphi.config.progress_bars = False
    with pyphi.config.override(parallel=True):
        analysis = pyphi.analyze(substrate, state)

The presets :data:`~pyphi.conf.presets.iit3`,
:data:`~pyphi.conf.presets.iit4_2023`, and :data:`~pyphi.conf.presets.iit4_2026`
hold the settings of each version of IIT. Each result records the settings that
it was computed with as a :class:`~pyphi.conf.settings.Settings` object.

If the working directory has a file called ``pyphi_config.yml`` when PyPhi is
imported, the options in it are applied.

See :doc:`/howto/configure` for a guide and :doc:`/reference/configuration` for
every option.
"""

from __future__ import annotations

from pathlib import Path

from pyphi.conf._config import Config
from pyphi.conf._helpers import fallback
from pyphi.conf._helpers import parallel_kwargs
from pyphi.conf._helpers import reject_unknown_kwargs
from pyphi.conf.presets import iit3
from pyphi.conf.presets import iit4_2023
from pyphi.conf.presets import iit4_2026
from pyphi.conf.settings import Settings
from pyphi.exceptions import ConfigurationError

PYPHI_USER_CONFIG_PATH = Path("pyphi_config.yml")

config = Config()

__all__ = [
    "PYPHI_USER_CONFIG_PATH",
    "Config",
    "ConfigurationError",
    "Settings",
    "config",
    "fallback",
    "iit3",
    "iit4_2023",
    "iit4_2026",
    "parallel_kwargs",
    "reject_unknown_kwargs",
]
