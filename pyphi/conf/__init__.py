"""PyPhi's settings: the ``pyphi.config`` object, the presets and the option classes.

``pyphi.config`` holds the options that are in effect. They are in three groups,
or layers:

- ``formalism`` (:class:`~pyphi.conf.FormalismConfig`): what is computed, that
  is, the version of IIT, its measures and partitions, and how ties are
  resolved.
- ``infrastructure`` (:class:`~pyphi.conf.InfrastructureConfig`): how PyPhi
  runs, that is, speed, memory, printed output and checks.
- ``numerics`` (:class:`~pyphi.conf.NumericsConfig`): how close two numbers must
  be to count as equal.

An option can be read by its name, set by assignment, or changed for one block
of code::

    pyphi.config.precision
    pyphi.config.progress_bars = False
    with pyphi.config.override(parallel=True):
        analysis = pyphi.analyze(substrate, state)

The presets :data:`~pyphi.conf.presets.iit3`,
:data:`~pyphi.conf.presets.iit4_2023` and :data:`~pyphi.conf.presets.iit4_2026`
hold the settings of each version of IIT. Each result records the settings that
it was computed with as a :class:`~pyphi.conf.ConfigSnapshot`.

If the working directory has a file called ``pyphi_config.yml`` when PyPhi is
imported, the options in it are applied.

See :doc:`/howto/configure` for a guide and :doc:`/reference/configuration` for
every option.
"""

from __future__ import annotations

from pathlib import Path

from pyphi.conf._field_routing import FIELD_TO_LAYER
from pyphi.conf._field_routing import FILE_VERSION_ADVICE
from pyphi.conf._field_routing import ConfigurationError
from pyphi.conf._field_routing import UnregisteredValueError
from pyphi.conf._global import _GlobalConfig
from pyphi.conf._helpers import fallback
from pyphi.conf._helpers import parallel_kwargs
from pyphi.conf._helpers import reject_unknown_kwargs
from pyphi.conf.formalism import ActualCausationConfig
from pyphi.conf.formalism import FormalismConfig
from pyphi.conf.formalism import IITConfig
from pyphi.conf.infrastructure import InfrastructureConfig
from pyphi.conf.numerics import NumericsConfig
from pyphi.conf.presets import iit3
from pyphi.conf.presets import iit4_2023
from pyphi.conf.presets import iit4_2026
from pyphi.conf.snapshot import ConfigSnapshot

PYPHI_USER_CONFIG_PATH = Path("pyphi_config.yml")


config: _GlobalConfig = _GlobalConfig()


def _config_file_error(
    error: ConfigurationError, *, combination: bool = False
) -> ConfigurationError:
    """Return ``error`` with a message that says it comes from ``pyphi_config.yml``.

    Used for errors raised while ``import pyphi`` applies the file.
    ``combination`` marks an error about options that do not agree. Its message
    also says how to select a version of IIT in the file.
    """
    message = f"{PYPHI_USER_CONFIG_PATH.resolve()} is not a valid configuration: {error}"
    if combination and not isinstance(error, UnregisteredValueError):
        message += " " + FILE_VERSION_ADVICE
    return type(error)(message)


_USER_CONFIG_CHANGED: bool = False
_default_snapshot = config.snapshot()
try:
    config.load_yaml(PYPHI_USER_CONFIG_PATH)
except FileNotFoundError:
    pass
except ConfigurationError as error:
    raise _config_file_error(error) from None
else:
    _USER_CONFIG_CHANGED = config.snapshot() != _default_snapshot


__all__ = [
    "FIELD_TO_LAYER",
    "PYPHI_USER_CONFIG_PATH",
    "ActualCausationConfig",
    "ConfigSnapshot",
    "ConfigurationError",
    "FormalismConfig",
    "IITConfig",
    "InfrastructureConfig",
    "NumericsConfig",
    "config",
    "fallback",
    "iit3",
    "iit4_2023",
    "iit4_2026",
    "parallel_kwargs",
    "reject_unknown_kwargs",
]
