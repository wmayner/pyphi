"""Validation and scoped overrides of the global ``pyphi.config`` object."""

import pytest

import pyphi
from pyphi import config
from pyphi import examples


@config.override()
@pytest.mark.parametrize(
    "name,valid,invalid",
    [
        ("repr_verbosity", [0, 1, 2, 3, 4], [-1, 5]),
        ("parallel", [True, False], ["True", "False", "no", 0, 1]),
    ],
)
def test_config_validation(name, valid, invalid):
    for value in valid:
        setattr(config, name, value)

    for value in invalid:
        with pytest.raises(ValueError):
            setattr(config, name, value)


class TestParallelKwargs:
    def test_every_name_is_an_argument_of_map_fold(self):
        import inspect

        from pyphi.conf._helpers import PARALLEL_KWARGS
        from pyphi.parallel import map_fold

        assert set(PARALLEL_KWARGS) <= set(inspect.signature(map_fold).parameters)

    def test_user_override_beats_global_gate(self):
        from pyphi.conf import config
        from pyphi.conf._helpers import parallel_kwargs

        with config.override(parallel=False, progress_bars=False):
            kwargs = parallel_kwargs(
                {"parallel": True, "progress": True}, parallel=True, progress=True
            )
        assert kwargs["parallel"] is True
        assert kwargs["progress"] is True


def test_config_override_accepts_snapshot_directly():
    sub = examples.basic_substrate()
    with config.override(pyphi.iit3, precision=5):
        sia3 = pyphi.analyze(sub, (1, 0, 0), compute="sia")
    assert config.formalism.iit.version == "IIT_4_0_2026"
    with config.override(sia3.config):
        assert config.formalism.iit.version == "IIT_3_0"
        assert config.numerics.precision == 5
    with config.override(sia3.config, precision=7):
        assert config.formalism.iit.version == "IIT_3_0"
        assert config.numerics.precision == 7
