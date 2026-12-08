import pytest

from pyphi import config
from test.conftest import IIT_4_CONFIG


@pytest.fixture(autouse=True)
def _pin_formalism():
    """Pin the complete IIT 4.0 (2023) preset for every test in this package.

    The synthetic distinctions used here carry hand-assigned φ, so the
    relation sums do not depend on the formalism that would have computed
    them, but they do depend on ``config.numerics.precision`` (histogram
    buckets, the tolerant comparisons) and must not follow the ambient
    default. Module-scoped fixtures that compute a real cause-effect
    structure pin the preset themselves.
    """
    with IIT_4_CONFIG, config.override(progress_bars=False, parallel=False):
        yield
