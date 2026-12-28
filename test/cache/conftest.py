import pytest

from pyphi import cache


@pytest.fixture(autouse=True)
def only_the_usual_caches():
    """Take the caches that a test makes out of the list again."""
    before = dict(cache._caches)
    yield
    cache._caches.clear()
    cache._caches.update(before)
