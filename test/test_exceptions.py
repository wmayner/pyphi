"""Pickle, deepcopy, and process-pool round-trips for unreachable states."""

import copy
import pickle
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pytest

from pyphi.exceptions import StateUnreachableBackwardsError
from pyphi.exceptions import StateUnreachableError
from pyphi.exceptions import StateUnreachableForwardsError
from pyphi.exceptions import TransitionUnreachableError

_STATE = (1, 0)
_BEFORE = (0, 1)
_AFTER = (1, 0)
_CUSTOM = "custom unreachable detail"

# Default message, caller-supplied message, and empty message for each class.
_CASES = (
    (StateUnreachableError, (_STATE,)),
    (StateUnreachableError, (_STATE, _CUSTOM)),
    (StateUnreachableError, (_STATE, "")),
    (StateUnreachableForwardsError, (_STATE,)),
    (StateUnreachableForwardsError, (_STATE, _CUSTOM)),
    (StateUnreachableBackwardsError, (_STATE,)),
    (StateUnreachableBackwardsError, (_STATE, _CUSTOM)),
    (TransitionUnreachableError, (_BEFORE, _AFTER)),
    (TransitionUnreachableError, (_BEFORE, _AFTER, _CUSTOM)),
    (TransitionUnreachableError, (_BEFORE, _AFTER, "")),
)


def _raise_unreachable(cls: type[BaseException], args: tuple[object, ...]) -> None:
    """Raise ``cls(*args)`` in a worker.

    Defined at module level so ``ProcessPoolExecutor`` can import it under
    the ``spawn`` start method used on macOS and Windows.
    """
    raise cls(*args)


def _assert_same(original: BaseException, restored: BaseException) -> None:
    assert type(restored) is type(original)
    assert restored.args == original.args
    assert str(restored) == str(original)
    assert restored.state == original.state
    assert getattr(restored, "__notes__", None) == getattr(original, "__notes__", None)
    if isinstance(original, TransitionUnreachableError):
        assert isinstance(restored, TransitionUnreachableError)
        assert restored.before_state == original.before_state
        assert restored.after_state == original.after_state
        assert restored.state == original.after_state
    else:
        assert restored.state == _STATE


@pytest.mark.parametrize(("cls", "args"), _CASES)
@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_unreachable_error_pickle_round_trip(cls, args, protocol):
    original = cls(*args)
    original.add_note("worker context")
    restored = pickle.loads(pickle.dumps(original, protocol=protocol))
    _assert_same(original, restored)
    twice = pickle.loads(pickle.dumps(restored, protocol=protocol))
    _assert_same(original, twice)


@pytest.mark.parametrize(("cls", "args"), _CASES)
def test_unreachable_error_copy_round_trip(cls, args):
    original = cls(*args)
    original.add_note("worker context")
    shallow = copy.copy(original)
    _assert_same(original, shallow)
    cloned = copy.deepcopy(original)
    _assert_same(original, cloned)
    assert cloned.__notes__ is not original.__notes__
    _assert_same(original, copy.deepcopy(cloned))


def test_unreachable_errors_survive_process_pool():
    """Each class can be raised in a spawned worker without breaking the pool."""
    context = get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        for cls, args in _CASES:
            original = cls(*args)
            with pytest.raises(cls) as caught:
                pool.submit(_raise_unreachable, cls, args).result()
            _assert_same(original, caught.value)
            assert pool.submit(len, (1, 2, 3)).result() == 3
