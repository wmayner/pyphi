"""Pickle, deepcopy, and process-pool round-trips for unreachable states."""

import copy
import importlib
import pickle
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pytest

import pyphi.exceptions as exceptions_module
from pyphi.exceptions import StateUnreachableBackwardsError
from pyphi.exceptions import StateUnreachableError
from pyphi.exceptions import StateUnreachableForwardsError
from pyphi.exceptions import TransitionUnreachableError

_STATE = (1, 0)
_BEFORE = (0, 1)
_AFTER = (1, 0)
_CUSTOM = "custom unreachable detail"

# Default message, then a caller-supplied message, for each class.
_CASES = (
    (StateUnreachableError, (_STATE,)),
    (StateUnreachableError, (_STATE, _CUSTOM)),
    (StateUnreachableForwardsError, (_STATE,)),
    (StateUnreachableForwardsError, (_STATE, _CUSTOM)),
    (StateUnreachableBackwardsError, (_STATE,)),
    (StateUnreachableBackwardsError, (_STATE, _CUSTOM)),
    (TransitionUnreachableError, (_BEFORE, _AFTER)),
    (TransitionUnreachableError, (_BEFORE, _AFTER, _CUSTOM)),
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
    if isinstance(original, TransitionUnreachableError):
        assert isinstance(restored, TransitionUnreachableError)
        assert restored.before_state == original.before_state
        assert restored.after_state == original.after_state
        assert restored.state == original.after_state
    else:
        assert restored.state == _STATE


@pytest.mark.parametrize(("cls", "args"), _CASES)
@pytest.mark.parametrize("protocol", [4, pickle.HIGHEST_PROTOCOL])
def test_unreachable_error_pickle_round_trip(cls, args, protocol):
    original = cls(*args)
    restored = pickle.loads(pickle.dumps(original, protocol=protocol))
    _assert_same(original, restored)
    twice = pickle.loads(pickle.dumps(restored, protocol=protocol))
    _assert_same(original, twice)


@pytest.mark.parametrize(("cls", "args"), _CASES)
def test_unreachable_error_deepcopy_round_trip(cls, args):
    original = cls(*args)
    cloned = copy.deepcopy(original)
    _assert_same(original, cloned)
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


def test_reducer_runs_from_python():
    """Call ``__reduce__`` and the reconstructor directly.

    ``pickle`` invokes them from C, which coverage does not always trace.
    """
    for cls, args in _CASES:
        original = cls(*args)
        function, arguments, attributes = original.__reduce__()
        restored = function(*arguments)
        restored.__setstate__(attributes)
        _assert_same(original, restored)


def test_exception_definitions_rerun_under_coverage():
    """Re-execute the module body while coverage is active.

    The test runner imports PyPhi before coverage starts, so class and
    function definition lines are otherwise absent from the measurement.
    This test is last: reloading replaces the classes on the module.
    """
    importlib.reload(exceptions_module)
