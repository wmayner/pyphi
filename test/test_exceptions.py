"""Where PyPhi's exceptions are, and copying them or sending them between processes."""

import copy
import inspect
import pickle
import re
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from multiprocessing import get_context
from pathlib import Path

import pytest

import pyphi
import pyphi.exceptions
import pyphi.warnings
from pyphi.cost import _LimitReached
from pyphi.exceptions import BoundViolationError
from pyphi.exceptions import StateUnreachableBackwardsError
from pyphi.exceptions import StateUnreachableError
from pyphi.exceptions import StateUnreachableForwardsError
from pyphi.exceptions import TransitionUnreachableError
from pyphi.exceptions import UnresolvedCompositionError
from pyphi.exceptions import WorkLimitExceeded
from pyphi.formalism.actual_causation._probability import _Underflow
from pyphi.formalism.iit4.bounds import UpperBound
from pyphi.models.distinctions import ResolvedDistinctions

_STATE = (1, 0)
_BEFORE = (0, 1)
_AFTER = (1, 0)
_CUSTOM = "custom unreachable detail"
_BOUND = UpperBound(
    value=1.0,
    certified=True,
    assumptions=("binary units",),
    citation="test",
)

# Default and custom-argument cases for every PyPhi exception with a custom __init__.
_CASES: tuple[tuple[type[BaseException], tuple[object, ...]], ...] = (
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
    (BoundViolationError, ("system", 1.5, _BOUND)),
    (_Underflow, (Decimal("1e-400"),)),
    (_LimitReached, ()),
    (_LimitReached, (42,)),
    (WorkLimitExceeded, ("concrete relations", 120, 100, "Set max_degree.")),
    (UnresolvedCompositionError, (ResolvedDistinctions(resolution_method="greedy"),)),
)


def test_the_errors_page_has_every_exception_of_the_modules_it_names():
    page = (Path(__file__).parents[1] / "docs/reference/errors.md").read_text("utf-8")
    classes = {
        name
        for module in (pyphi.exceptions, pyphi.warnings)
        for name, cls in inspect.getmembers(module, inspect.isclass)
        if issubclass(cls, Exception)
    }
    assert classes - set(re.findall(r"`(\w+)`", page)) == set()
    # Each term of the page is a class or the text of a message.
    assert set(re.findall(r"^`(\w+)`$", page, re.MULTILINE)) - classes == set()


def _raise_exception(cls: type[BaseException], args: tuple[object, ...]) -> None:
    """Raise ``cls(*args)`` in a worker.

    Defined at module level so ``ProcessPoolExecutor`` can import it under
    the ``spawn`` start method used on macOS and Windows.
    """
    raise cls(*args)


def _assert_same(original: BaseException, restored: BaseException) -> None:
    assert type(restored) is type(original)
    assert restored.args == original.args
    assert str(restored) == str(original)
    assert restored.__dict__ == original.__dict__
    assert getattr(restored, "__notes__", None) == getattr(original, "__notes__", None)
    if isinstance(original, TransitionUnreachableError):
        assert isinstance(restored, TransitionUnreachableError)
        assert restored.before_state == original.before_state
        assert restored.after_state == original.after_state
        assert restored.state == original.after_state
    elif isinstance(original, StateUnreachableError):
        assert isinstance(restored, StateUnreachableError)
        assert restored.state == _STATE


@pytest.mark.parametrize(("cls", "args"), _CASES)
@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_custom_exception_pickle_round_trip(cls, args, protocol):
    original = cls(*args)
    original.add_note("worker context")
    restored = pickle.loads(pickle.dumps(original, protocol=protocol))
    _assert_same(original, restored)
    twice = pickle.loads(pickle.dumps(restored, protocol=protocol))
    _assert_same(original, twice)


@pytest.mark.parametrize(("cls", "args"), _CASES)
def test_custom_exception_copy_round_trip(cls, args):
    original = cls(*args)
    original.add_note("worker context")
    shallow = copy.copy(original)
    _assert_same(original, shallow)
    cloned = copy.deepcopy(original)
    _assert_same(original, cloned)
    assert cloned.__notes__ is not original.__notes__
    _assert_same(original, copy.deepcopy(cloned))


def test_custom_exceptions_survive_process_pool():
    """Each custom-init exception survives a spawned worker without breaking the pool."""
    context = get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        for cls, args in _CASES:
            original = cls(*args)
            with pytest.raises(cls) as caught:
                pool.submit(_raise_exception, cls, args).result()
            _assert_same(original, caught.value)
            assert pool.submit(len, (1, 2, 3)).result() == 3


def test_every_loaded_custom_init_exception_is_tested():
    """Guard against adding a custom-``__init__`` exception without pickle coverage."""
    seen: set[type[BaseException]] = set()
    stack = list(BaseException.__subclasses__())
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        stack.extend(cls.__subclasses__())

    custom_init = {
        cls
        for cls in seen
        if cls.__module__.startswith("pyphi") and "__init__" in cls.__dict__
    }
    tested = {cls for cls, _ in _CASES}
    assert custom_init <= tested


def test_unresolved_composition_error_selection_message():
    """selection=True must not tell the user to set allow_greedy_composition=True."""
    distinctions = ResolvedDistinctions(resolution_method="greedy")
    with (
        pyphi.config.override(allow_greedy_composition=True),
        pytest.raises(UnresolvedCompositionError) as exc_info,
    ):
        distinctions.check_composition(selection=True)
    exc = exc_info.value
    assert exc.selection is True
    assert "does not apply" in str(exc)
    restored = pickle.loads(pickle.dumps(exc))
    assert restored.selection is True
    assert str(restored) == str(exc)

    with (
        pyphi.config.override(allow_greedy_composition=False),
        pytest.raises(UnresolvedCompositionError) as exc_info_report,
    ):
        distinctions.check_composition(selection=False)
    assert exc_info_report.value.selection is False
    assert "allow_greedy_composition=True" in str(exc_info_report.value)
    assert "does not apply" not in str(exc_info_report.value)
