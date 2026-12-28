import numpy as np

import pyphi
from pyphi.labels import UnitLabels
from pyphi.substrate import Substrate
from pyphi.system import System

standard = pyphi.examples.basic_substrate
s = pyphi.examples.basic_system
s_state = pyphi.examples.basic_state()


def s_empty():
    net = standard()
    return System(net, s_state, subset=())


def s_single():
    net = standard()
    return System(net, s_state, subset=(1,))


def subsys_n0n2():
    net = standard()
    return System(net, s_state, subset=(0, 2))


def subsys_n1n2():
    net = standard()
    return System(net, s_state, subset=(1, 2))


def s_complete():
    net = standard(cm=None)
    return System(net, s_state, subset=range(net.size))


def noised():
    # fmt: off
    tpm = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.8],
        [0.7, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.2, 0.8, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 0.3],
        [0.1, 1.0, 0.0],
    ])
    cm = np.array([
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
    ])
    # fmt: on
    return Substrate(tpm, cm=cm)


def s_noised():
    n = noised()
    state = (1, 0, 0)
    return System(n, state, subset=range(n.size))


def noisy_selfloop_single():
    net = pyphi.examples.basic_noisy_selfloop_substrate()
    state = (1, 0, 0)
    return System(net, state, subset=(1,))


s_about_to_be_on = (0, 1, 1)
s_just_turned_on = (1, 0, 0)
s_all_off = (0, 0, 0)


def simple(cm=False):
    """Simple 'AND' substrate.

    Diagram:

    |           +~~~~~~~+
    |    +~~~~~~+   A   |<~~~~+
    |    | +~~~>| (AND) +~~~+ |
    |    | |    +~~~~~~~+   | |
    |    | |                | |
    |    v |                v |
    |  +~+~+~~~~+      +~~~~~~+~+
    |  |   B    |<~~~~~+    C   |
    |  | (OFF)  +~~~~~>|  (OFF) |
    |  +~~~~~~~~+      +~~~~~~~~+

    TPM:

    +~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~+
    |  Previous state ~~> Current state |
    |~~~~~~~~~~~~~~~~~~+~~~~~~~~~~~~~~~~|
    |      A, B, C     |    A, B, C     |
    |~~~~~~~~~~~~~~~~~~+~~~~~~~~~~~~~~~~|
    |     {0, 0, 0}    |   {0, 0, 0}    |
    |     {0, 0, 1}    |   {0, 0, 0}    |
    |     {0, 1, 0}    |   {0, 0, 0}    |
    |     {0, 1, 1}    |   {1, 0, 0}    |
    |     {1, 0, 0}    |   {0, 0, 0}    |
    |     {1, 0, 1}    |   {0, 0, 0}    |
    |     {1, 1, 0}    |   {0, 0, 0}    |
    |     {1, 1, 1}    |   {0, 0, 0}    |
    +~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~+
    """
    # fmt: off
    tpm = np.array([
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [1, 0, 0],
        [0, 0, 0],
    ])
    # fmt: on
    if cm is False:
        cm = None
    return Substrate(tpm, cm=cm)


def simple_subsys_all_off():
    net = simple()
    return System(net, s_all_off, subset=range(net.size))


def simple_subsys_all_a_just_on():
    net = simple()
    a_just_turned_on = (1, 0, 0)
    return System(net, a_just_turned_on, subset=range(net.size))


def big(cm=None):
    """Return a large substrate."""
    # fmt: off
    tpm = np.array([
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 1, 1],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1],
        [0, 1, 1, 1, 1],
        [1, 0, 0, 0, 1],
        [1, 1, 0, 1, 1],
        [1, 0, 0, 1, 1],
        [1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [1, 0, 0, 0, 0],
        [1, 1, 1, 1, 0],
        [1, 0, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 1, 0, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 0, 0, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
    ])
    # fmt: on
    return Substrate(tpm, cm=cm)


def big_subsys_all():
    """Return the system associated with ``big``."""
    net = big()
    state = (1,) * 5
    return System(net, state, subset=range(net.size))


big_subsys_all_complete = big_subsys_all


def big_subsys_0_thru_3():
    """Return a system consisting of the first 4 nodes of ``big``."""
    net = big()
    state = (1,) * 5
    return System(net, state, subset=range(net.size)[:-1])


def reducible(cm=False):
    tpm = np.zeros([2] * 2 + [2])
    if cm is False:
        cm = np.array([[1, 0], [0, 1]])
    r = Substrate(tpm, cm=cm)
    state = (0, 0)
    # Return the full system
    return System(r, state, subset=range(r.size))


def rule30(cm=False):
    # fmt: off
    tpm = np.array([
        [0, 0, 0, 0, 0],
        [1, 1, 0, 0, 1],
        [1, 1, 1, 0, 0],
        [1, 0, 1, 0, 1],
        [0, 1, 1, 1, 0],
        [1, 0, 1, 1, 1],
        [1, 1, 0, 1, 0],
        [1, 0, 0, 1, 1],
        [0, 0, 1, 1, 1],
        [1, 1, 1, 1, 0],
        [1, 1, 0, 1, 1],
        [1, 0, 0, 1, 0],
        [0, 1, 1, 0, 1],
        [1, 0, 1, 0, 0],
        [1, 1, 0, 0, 1],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 1, 1],
        [0, 1, 0, 1, 1],
        [0, 1, 1, 1, 1],
        [0, 0, 1, 1, 1],
        [1, 1, 1, 0, 1],
        [0, 0, 1, 0, 1],
        [0, 1, 0, 0, 1],
        [0, 0, 0, 0, 1],
        [1, 0, 1, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 0, 1, 0],
        [0, 0, 0, 1, 0],
        [1, 1, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ])
    if cm is False:
        cm = np.array([
            [1, 1, 0, 0, 1],
            [1, 1, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 1, 1],
            [1, 0, 0, 1, 1],
        ])
    # fmt: on
    rule30 = Substrate(tpm, cm=cm)
    all_off = (0, 0, 0, 0, 0)
    return System(rule30, all_off, subset=range(rule30.size))


def trivial():
    """Single-node substrate with a self-loop."""
    tpm = np.array([[1], [1]])
    cm = np.array([[1]])
    net = Substrate(tpm, cm=cm)
    state = (1,)
    return System(net, state, subset=range(net.size))


def eight_node(cm=False):
    """Eight-node substrate."""
    # fmt: off
    tpm = np.array([
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 1],
        [1, 1, 1, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 1],
        [0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0, 1],
        [1, 0, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0, 1],
        [0, 1, 1, 1, 0, 0, 0, 0],
        [0, 1, 1, 1, 0, 0, 0, 1],
        [1, 1, 0, 1, 0, 0, 0, 0],
        [1, 0, 0, 1, 0, 0, 0, 1],
        [0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 1],
        [1, 0, 0, 1, 0, 0, 0, 0],
        [1, 1, 0, 1, 0, 0, 0, 1],
        [0, 1, 0, 1, 0, 0, 0, 0],
        [0, 1, 0, 1, 0, 0, 0, 1],
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 0, 1, 1, 0, 0, 0, 1],
        [0, 0, 1, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 0, 0, 1],
        [1, 0, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0, 1],
        [0, 1, 1, 0, 1, 0, 0, 0],
        [0, 1, 1, 0, 1, 0, 0, 1],
        [1, 1, 0, 0, 1, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0, 1],
        [0, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 1],
        [1, 0, 0, 0, 1, 0, 0, 0],
        [1, 1, 0, 0, 1, 0, 0, 1],
        [0, 1, 0, 0, 1, 0, 0, 0],
        [0, 1, 0, 0, 1, 0, 0, 1],
        [1, 1, 1, 0, 1, 0, 0, 0],
        [1, 0, 1, 0, 1, 0, 0, 1],
        [0, 0, 1, 0, 1, 0, 0, 0],
        [0, 0, 1, 0, 1, 0, 0, 1],
        [1, 0, 1, 0, 1, 0, 0, 0],
        [1, 1, 1, 0, 1, 0, 0, 1],
        [0, 1, 1, 1, 1, 0, 0, 0],
        [0, 1, 1, 1, 1, 0, 0, 1],
        [1, 1, 0, 1, 1, 0, 0, 0],
        [1, 0, 0, 1, 1, 0, 0, 1],
        [0, 0, 0, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 1, 0, 1],
        [1, 0, 0, 1, 1, 1, 0, 0],
        [1, 1, 0, 1, 1, 1, 0, 1],
        [0, 1, 0, 1, 1, 1, 0, 0],
        [0, 1, 0, 1, 1, 1, 0, 1],
        [1, 1, 1, 1, 1, 1, 0, 0],
        [1, 0, 1, 1, 1, 1, 0, 1],
        [0, 0, 1, 1, 0, 1, 0, 0],
        [0, 0, 1, 1, 0, 1, 0, 1],
        [1, 0, 1, 1, 0, 1, 0, 0],
        [1, 1, 1, 1, 0, 1, 0, 1],
        [0, 1, 1, 0, 0, 1, 0, 0],
        [0, 1, 1, 0, 0, 1, 0, 1],
        [1, 1, 0, 0, 0, 1, 0, 0],
        [1, 0, 0, 0, 0, 1, 0, 1],
        [0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 1],
        [1, 0, 0, 0, 0, 1, 0, 0],
        [1, 1, 0, 0, 0, 1, 0, 1],
        [0, 1, 0, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0, 1, 0, 1],
        [1, 1, 1, 0, 0, 1, 0, 0],
        [1, 0, 1, 0, 0, 1, 0, 1],
        [0, 0, 1, 0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0, 1, 0, 1],
        [1, 0, 1, 0, 0, 1, 0, 0],
        [1, 1, 1, 0, 0, 1, 0, 1],
        [0, 1, 1, 1, 0, 1, 0, 0],
        [0, 1, 1, 1, 0, 1, 0, 1],
        [1, 1, 0, 1, 0, 1, 0, 0],
        [1, 0, 0, 1, 0, 1, 0, 1],
        [0, 0, 0, 1, 0, 1, 0, 0],
        [0, 0, 0, 1, 0, 1, 0, 1],
        [1, 0, 0, 1, 0, 1, 0, 0],
        [1, 1, 0, 1, 0, 1, 0, 1],
        [0, 1, 0, 1, 0, 1, 0, 0],
        [0, 1, 0, 1, 0, 1, 0, 1],
        [1, 1, 1, 1, 0, 1, 0, 0],
        [1, 0, 1, 1, 0, 1, 0, 1],
        [0, 0, 1, 1, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 1, 0, 1],
        [1, 0, 1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1, 0, 1],
        [0, 1, 1, 0, 1, 1, 0, 0],
        [0, 1, 1, 0, 1, 1, 0, 1],
        [1, 1, 0, 0, 1, 1, 0, 0],
        [1, 0, 0, 0, 1, 1, 0, 1],
        [0, 0, 0, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 1, 1, 1, 1],
        [1, 0, 0, 0, 1, 1, 1, 0],
        [1, 1, 0, 0, 1, 1, 1, 1],
        [0, 1, 0, 0, 1, 1, 1, 0],
        [0, 1, 0, 0, 1, 1, 1, 1],
        [1, 1, 1, 0, 1, 1, 1, 0],
        [1, 0, 1, 0, 1, 1, 1, 1],
        [0, 0, 1, 0, 1, 1, 1, 0],
        [0, 0, 1, 0, 1, 1, 1, 1],
        [1, 0, 1, 0, 1, 1, 1, 0],
        [1, 1, 1, 0, 1, 1, 1, 1],
        [0, 1, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 0, 1, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 1, 1],
        [0, 0, 0, 1, 1, 0, 1, 0],
        [0, 0, 0, 1, 1, 0, 1, 1],
        [1, 0, 0, 1, 1, 0, 1, 0],
        [1, 1, 0, 1, 1, 0, 1, 1],
        [0, 1, 0, 1, 1, 0, 1, 0],
        [0, 1, 0, 1, 1, 0, 1, 1],
        [1, 1, 1, 1, 1, 0, 1, 0],
        [1, 0, 1, 1, 1, 0, 1, 1],
        [0, 0, 1, 1, 0, 0, 1, 0],
        [0, 0, 1, 1, 0, 0, 1, 1],
        [1, 0, 1, 1, 0, 0, 1, 0],
        [1, 1, 1, 1, 0, 0, 1, 1],
        [0, 1, 1, 0, 0, 0, 1, 0],
        [0, 1, 1, 0, 0, 0, 1, 1],
        [1, 1, 0, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0, 1, 1],
        [1, 0, 0, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 0, 1, 1],
        [0, 1, 0, 0, 0, 0, 1, 0],
        [1, 1, 0, 0, 0, 0, 1, 1],
        [1, 1, 1, 0, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 0, 1, 1],
        [0, 0, 1, 0, 0, 0, 1, 0],
        [1, 0, 1, 0, 0, 0, 1, 1],
        [1, 0, 1, 0, 0, 0, 1, 0],
        [0, 1, 1, 0, 0, 0, 1, 1],
        [0, 1, 1, 1, 0, 0, 1, 0],
        [1, 1, 1, 1, 0, 0, 1, 1],
        [1, 1, 0, 1, 0, 0, 1, 0],
        [0, 0, 0, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 0, 0, 1, 0],
        [1, 0, 0, 1, 0, 0, 1, 1],
        [1, 0, 0, 1, 0, 0, 1, 0],
        [0, 1, 0, 1, 0, 0, 1, 1],
        [0, 1, 0, 1, 0, 0, 1, 0],
        [1, 1, 0, 1, 0, 0, 1, 1],
        [1, 1, 1, 1, 0, 0, 1, 0],
        [0, 0, 1, 1, 0, 0, 1, 1],
        [0, 0, 1, 1, 1, 0, 1, 0],
        [1, 0, 1, 1, 1, 0, 1, 1],
        [1, 0, 1, 1, 1, 0, 1, 0],
        [0, 1, 1, 1, 1, 0, 1, 1],
        [0, 1, 1, 0, 1, 0, 1, 0],
        [1, 1, 1, 0, 1, 0, 1, 1],
        [1, 1, 0, 0, 1, 0, 1, 0],
        [0, 0, 0, 0, 1, 0, 1, 1],
        [0, 0, 0, 0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1, 0, 1, 1],
        [1, 0, 0, 0, 1, 0, 1, 0],
        [0, 1, 0, 0, 1, 0, 1, 1],
        [0, 1, 0, 0, 1, 0, 1, 0],
        [1, 1, 0, 0, 1, 0, 1, 1],
        [1, 1, 1, 0, 1, 0, 1, 0],
        [0, 0, 1, 0, 1, 0, 1, 1],
        [0, 0, 1, 0, 1, 0, 1, 0],
        [1, 0, 1, 0, 1, 0, 1, 1],
        [1, 0, 1, 0, 1, 0, 1, 0],
        [0, 1, 1, 0, 1, 0, 1, 1],
        [0, 1, 1, 1, 1, 0, 1, 0],
        [1, 1, 1, 1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1, 0, 1, 0],
        [0, 0, 0, 1, 1, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1, 0],
        [1, 0, 0, 1, 1, 1, 1, 1],
        [1, 0, 0, 1, 1, 1, 1, 0],
        [0, 1, 0, 1, 1, 1, 1, 1],
        [0, 1, 0, 1, 1, 1, 1, 0],
        [1, 1, 0, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 1, 1],
        [0, 0, 1, 1, 0, 1, 1, 0],
        [1, 0, 1, 1, 0, 1, 1, 1],
        [1, 0, 1, 1, 0, 1, 1, 0],
        [0, 1, 1, 1, 0, 1, 1, 1],
        [0, 1, 1, 0, 0, 1, 1, 0],
        [1, 1, 1, 0, 0, 1, 1, 1],
        [1, 1, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 1, 1],
        [0, 0, 0, 0, 0, 1, 1, 1],
        [1, 0, 0, 0, 0, 1, 1, 0],
        [1, 0, 0, 0, 0, 1, 1, 1],
        [0, 1, 0, 0, 0, 1, 1, 0],
        [0, 1, 0, 0, 0, 1, 1, 1],
        [1, 1, 0, 0, 0, 1, 1, 0],
        [1, 1, 1, 0, 0, 1, 1, 1],
        [0, 0, 1, 0, 0, 1, 1, 0],
        [0, 0, 1, 0, 0, 1, 1, 1],
        [1, 0, 1, 0, 0, 1, 1, 0],
        [1, 0, 1, 0, 0, 1, 1, 1],
        [0, 1, 1, 0, 0, 1, 1, 0],
        [0, 1, 1, 1, 0, 1, 1, 1],
        [1, 1, 1, 1, 0, 1, 1, 0],
        [1, 1, 0, 1, 0, 1, 1, 1],
        [0, 0, 0, 1, 0, 1, 1, 0],
        [0, 0, 0, 1, 0, 1, 1, 1],
        [1, 0, 0, 1, 0, 1, 1, 0],
        [1, 0, 0, 1, 0, 1, 1, 1],
        [0, 1, 0, 1, 0, 1, 1, 0],
        [0, 1, 0, 1, 0, 1, 1, 1],
        [1, 1, 0, 1, 0, 1, 1, 0],
        [1, 1, 1, 1, 0, 1, 1, 1],
        [0, 0, 1, 1, 0, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 1, 1],
        [1, 0, 1, 1, 1, 1, 1, 0],
        [1, 0, 1, 1, 1, 1, 1, 1],
        [0, 1, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 0, 1, 1, 1, 1],
        [1, 1, 1, 0, 1, 1, 1, 0],
        [1, 1, 0, 0, 1, 1, 1, 1],
        [0, 0, 0, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 1, 1, 0, 1],
        [1, 0, 0, 0, 1, 1, 0, 0],
        [1, 0, 0, 0, 1, 1, 0, 1],
        [0, 1, 0, 0, 1, 1, 0, 0],
        [0, 1, 0, 0, 1, 1, 0, 1],
        [1, 1, 0, 0, 1, 1, 0, 0],
        [1, 1, 1, 0, 1, 1, 0, 1],
        [0, 0, 1, 0, 1, 1, 0, 0],
        [0, 0, 1, 0, 1, 1, 0, 1],
        [1, 0, 1, 0, 1, 1, 0, 0],
        [1, 0, 1, 0, 1, 1, 0, 1],
        [0, 1, 1, 0, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 0, 1],
        [1, 1, 1, 1, 1, 1, 0, 0],
        [1, 1, 0, 1, 1, 1, 0, 1],
        [0, 0, 0, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 1],
        [1, 0, 0, 1, 1, 0, 0, 0],
        [1, 0, 0, 1, 1, 0, 0, 1],
        [0, 1, 0, 1, 1, 0, 0, 0],
        [0, 1, 0, 1, 1, 0, 0, 1],
        [1, 1, 0, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0, 1],
        [0, 0, 1, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 1],
        [1, 0, 1, 1, 0, 0, 0, 0],
        [1, 0, 1, 1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0, 0, 0, 0],
        [0, 1, 1, 0, 0, 0, 0, 1],
        [1, 1, 1, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ])
    if cm is False:
        cm = np.array([
            [1, 1, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 0, 0, 0],
            [0, 0, 1, 1, 1, 0, 0, 0],
            [0, 0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 1, 1],
        ])
    # fmt: on
    return Substrate(tpm, cm=cm)


def eights():
    net = eight_node()
    state = [0] * 8
    return System(net, state, subset=range(net.size))


def eights_complete():
    net = eight_node(cm=None)
    state = [0] * 8
    return System(net, state, subset=range(net.size))


def eight_node_sbs(cm=False):
    tpm = [[1] + ([0] * 255)] * 256
    # fmt: off
    if cm is False:
        cm = np.array([
            [1, 1, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 0, 0, 0],
            [0, 0, 1, 1, 1, 0, 0, 0],
            [0, 0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 1, 1],
        ])
    # fmt: on
    return Substrate(tpm, cm=cm)


def rule152(cm=False):
    # fmt: off
    tpm = np.array([
        [0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [1, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 1, 0],
        [0, 1, 0, 1, 0],
        [1, 1, 0, 1, 0],
        [0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0],
        [0, 0, 1, 0, 1],
        [0, 0, 1, 0, 0],
        [0, 1, 1, 0, 1],
        [1, 1, 1, 0, 0],
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 1],
        [0, 0, 1, 0, 0],
        [1, 0, 1, 0, 1],
        [1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0],
        [1, 1, 0, 0, 1],
        [1, 0, 0, 1, 0],
        [0, 1, 0, 1, 1],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 1, 1],
        [1, 0, 1, 1, 0],
        [0, 0, 1, 1, 1],
        [0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
    ])
    if cm is False:
        cm = np.array([
            [1, 1, 0, 0, 1],
            [1, 1, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 1, 1],
            [1, 0, 0, 1, 1],
        ])
    # fmt: on
    return Substrate(tpm, cm=cm)


def rule152_s():
    net = rule152()
    state = [0] * 5
    return System(net, state, subset=range(net.size))


def rule152_s_complete():
    net = rule152(cm=None)
    state = [0] * 5
    return System(net, state, subset=range(net.size))


def macro(cm=False):
    # fmt: off
    tpm = np.array([
        [0.8281, 0.0819, 0.0819, 0.0081],
        [0.0000, 0.0000, 0.9100, 0.0900],
        [0.0000, 0.9100, 0.0000, 0.0900],
        [0.0000, 0.0000, 0.0000, 1.0000],
    ])
    if cm is False:
        cm = np.array([
            [1, 1],
            [1, 1],
        ])
    # fmt: on
    return Substrate(tpm, cm=cm)


def macro_s():
    net = macro()
    state = [0] * 2
    return System(net, state, subset=range(net.size))


def micro(cm=False):
    # fmt: off
    tpm = np.array([
        [0.2401, 0.1029, 0.1029, 0.0441, 0.1029, 0.0441, 0.0441, 0.0189, 0.1029, 0.0441, 0.0441, 0.0189, 0.0441, 0.0189, 0.0189, 0.0081],
        [0.2401, 0.1029, 0.1029, 0.0441, 0.1029, 0.0441, 0.0441, 0.0189, 0.1029, 0.0441, 0.0441, 0.0189, 0.0441, 0.0189, 0.0189, 0.0081],
        [0.2401, 0.1029, 0.1029, 0.0441, 0.1029, 0.0441, 0.0441, 0.0189, 0.1029, 0.0441, 0.0441, 0.0189, 0.0441, 0.0189, 0.0189, 0.0081],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.4900, 0.2100, 0.2100, 0.0900],
        [0.2401, 0.1029, 0.1029, 0.0441, 0.1029, 0.0441, 0.0441, 0.0189, 0.1029, 0.0441, 0.0441, 0.0189, 0.0441, 0.0189, 0.0189, 0.0081],
        [0.2401, 0.1029, 0.1029, 0.0441, 0.1029, 0.0441, 0.0441, 0.0189, 0.1029, 0.0441, 0.0441, 0.0189, 0.0441, 0.0189, 0.0189, 0.0081],
        [0.2401, 0.1029, 0.1029, 0.0441, 0.1029, 0.0441, 0.0441, 0.0189, 0.1029, 0.0441, 0.0441, 0.0189, 0.0441, 0.0189, 0.0189, 0.0081],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.4900, 0.2100, 0.2100, 0.0900],
        [0.2401, 0.1029, 0.1029, 0.0441, 0.1029, 0.0441, 0.0441, 0.0189, 0.1029, 0.0441, 0.0441, 0.0189, 0.0441, 0.0189, 0.0189, 0.0081],
        [0.2401, 0.1029, 0.1029, 0.0441, 0.1029, 0.0441, 0.0441, 0.0189, 0.1029, 0.0441, 0.0441, 0.0189, 0.0441, 0.0189, 0.0189, 0.0081],
        [0.2401, 0.1029, 0.1029, 0.0441, 0.1029, 0.0441, 0.0441, 0.0189, 0.1029, 0.0441, 0.0441, 0.0189, 0.0441, 0.0189, 0.0189, 0.0081],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.4900, 0.2100, 0.2100, 0.0900],
        [0.0000, 0.0000, 0.0000, 0.4900, 0.0000, 0.0000, 0.0000, 0.2100, 0.0000, 0.0000, 0.0000, 0.2100, 0.0000, 0.0000, 0.0000, 0.0900],
        [0.0000, 0.0000, 0.0000, 0.4900, 0.0000, 0.0000, 0.0000, 0.2100, 0.0000, 0.0000, 0.0000, 0.2100, 0.0000, 0.0000, 0.0000, 0.0900],
        [0.0000, 0.0000, 0.0000, 0.4900, 0.0000, 0.0000, 0.0000, 0.2100, 0.0000, 0.0000, 0.0000, 0.2100, 0.0000, 0.0000, 0.0000, 0.0900],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000],
    ])
    if cm is False:
        cm = np.array([
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
        ])
    # fmt: on
    return Substrate(tpm, cm=cm)


def micro_s():
    net = micro()
    state = [1] * 4
    return System(net, state, subset=range(net.size))


def micro_s_all_off():
    net = micro()
    state = [0] * 4
    return System(net, state, subset=range(net.size))


def noisy_copy_substrate(parents: list[tuple[int, ...]], eps: float) -> Substrate:
    """Units copy themselves with noise proportional to neighbor disagreement."""
    factors = []
    for i, inputs in enumerate(parents):
        own = inputs.index(i)
        shape = (2,) * len(inputs)
        factor = np.empty((*shape, 2))
        for bits in np.ndindex(shape):
            fraction_on = (sum(bits) - bits[own]) / (len(inputs) - 1)
            if bits[own]:
                p_on = 1.0 - eps * (1.0 + 4.0 * (1.0 - fraction_on))
            else:
                p_on = eps * (1.0 + 4.0 * fraction_on)
            factor[bits] = (1.0 - p_on, p_on)
        factors.append(factor)
    return Substrate.from_factors(factors, parents=parents)


def noisy_copy_ring(n: int, eps: float = 0.0005) -> tuple[Substrate, tuple[int, ...]]:
    """A ring of noisy copies in the all-on state."""
    parents = [tuple(sorted({(i - 1) % n, i, (i + 1) % n})) for i in range(n)]
    return noisy_copy_substrate(parents, eps), (1,) * n


def counting_factor(n_inputs: int) -> np.ndarray:
    """A unit that is the more likely to be ON, the more of its inputs are ON."""
    on = (1 + np.indices((2,) * n_inputs).sum(axis=0)) / (n_inputs + 2)
    return np.stack([1 - on, on], axis=-1)


def dense_substrate(n: int) -> Substrate:
    """``n`` units, each of which depends on every unit."""
    return Substrate.from_factors([counting_factor(n)] * n, [tuple(range(n))] * n)


def majority_ring_substrate(n: int, beta: float = 4.0) -> pyphi.Substrate:
    """Binary ring with logistic majority updates over three adjacent inputs."""
    parents = [tuple(sorted({(i - 1) % n, i, (i + 1) % n})) for i in range(n)]
    factors = []
    for ps in parents:
        k = len(ps)
        idx = np.arange(1 << k, dtype=np.uint32)
        bits = ((idx[:, None] >> np.arange(k, dtype=np.uint32)) & 1).astype(float)
        spins = 2.0 * bits - 1.0
        p1 = 1.0 / (1.0 + np.exp(-beta * spins.sum(axis=1)))
        factors.append(np.stack([1.0 - p1, p1], axis=-1).reshape((2,) * k + (2,)))
    return pyphi.Substrate.from_factors(factors, parents=parents)


# Permutation-equivalent pair for symmetry tests
# ================================================


def and_xor_substrate():
    """AND-XOR 2-node substrate. Node 0: AND(0,1), Node 1: XOR(0,1).

    Both nodes receive input from both nodes (all-ones CM).
    Deterministic transitions:
        (0,0) -> (0,0), (1,0) -> (0,1), (0,1) -> (0,1), (1,1) -> (1,0)
    """
    # fmt: off
    tpm = np.array([
        [0, 0],  # (0,0) -> (0,0)
        [0, 1],  # (1,0) -> (0,1)
        [0, 1],  # (0,1) -> (0,1)
        [1, 0],  # (1,1) -> (1,0)
    ])
    # fmt: on
    cm = np.ones((2, 2))
    return Substrate(tpm, cm=cm, unit_labels=UnitLabels(("AND", "XOR"), tuple(range(2))))


def xor_and_substrate():
    """XOR-AND 2-node substrate (AND-XOR with nodes 0 and 1 permuted).

    Both nodes receive input from both nodes (all-ones CM).
    Deterministic transitions:
        (0,0) -> (0,0), (1,0) -> (1,0), (0,1) -> (1,0), (1,1) -> (0,1)
    """
    # fmt: off
    tpm = np.array([
        [0, 0],  # (0,0) -> (0,0)
        [1, 0],  # (1,0) -> (1,0)
        [1, 0],  # (0,1) -> (1,0)
        [0, 1],  # (1,1) -> (0,1)
    ])
    # fmt: on
    cm = np.ones((2, 2))
    return Substrate(tpm, cm=cm, unit_labels=UnitLabels(("XOR", "AND"), tuple(range(2))))


# Substrate-exclusion cascade test substrates
# =============================================
#
# Substrates engineered to exercise distinct branches of the IIT 4.0
# substrate-exclusion cascade per Albantakis et al. 2023 S1 Text:
# disjoint complexes accepted at the same φ_s tier, and an overlapping
# symmetric clique whose Composition tie violates the exclusion
# postulate.


def dual_and_xor_substrate():
    """Two independent AND-XOR pairs as a single 4-node substrate.

    Nodes (0, 1) form one AND-XOR pair and nodes (2, 3) form an
    independent AND-XOR pair; the two pairs do not connect. Each pair
    is irreducible in isolation, and the 4-node system is reducible
    (not strongly connected). Used to exercise the substrate-exclusion
    cascade's disjoint-complex branch: both 2-node subsystems should
    be accepted as separate complexes at the same φ_s tier.
    """
    n = 4
    tpm = np.zeros((2**n, n))
    for i in range(2**n):
        s0 = (i >> 0) & 1
        s1 = (i >> 1) & 1
        s2 = (i >> 2) & 1
        s3 = (i >> 3) & 1
        tpm[i, 0] = s0 & s1
        tpm[i, 1] = s0 ^ s1
        tpm[i, 2] = s2 & s3
        tpm[i, 3] = s2 ^ s3
    cm = np.array(
        [
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 1, 1],
        ]
    )
    return Substrate(
        tpm,
        cm=cm,
        unit_labels=UnitLabels(("A1", "X1", "A2", "X2"), tuple(range(4))),
    )


def symmetric_triple_substrate():
    """Three-node substrate with a node-permutation symmetry across all three pairs.

    Each node receives input from the other two; the update function is
    the same parity-style rule for every node, so the substrate's TPM
    is invariant under any permutation of node labels. As a result, the
    three 2-node subsystems ``(0,1)``, ``(0,2)``, ``(1,2)`` are
    equivalent under permutation, producing identical ``φ_s`` and
    identical ``Φ`` values. Used to exercise the substrate-exclusion
    cascade's "tied at Composition" branch: the overlap clique among
    the three pairs should be skipped (exclusion postulate violation).
    """
    n = 3
    tpm = np.zeros((2**n, n))
    for i in range(2**n):
        s = [(i >> k) & 1 for k in range(n)]
        for k in range(n):
            others = [s[j] for j in range(n) if j != k]
            tpm[i, k] = others[0] ^ others[1]
    cm = np.array(
        [
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0],
        ]
    )
    return Substrate(tpm, cm=cm, unit_labels=UnitLabels(("A", "B", "C"), (0, 1, 2)))


def permuted_system(system, perm):
    """The same system with its units permuted: node ``i`` of the result is
    node ``perm[i]`` of the input. Structures computed from the result are
    relabelings of the input's under ``old -> perm.index(old)``.

    Assumes the system spans its whole substrate with binary units (dense
    TPM array of shape ``(2,) * n + (n, 2)``).
    """
    arr = np.asarray(system.substrate.tpm.to_array())
    n = len(system.unit_indices)
    arr2 = np.transpose(arr, axes=(*perm, n, n + 1))[..., list(perm), :]
    cm2 = np.asarray(system.substrate.cm)[np.ix_(perm, perm)]
    state2 = tuple(system.state[p] for p in perm)
    return System(Substrate(arr2, cm=cm2), state=state2, subset=tuple(range(n)))


def noisy_or_background_substrate():
    """3-unit substrate whose cause repertoires discriminate background
    conventions for the proper-subset system {A, B}.

    ``p(A'=1 | b, c) = 0.9 if (b or c) else 0.1`` (parents B, C);
    ``B' = copy(A)``; ``p(C'=1 | ·) = 0.5`` (no parents). With system
    S = {A, B} and background W = {C}, the noisy background parent C makes
    the cause side differ between causal marginalization and current-state
    conditioning of W.
    """

    def p_a_on(b, c):
        return 0.9 if (b or c) else 0.1

    rows = [
        (p_a_on(b, c), float(a), 0.5) for c in (0, 1) for b in (0, 1) for a in (0, 1)
    ]
    return Substrate(
        np.array(rows),
        cm=np.array([[0, 1, 0], [1, 0, 0], [1, 0, 0]]),
        unit_labels=("A", "B", "C"),
    )
