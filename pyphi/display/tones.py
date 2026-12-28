# pyright: strict
"""The colors that mark causes and effects."""

_TONES = frozenset({"cause", "effect"})


def tone_of(label: object) -> str | None:
    """Return which color to use for a direction.

    Parameters
    ----------
    label : Direction or str
        The direction.

    Returns
    -------
    str or None
        ``"cause"`` or ``"effect"``, or ``None`` for anything else, such as
        ``Direction.BIDIRECTIONAL``.
    """
    name = str(label).lower()
    return name if name in _TONES else None
