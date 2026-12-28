"""Show example networks as a list of small drawings with descriptions.

The page of example networks runs this file in a hidden cell::

    %run ../_ext/example_gallery.py

:func:`gallery` then shows the named examples, and :func:`check_complete` fails the
build if the page leaves out one of the examples in ``pyphi.examples.EXAMPLES``.
The drawings are SVG in the colors of the page, so they work in both themes.
"""

import inspect
import re
from html import escape
from itertools import combinations
from math import cos
from math import hypot
from math import pi
from math import sin

import numpy as np
from IPython.display import HTML
from IPython.display import display

from pyphi.examples import EXAMPLES

WIDTH = 170  # of a drawing; its height depends on the network

_shown = set()


# --- Connections ------------------------------------------------------------


def effect_sizes(substrate):
    """Return how much each unit (row) can change the next state of each unit (column).

    An effect size is the largest total variation distance between two distributions
    over the next state of the target that differ only in the state of the source.
    """
    n = len(substrate)
    sizes = np.zeros((n, n))
    for target in range(n):
        factor = np.asarray(substrate.tpm.factor(target))
        for source in range(n):
            by_state = np.moveaxis(factor, source, 0)
            for a, b in combinations(range(by_state.shape[0]), 2):
                distance = np.abs(by_state[a] - by_state[b]).sum(axis=-1) / 2
                sizes[source, target] = max(sizes[source, target], distance.max())
    return sizes


def connections(substrate):
    """Return the connectivity matrix to draw.

    A substrate that was built without one declares every connection. For those, this is
    the matrix of the connections that make a difference.
    """
    declared = np.array(substrate.cm, dtype=bool)
    if declared.all():
        return effect_sizes(substrate) > 1e-9
    return declared


# --- Positions --------------------------------------------------------------


def layers(links):
    """Return the layer of each unit in a feed-forward network, or None for others."""
    n = len(links)
    depth = [0] * n
    for _ in range(n):
        new = [
            max((depth[i] + 1 for i in range(n) if links[i, j]), default=0)
            for j in range(n)
        ]
        if new == depth:
            return depth
        depth = new
    return None


def positions(links):
    """Return the center of each unit, and which way its self-connection points.

    The drawing is centered at (0, 0).
    """
    n = len(links)
    up = (0.0, -1.0)
    if n == 1:
        return [(0.0, 0.0)], [up]
    pairs = links | links.T
    depth = layers(links)
    if depth is not None and any(depth):
        last = max(depth)
        columns = [[i for i in range(n) if depth[i] == d] for d in range(last + 1)]
        in_column = {}
        for d, column in enumerate(columns):
            x = 104 * (d / last - 0.5)
            step = 32 if len(column) < 5 else 28
            for k, unit in enumerate(column):
                in_column[unit] = (x, (k - (len(column) - 1) / 2) * step)
        sideways = {0: (-1.0, 0.0), last: (1.0, 0.0)}
        return (
            [in_column[i] for i in range(n)],
            [sideways.get(depth[i], up) for i in range(n)],
        )
    chain = all(pairs[i, i + 1] for i in range(n - 1)) and pairs.sum() == 2 * (n - 1)
    if chain:
        step = min(50, 130 / (n - 1))
        return [((i - (n - 1) / 2) * step, 0.0) for i in range(n)], [up] * n
    ring = list(range(n))
    hubs = [i for i in range(n) if pairs[i].sum() == n - 1]
    places = {}
    outward = {}
    if len(hubs) == 1 and pairs.sum() == 2 * (n - 1):
        places[hubs[0]] = (0.0, 0.0)
        outward[hubs[0]] = (sin(pi / (n - 1)), -cos(pi / (n - 1)))
        ring.remove(hubs[0])
    radius = {3: 30, 4: 38}.get(n, 32 + 2.7 * n)
    # Three units: the first two at the bottom and the third on top. More: clockwise.
    start, turn = (-5 * pi / 6, 1) if n == 3 else (pi / 2, -1)
    for k, unit in enumerate(ring):
        angle = start + turn * 2 * pi * k / len(ring)
        outward[unit] = (cos(angle), -sin(angle))
        places[unit] = (radius * cos(angle), -radius * sin(angle))
    return [places[i] for i in range(n)], [outward[i] for i in range(n)]


# --- Drawing ----------------------------------------------------------------


def arrow(start, end, radius, width, opacity, both):
    """Return an SVG arrow between two units, with a second head if ``both``."""
    (x0, y0), (x1, y1) = start, end
    length = hypot(x1 - x0, y1 - y0)
    dx, dy = (x1 - x0) / length, (y1 - y0) / length
    head = 4 + 1.2 * width

    def tip(x, y, sign):
        bx, by = x - sign * dx * head, y - sign * dy * head
        px, py = -dy * head * 0.42, dx * head * 0.42
        return (
            f'<path d="M{x:.1f} {y:.1f}L{bx + px:.1f} {by + py:.1f}'
            f'L{bx - px:.1f} {by - py:.1f}Z"/>'
        )

    gap = radius + 1
    ax, ay = x0 + dx * gap, y0 + dy * gap
    zx, zy = x1 - dx * gap, y1 - dy * gap
    heads = tip(zx, zy, 1) + (tip(ax, ay, -1) if both else "")
    if both:
        ax, ay = ax + dx * head * 0.8, ay + dy * head * 0.8
    zx, zy = zx - dx * head * 0.8, zy - dy * head * 0.8
    return (
        f'<g opacity="{opacity:.2f}">'
        f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{zx:.1f}" y2="{zy:.1f}"'
        f' stroke-width="{width:.2f}"/>{heads}</g>'
    )


def drawing(substrate):
    """Return an SVG drawing of a substrate's units and connections."""
    links = connections(substrate)
    n = len(links)
    labels = [str(label) for label in substrate.unit_labels]
    sizes = np.where(links, effect_sizes(substrate), 0)
    strength = sizes / (sizes.max() or 1)
    loops = np.diag(links).copy()
    between = links.copy()
    np.fill_diagonal(between, False)
    places, outward = positions(between)
    radius = 11 if n < 6 else 10

    def style(value):
        return 0.7 + 1.5 * value, 0.25 + 0.6 * value

    parts = []
    tops = [y - radius for _, y in places]
    bottoms = [y + radius for _, y in places]
    for i in range(n):
        if loops[i]:
            width, opacity = style(strength[i, i])
            x = places[i][0] + outward[i][0] * radius * 1.25
            y = places[i][1] + outward[i][1] * radius * 1.25
            tops.append(y - radius * 0.7)
            bottoms.append(y + radius * 0.7)
            parts.append(
                f'<circle class="pp-link" cx="{x:.1f}" cy="{y:.1f}"'
                f' r="{radius * 0.7:.1f}" stroke-width="{width:.2f}"'
                f' opacity="{opacity:.2f}"/>'
            )
    for i, j in combinations(range(n), 2):
        there, back = between[i, j], between[j, i]
        if not (there or back):
            continue
        a, b = (i, j) if there else (j, i)
        width, opacity = style(max(strength[i, j], strength[j, i]))
        parts.append(arrow(places[a], places[b], radius, width, opacity, there and back))
    for (x, y), label in zip(places, labels, strict=True):
        size = min(radius * 1.05, 2.6 * radius / max(1, len(label)))
        parts.append(
            f'<circle class="pp-unit" cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}"/>'
            f'<text x="{x:.1f}" y="{y + size * 0.35:.1f}" font-size="{size:.1f}">'
            f"{escape(label)}</text>"
        )
    count = int(between.sum())
    title = f"Drawing of the network: {n} units" if n > 1 else "Drawing of a single unit"
    if n > 1:
        title += f" with {count} connections between them"
    top, bottom = min(tops) - 3, max(bottoms) + 3
    box = f"{-WIDTH / 2:.0f} {top:.0f} {WIDTH} {bottom - top:.0f}"
    return f'<svg viewBox="{box}" role="img" aria-label="{title}">{"".join(parts)}</svg>'


# --- Text -------------------------------------------------------------------

_FUNCTIONS = {
    f"{name}_{category}" for category, table in EXAMPLES.items() for name in table
}


def link(function_name):
    """Return a link to the API page of an example."""
    return (
        '<a class="reference internal" '
        f'href="_autosummary/pyphi.examples.{function_name}.html">'
        '<code class="xref py py-func docutils literal notranslate">'
        f"{function_name}</code></a>"
    )


def description(function):
    """Return the first paragraph of a docstring as HTML."""
    paragraph = " ".join(inspect.getdoc(function).split("\n\n")[0].split())

    def code(match):
        name = match.group(1)
        return link(name) if name in _FUNCTIONS else f"<code>{name}</code>"

    return re.sub(r"``(.+?)``", code, escape(paragraph, quote=False))


def facts(name, substrate):
    """Return the line below the description: size, kind and the matching system."""
    n = len(substrate)
    states = {factor.shape[-1] for factor in substrate.tpm.factors}
    parts = [f"{n} unit{'s' if n > 1 else ''}"]
    if max(states) > 2:
        parts.append(f"up to {max(states)} states each")
    certain = all(np.isin(factor, (0, 1)).all() for factor in substrate.tpm.factors)
    parts.append("deterministic" if certain else "probabilistic")
    if name in EXAMPLES["system"] and name in EXAMPLES["substrate"]:
        system = EXAMPLES["system"][name]()
        state = ", ".join(str(value) for value in system.state)
        parts.append(f"in state ({state}): {link(f'{name}_system')}")
    return " · ".join(parts)


def gallery(*names):
    """Show examples, each with a drawing, its description and a line of facts."""
    items = []
    for name in names:
        category = "substrate" if name in EXAMPLES["substrate"] else "system"
        function = EXAMPLES[category][name]
        example = function()
        substrate = example if category == "substrate" else example.substrate
        items.append(
            f'<div class="pp-example">{drawing(substrate)}<div>'
            f'<p class="pp-example-name">{link(f"{name}_{category}")}</p>'
            f"<p>{description(function)}</p>"
            f'<p class="pp-example-facts">{facts(name, substrate)}</p>'
            "</div></div>"
        )
        _shown.add(f"{name}_{category}")
        if name in EXAMPLES["system"]:
            _shown.add(f"{name}_system")
    display(HTML(f'<div class="pp-gallery">{"".join(items)}</div>'))


def check_complete(*others):
    """Raise an error if an example is neither shown nor one of ``others``."""
    missing = _FUNCTIONS - _shown - set(others)
    if missing:
        raise RuntimeError(f"examples missing from the page: {sorted(missing)}")
