"""Forbid raw comparisons of φ/Φ/α magnitudes outside the tolerant layer.

A comparison, min/max/sorted call, or isclose/allclose call whose operand
mentions an attribute named like a φ magnitude — directly (``x.phi``) or
wrapped (``float(x.phi)``, ``round(x.phi, 4)``, ``-x.phi``, ``x.phi + y``)
— must route through pyphi.numerics or pyphi.resolve_ties, or carry an
explicit waiver comment (``# numerics: exact — <reason>``) on its line or
the line above.

The check includes magnitude names and local aliases assigned from magnitude
attributes. It also verifies that waiver comments still cover an ordering.
"""

import ast
import io
import itertools
import textwrap
import tokenize
from pathlib import Path

import pytest

PHI_ATTRS = {
    "phi",
    "alpha",
    "big_phi",
    "big_phi_contribution",
    "normalized_phi",
    "signed_phi",
    "signed_normalized_phi",
    "sum_phi",
    "intrinsic_information",
    "intrinsic_specification",
}
ALLOWED_MODULES = {"pyphi/numerics.py", "pyphi/resolve_ties.py"}
# isclose/allclose carry their own default tolerances, which are not
# PyPhi's configured precision — comparing φ through them bypasses the
# tolerant layer just as surely as a raw ``==`` does.
ISCLOSE_NAMES = {"isclose", "allclose"}
PYPHI = Path(__file__).parent.parent / "pyphi"

# Existing pyphi/ sites the widened matcher flags that are correct as
# written. Keyed by (path relative to the repo root, exact stripped source
# line) so entries survive unrelated line drift; if the line itself is
# edited, the waiver lapses and the site is re-examined.
ALLOWLIST = {
    (
        "pyphi/actual.py",
        "alpha_ties = resolve_ties._tied_with_extremum(result, alphas, max(alphas))",
    ): "The tie resolver uses the exact extremum as the centre of its tolerant cluster.",
    (
        "pyphi/formalism/actual_causation/compute.py",
        "alpha_ties = resolve_ties._tied_with_extremum(candidates, alphas, min(alphas))",
    ): "Both AC partition searches use the minimum as the centre of a tolerant cluster.",
    (
        "pyphi/macro/search.py",
        "return max(0.0, min(ceilings)), state",
    ): "Compute the certified upper bound from both directions.",
    (
        "pyphi/visualize/render/hypergraph.py",
        "rel_cmin = min(relation_phis) if relation_phis else None",
    ): "The lower end of the shared color scale is a display limit.",
    (
        "pyphi/visualize/render/hypergraph.py",
        "rel_cmax = max(relation_phis) if relation_phis else None",
    ): "The upper end of the shared color scale is a display limit.",
    (
        "pyphi/campaign/merge.py",
        "return max(0.0, min(rivals) - winning_value) if rivals else None",
    ): "Report the nonnegative partition margin after selection.",
    (
        "pyphi/models/complex.py",
        "return max(0.0, phi - max(rivals))",
    ): "Report the nonnegative exclusion margin after selection.",
    (
        "pyphi/matching/differentiation.py",
        "entry[1] = max(entry[1], phi)",
    ): "Report the largest value among instances of an already matched component.",
}


def _mentions_phi_attr(node: ast.AST, aliases: set[str]) -> bool:
    """Whether a φ-magnitude attribute appears anywhere in ``node``.

    Identity-check subtrees (``x.phi is None``) are pruned: they test
    presence, never magnitude, and the model layer legitimately compares
    their boolean results with ``==``/``!=``.
    """
    if isinstance(node, ast.Compare) and all(
        isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops
    ):
        return False
    if isinstance(node, ast.Call) and _call_name(node) in {"len", "type", "isinstance"}:
        return False
    if isinstance(node, ast.Attribute) and node.attr in PHI_ATTRS:
        return True
    if isinstance(node, ast.Name) and node.id in aliases:
        return True
    return any(
        _mentions_phi_attr(child, aliases) for child in ast.iter_child_nodes(node)
    )


def _scope_nodes(scope):
    """Walk a lexical scope, leaving nested definitions for their own pass."""
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            yield node
            pending.extend(ast.iter_child_nodes(node))


def _aliases(nodes):
    aliases = set(PHI_ATTRS)
    for node in nodes:
        if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            continue
        value = node.value
        if isinstance(value, ast.Call) and _call_name(value) == "float" and value.args:
            value = value.args[0]
        if isinstance(value, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            magnitude = _mentions_phi_attr(value.elt, PHI_ATTRS)
        elif isinstance(value, ast.Call) and _call_name(value) in {"min", "max"}:
            magnitude = _mentions_phi_attr(value, PHI_ATTRS)
        else:
            magnitude = isinstance(value, ast.Attribute) and value.attr in PHI_ATTRS
        if magnitude:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            aliases.update(t.id for t in targets if isinstance(t, ast.Name))
    return aliases


def _same_operands(eq_call, comparison):
    if not (
        isinstance(eq_call, ast.Call)
        and isinstance(eq_call.func, ast.Attribute)
        and isinstance(eq_call.func.value, ast.Name)
        and eq_call.func.value.id in {"numerics", "_numerics"}
        and eq_call.func.attr in {"eq", "eq_mask"}
        and len(eq_call.args) == 2
        and len(comparison.ops) == 1
        and isinstance(comparison.ops[0], (ast.Lt, ast.Gt, ast.LtE, ast.GtE))
    ):
        return False

    def operand(expr):
        if isinstance(expr, ast.Constant) and isinstance(expr.value, (float, int)):
            return expr.value
        return ast.dump(expr)

    return {operand(x) for x in eq_call.args} == {
        operand(comparison.left),
        operand(comparison.comparators[0]),
    }


def _guarded_comparisons(nodes):
    """Recognize tolerant ordering and a preceding tie branch that exits."""
    guarded = set()
    for node in nodes:
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            parts = node.values
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            parts = [node.left, node.right]
        else:
            parts = []
        for part in parts:
            cmp = (
                part.operand
                if isinstance(part, ast.UnaryOp) and isinstance(part.op, ast.Invert)
                else part
            )
            if isinstance(cmp, ast.Compare) and any(
                _same_operands(other, cmp) for other in parts
            ):
                guarded.add(cmp)
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for prev, following in itertools.pairwise(body):
            if (
                isinstance(prev, ast.If)
                and prev.body
                and isinstance(prev.body[-1], (ast.Return, ast.Continue, ast.Raise))
                and not prev.orelse
                and isinstance(following, ast.If)
                and isinstance(following.test, ast.Compare)
                and _same_operands(prev.test, following.test)
            ):
                guarded.add(following.test)
    return guarded


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _violations(path: Path, relpath: str) -> list[str]:
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)
    found = []

    waivers = {
        tok.start[0] - 1
        for tok in tokenize.generate_tokens(io.StringIO(source).readline)
        if tok.type == tokenize.COMMENT and tok.string.startswith("# numerics: exact")
    }
    used = set()

    def flag(node, what, *, guarded=False):
        i = node.lineno - 1
        waiver = i
        if i not in waivers:
            waiver -= 1
            while waiver >= 0 and lines[waiver].lstrip().startswith("#"):
                if waiver in waivers:
                    break
                waiver -= 1
            else:
                waiver = -1
        if waiver in waivers:
            used.add(waiver)
        elif not guarded and (relpath, lines[i].strip()) not in ALLOWLIST:
            found.append(f"{relpath}:{node.lineno} {what}")

    for scope in ast.walk(tree):
        if not isinstance(
            scope,
            (
                ast.Module,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Lambda,
            ),
        ):
            continue
        nodes = list(_scope_nodes(scope))
        aliases = _aliases(nodes)
        guarded = _guarded_comparisons([scope, *nodes])
        for node in nodes:
            if isinstance(node, ast.Compare):
                if all(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops):
                    continue
                if node in guarded or _mentions_phi_attr(node, aliases):
                    flag(
                        node, "raw comparison of a φ magnitude", guarded=node in guarded
                    )
            elif isinstance(node, ast.Call):
                name = _call_name(node)
                if name in {"min", "max", "sorted", "heappush", *ISCLOSE_NAMES}:
                    operands = [*node.args, *(kw.value for kw in node.keywords)]
                    if any(_mentions_phi_attr(arg, aliases) for arg in operands):
                        flag(node, f"raw {name}() over a φ magnitude")
            elif isinstance(node, (ast.Subscript, ast.Dict, ast.DictComp)):
                keys = (
                    node.keys
                    if isinstance(node, ast.Dict)
                    else [node.slice if isinstance(node, ast.Subscript) else node.key]
                )
                for key in keys:
                    if (
                        isinstance(key, ast.Call)
                        and _call_name(key) == "round"
                        and key.args
                        and _mentions_phi_attr(key.args[0], aliases)
                    ):
                        flag(key, "rounding a φ magnitude into a key")
    found.extend(
        f"{relpath}:{i + 1} unused exact waiver" for i in sorted(waivers - used)
    )
    return found


def test_no_raw_phi_comparisons():
    violations = []
    for path in sorted(PYPHI.rglob("*.py")):
        if path.relative_to(PYPHI.parent).as_posix() in ALLOWED_MODULES:
            continue
        violations.extend(_violations(path, path.relative_to(PYPHI.parent).as_posix()))
    assert not violations, (
        "Raw φ/α comparisons found. Route through pyphi.numerics or "
        "pyphi.resolve_ties, or add '# numerics: exact — <reason>':\n"
        + "\n".join(violations)
    )


# ============== Matcher self-tests ==============
#
# The matcher is itself a gate; these pin the spellings it must catch and
# the ones it must ignore, so a future simplification cannot silently
# narrow its coverage.

FLAGGED_SNIPPETS = [
    "a.phi == b.phi",
    "phi == other_phi",
    "def f(x):\n    score = float(x.phi)\n    return score > 0",
    "rows[round(x.phi, precision)]",
    "float(a.phi) == float(b.phi)",
    "round(a.phi, 4) == b",
    "a.phi > 0",
    "a.phi < b.phi <= c.phi",
    "-a.phi < b",
    "a.phi + x > y",
    "abs(a.phi - b.phi) < eps",
    "a.alpha != b.alpha",
    "min(a.phi, b.phi)",
    "max(x.big_phi for x in xs)",
    "sorted(xs, key=lambda x: x.phi)",
    "math.isclose(a.phi, b.phi)",
    "np.isclose(a.phi, b.phi)",
    "np.allclose(a.sum_phi, b.sum_phi)",
    "isclose(a.phi, 0.5)",
    "np.isclose(x, y, atol=a.phi)",
]

CLEAN_SNIPPETS = [
    "a.phi is None",
    "a.phi is not None",
    "(a.phi is None) != (b.phi is None)",
    "numerics.eq(a.phi, b.phi)",
    "a.nodes == b.nodes",
    "min(a.count, b.count)",
    "phi > cutoff or numerics.eq(phi, cutoff)",
]


def _lint_snippet(snippet: str, tmp_path: Path) -> list[str]:
    path = tmp_path / "sample.py"
    path.write_text(textwrap.dedent(snippet) + "\n", encoding="utf-8")
    return _violations(path, "sample.py")


@pytest.mark.parametrize("snippet", FLAGGED_SNIPPETS)
def test_matcher_catches_spelling(snippet, tmp_path):
    assert _lint_snippet(snippet, tmp_path), f"matcher missed: {snippet}"


@pytest.mark.parametrize("snippet", CLEAN_SNIPPETS)
def test_matcher_ignores_non_magnitude_uses(snippet, tmp_path):
    assert not _lint_snippet(snippet, tmp_path), f"matcher over-flagged: {snippet}"


def test_waiver_comment_suppresses_flag(tmp_path):
    waived = "# numerics: exact — test waiver\na.phi == b.phi"
    assert not _lint_snippet(waived, tmp_path)


def test_allowlisted_lines_are_still_present_in_source():
    """Every allowlist entry must match a real line, so stale entries are
    removed rather than silently shielding future code."""
    for relpath, stripped in ALLOWLIST:
        source_lines = [
            line.strip()
            for line in (PYPHI.parent / relpath).read_text(encoding="utf-8").splitlines()
        ]
        assert stripped in source_lines, (
            f"allowlist entry no longer matches any line in {relpath}: {stripped!r}"
        )


def test_unused_waiver_is_reported(tmp_path):
    assert (
        "unused exact waiver"
        in _lint_snippet("# numerics: exact — obsolete\na.nodes == b.nodes", tmp_path)[0]
    )


def test_guard_must_compare_the_same_magnitudes(tmp_path):
    prefix = (
        "def pick(x, y):\n    v = x.phi\n    if numerics.eq(v, y):\n        return 0\n"
    )
    assert not _lint_snippet(prefix + "    if v > y: return 1", tmp_path)
    assert _lint_snippet(prefix + "    if v > other: return 1", tmp_path)


def test_inline_waiver_covers_only_its_own_comparison(tmp_path):
    lines = "phi < 0  # numerics: exact — test waiver\nphi > 1"
    assert len(_lint_snippet(lines, tmp_path)) == 1
