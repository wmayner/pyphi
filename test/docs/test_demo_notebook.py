"""The demo notebook's stored outputs must match its code and the library."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.execute_notebook import code_hash
from scripts.execute_notebook import execute

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "docs" / "examples" / "IIT_4.0_demo.ipynb"


def test_stored_outputs_match_the_code():
    """Editing a code cell without re-executing leaves a stale hash."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["metadata"]["pyphi"]["code_hash"] == code_hash(nb), (
        "the notebook's code changed since its outputs were stored; "
        "run `just notebook-outputs`"
    )


def _text_outputs(cell) -> list[str]:
    # The kernel flushes stdout on a timer, so one print loop can arrive as
    # several stream outputs; concatenate them so the split point is ignored.
    text = ""
    for o in cell.get("outputs", []):
        if o.output_type == "stream" and o.name == "stdout":
            text += o.text
        elif o.output_type in ("execute_result", "display_data"):
            text += o.data.get("text/plain", "") + "\n"
    text = re.sub(r"(<[^<>\n]+) at 0x[0-9a-fA-F]+>", r"\1>", text)
    timing = re.compile(r"\b\d+(\.\d+)?\s*(s|ms|it/s)\b")
    return [line for line in text.splitlines() if not timing.search(line)]


def test_text_outputs_ignore_only_the_address_in_object_reprs():
    # Windows uses uppercase hex digits, while the stored notebook uses lowercase.
    text = (
        "<generator object directed_set_partitions at 0x7ef60ff92e40>\n"
        "<generator object directed_set_partitions at 0x00000169B02FCBC0>\n"
        "<generator object other at 0x000002049FFDD010>\n"
        "result = 0xCAFE"
    )
    output = SimpleNamespace(output_type="execute_result", data={"text/plain": text})
    assert _text_outputs({"outputs": [output]}) == [
        "<generator object directed_set_partitions>",
        "<generator object directed_set_partitions>",
        "<generator object other>",
        "result = 0xCAFE",
    ]


def test_stored_outputs_match_a_fresh_execution(local_tcp):
    """Library changes that alter a printed value must be caught before release."""
    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("nbclient")

    stored = nbformat.read(NOTEBOOK, as_version=4)
    fresh = nbformat.read(NOTEBOOK, as_version=4)
    execute(fresh, NOTEBOOK)
    for i, (a, b) in enumerate(zip(stored.cells, fresh.cells, strict=True)):
        if a.cell_type != "code" or "skip-execution" in a.metadata.get("tags", []):
            continue
        assert _text_outputs(a) == _text_outputs(b), f"cell {i} output drifted"
