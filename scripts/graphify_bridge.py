"""Keep the curated paper-to-code links independent of generated graph data.

Use ``check`` to validate endpoints, ``inject`` after rebuilding a local graph,
and ``extract`` after reviewing new relationships. Only the sidecar belongs in Git.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

_OUT = Path(__file__).resolve().parents[1] / "graphify-out"
_GRAPH = _OUT / "graph.json"
_SIDECAR = _OUT / "bridge-edges.json"

_BRIDGE_RELATIONS = {"implements", "cites"}


def _is_bridge(link: dict) -> bool:
    return link.get("relation") in _BRIDGE_RELATIONS


def _definitions(path: Path) -> dict[str, list[int]]:
    """Index top-level definitions and class members, excluding overload stubs."""
    result: dict[str, list[int]] = {}

    def visit(body, prefix=""):
        for node in body:
            if not isinstance(
                node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            if any(
                ast.unparse(d).split(".")[-1] == "overload" for d in node.decorator_list
            ):
                continue
            name = prefix + node.name
            result.setdefault(name, []).append(node.lineno)
            if isinstance(node, ast.ClassDef):
                visit(node.body, name + ".")

    visit(ast.parse(path.read_bytes()).body)
    return result


def resolve(sidecar: dict, root: Path = _OUT.parent) -> None:
    """Derive current locations, rejecting missing and ambiguous definitions."""
    definitions = {}
    ids = {node["id"] for node in sidecar["nodes"]}
    for edge in sidecar["edges"]:
        if not _is_bridge(edge) or not {edge["source"], edge["target"]} <= ids:
            raise ValueError(f"Invalid bridge edge {edge}")
    for node in sidecar["nodes"]:
        path = root / node["source_file"]
        if not path.is_file():
            raise ValueError(f"Missing bridge source {path}")
        if node["file_type"] != "code":
            continue
        if path not in definitions:
            definitions[path] = _definitions(path)
        label = node["label"]
        if label == path.name:
            node["source_location"] = "L1"
            continue
        symbol = node.get("symbol", label.removesuffix("()"))
        lines = definitions[path].get(symbol, [])
        if len(lines) != 1 or symbol.split(".")[-1] != label.strip(".()"):
            raise ValueError(f"Missing or ambiguous symbol {path}:{symbol} at {lines}")
        node["source_location"] = f"L{lines[0]}"


def check() -> None:
    sidecar = json.loads(_SIDECAR.read_bytes())
    resolve(sidecar)
    print(f"{len(sidecar['edges'])} edges, {len(sidecar['nodes'])} endpoints")


def extract() -> None:
    """Write the bridge edges and their endpoint nodes to the sidecar."""
    graph = json.loads(_GRAPH.read_bytes())
    edges = sorted(
        (link for link in graph["links"] if _is_bridge(link)),
        key=lambda e: (e["source"], e["target"], e["relation"]),
    )
    endpoint_ids = {e["source"] for e in edges} | {e["target"] for e in edges}
    nodes = sorted(
        (n for n in graph["nodes"] if n["id"] in endpoint_ids),
        key=lambda n: n["id"],
    )
    # Rebuilding Graphify changes cluster numbers and adds local AST metadata.
    # Keep curated endpoints stable when only the generated attributes change.
    stored = {node["id"]: node for node in json.loads(_SIDECAR.read_bytes())["nodes"]}
    for index, node in enumerate(nodes):
        if node.get("_origin") == "ast" and node["id"] in stored:
            original = stored[node["id"]]
            if original["source_file"] == node["source_file"] and (
                node["file_type"] == "rationale" or original["label"] == node["label"]
            ):
                nodes[index] = original
                if "symbol" in node:
                    original["symbol"] = node["symbol"]
        if nodes[index]["file_type"] == "code":
            nodes[index].pop("source_location", None)
    resolve({"edges": edges, "nodes": [node.copy() for node in nodes]})
    _SIDECAR.write_text(
        json.dumps({"edges": edges, "nodes": nodes}, indent=2, sort_keys=True) + "\n"
    )
    print(f"wrote {_SIDECAR}: {len(edges)} edges, {len(nodes)} endpoint nodes")


def inject() -> None:
    """Merge the sidecar edges (and any missing endpoint nodes) into the graph."""
    graph = json.loads(_GRAPH.read_bytes())
    sidecar = json.loads(_SIDECAR.read_bytes())

    resolve(sidecar)
    by_id = {n["id"]: n for n in graph["nodes"]}
    added_nodes = 0
    for node in sidecar["nodes"]:
        if node["id"] in by_id and node["file_type"] == "code":
            by_id[node["id"]]["source_location"] = node["source_location"]
        elif node["id"] not in by_id:
            graph["nodes"].append(node)
            by_id[node["id"]] = node
            added_nodes += 1

    edge_keys = {
        (link["source"], link["target"], link.get("relation")) for link in graph["links"]
    }
    added_edges = 0
    for edge in sidecar["edges"]:
        key = (edge["source"], edge["target"], edge.get("relation"))
        if key not in edge_keys:
            graph["links"].append(edge)
            edge_keys.add(key)
            added_edges += 1

    _GRAPH.write_text(json.dumps(graph, indent=2, sort_keys=True) + "\n")
    print(f"injected into {_GRAPH}: +{added_edges} edges, +{added_nodes} nodes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="verify endpoints against source files")
    sub.add_parser("extract", help="write graph.json bridge edges to the sidecar")
    sub.add_parser("inject", help="merge the sidecar bridge edges into graph.json")
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "extract":
        extract()
    else:
        inject()


if __name__ == "__main__":
    main()
