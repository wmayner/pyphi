"""Fail closed on an untested revision, stale release files or mismatched packages."""

import argparse
import json
import re
import tarfile
import zipfile
from datetime import date
from email.parser import BytesParser
from pathlib import Path

import yaml

NUMBER = r"(?:0|[1-9][0-9]*)"
TAG = re.compile(rf"v({NUMBER}\.{NUMBER}\.{NUMBER}(?:(?:a|b|rc){NUMBER})?)")
# The command that installs a preview from GitHub, and sentences about the preview.
PREVIEW = re.compile(r"git\+https://github\.com/wmayner/pyphi|preview", re.IGNORECASE)
REQUIRED = {"build.yml", "test.yml", "lint.yml", "docs.yml"}


def release_version(tag: str) -> str:
    match = TAG.fullmatch(tag)
    if not match or match[1] == "0.0.0":
        raise ValueError(
            f"Expected a release tag such as v2.0.0 or v2.0.0rc5, got {tag!r}"
        )
    return match[1]


def check_revision(sha: str, main: str, runs: list[dict]) -> None:
    if sha != main:
        raise ValueError("A release must use the current main commit")
    latest = {}
    for run in sorted(runs, key=lambda run: run["id"]):
        if (run["event"], run["head_branch"], run["head_sha"]) == ("push", "main", sha):
            latest[run["path"]] = run["conclusion"]
    missing = sorted(
        name for name in REQUIRED if latest.get(f".github/workflows/{name}") != "success"
    )
    if missing:
        raise ValueError(f"Missing successful main runs for {sha}: {missing}")


def check_metadata(root: Path, version: str) -> None:
    citation = yaml.safe_load((root / "CITATION.cff").read_bytes())
    if str(citation.get("version")) != version:
        raise ValueError("CITATION.cff version does not match the tag")
    day = date.fromisoformat(str(citation["date-released"]))
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = f"{version} ({day})"
    if (
        next(line for line in changelog.splitlines() if re.match(r"^\d+\.", line))
        != heading
    ):
        raise ValueError(f"Expected first changelog entry {heading}")
    if list((root / "changelog.d").glob("*.*.md")):
        raise ValueError("Consolidate pending changelog fragments before publication")
    for name in [
        "README.md",
        "docs/getting-started/index.md",
        "docs/examples/IIT_4.0_demo.ipynb",
    ]:
        if f"pyphi=={version}" not in (root / name).read_text(encoding="utf-8"):
            raise ValueError(f"Pin {name} to pyphi=={version}")
    docs = root / "docs"
    for page in [root / "README.md", *docs.rglob("*.md"), *docs.rglob("*.ipynb")]:
        # The built documentation keeps copies of earlier versions of a page.
        if page.is_relative_to(docs / "_build"):
            continue
        if PREVIEW.search(page.read_text("utf-8")):
            raise ValueError(f"{page} still describes the preview")


def check_archives(folder: Path, version: str) -> None:
    stem = f"pyphi-{version}"
    wheel, sdist = f"{stem}-py3-none-any.whl", f"{stem}.tar.gz"
    names = {path.name for path in folder.iterdir() if path.name != ".gitignore"}
    if names != {wheel, sdist}:
        raise ValueError(f"Expected only {wheel} and {sdist}, found {sorted(names)}")
    with zipfile.ZipFile(folder / wheel) as archive:
        wheel_info = archive.read(f"{stem}.dist-info/METADATA")
    with tarfile.open(folder / sdist) as archive:
        stream = archive.extractfile(f"{stem}/PKG-INFO")
        if stream is None:
            raise ValueError("sdist has no PKG-INFO file")
        sdist_info = stream.read()
    for name, info in [(wheel, wheel_info), (sdist, sdist_info)]:
        headers = BytesParser().parsebytes(info, headersonly=True)
        if headers.get_all("Name") != ["pyphi"] or headers.get_all("Version") != [
            version
        ]:
            raise ValueError(f"Incorrect name or version inside {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--revision", nargs=3, metavar=("HEAD", "MAIN", "RUNS"))
    parser.add_argument("--publication", action="store_true")
    args = parser.parse_args()
    version = release_version(args.tag)
    if args.revision:
        sha, main_sha, runs = args.revision
        check_revision(
            sha, main_sha, json.loads(Path(runs).read_bytes())["workflow_runs"]
        )
    if args.publication:
        check_metadata(Path.cwd(), version)
    if args.artifacts:
        check_archives(args.artifacts, version)
    print(version)


if __name__ == "__main__":
    main()
