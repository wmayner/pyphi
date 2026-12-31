"""Release verification on local, synthetic artifacts."""

import io
import tarfile
import zipfile
from pathlib import Path

import pytest
import yaml

from scripts import check_release as release


@pytest.mark.parametrize("version", ["2.0.0", "2.0.0rc5", "2.0.0a1", "2.0.0b1"])
def test_release_tag(version):
    assert release.release_version("v" + version) == version


@pytest.mark.parametrize(
    "tag",
    [
        "0.1.0",
        "v0.0.0",
        "v2",
        "v2.0.01",
        "v2.0.0.dev1",
        "v2.0.0+local",
        "v2.0.0rc",
        "v2.0.0\n",
    ],
)
def test_invalid_release_tag(tag):
    with pytest.raises(ValueError):
        release.release_version(tag)


def test_release_requires_successful_main_pushes():
    runs = [
        {
            "id": i,
            "path": f".github/workflows/{name}",
            "event": "push",
            "head_branch": "main",
            "head_sha": "abc",
            "conclusion": "success",
        }
        for i, name in enumerate(sorted(release.REQUIRED))
    ]
    release.check_revision("abc", "abc", runs)
    with pytest.raises(ValueError, match="current main"):
        release.check_revision("abc", "def", runs)
    for mismatch in [
        {"head_sha": "def"},
        {"event": "pull_request"},
        {"head_branch": "dev"},
        {"conclusion": None},
    ]:
        with pytest.raises(ValueError, match="Missing"):
            release.check_revision("abc", "abc", [runs[0] | mismatch, *runs[1:]])
    with pytest.raises(ValueError, match="Missing"):
        release.check_revision(
            "abc", "abc", [*runs, runs[0] | {"id": 99, "conclusion": "failure"}]
        )


@pytest.mark.parametrize("bad", [None, "sdist", "wheel", "stale"])
def test_version_inside_each_distribution(tmp_path, bad):
    def headers(kind):
        version = "0.0.0" if kind == bad else "2.0.0"
        return f"Name: pyphi\nVersion: {version}\n\n".encode()

    with zipfile.ZipFile(tmp_path / "pyphi-2.0.0-py3-none-any.whl", "w") as wheel:
        wheel.writestr("pyphi-2.0.0.dist-info/METADATA", headers("wheel"))
    with tarfile.open(tmp_path / "pyphi-2.0.0.tar.gz", "w:gz") as archive:
        info = tarfile.TarInfo("pyphi-2.0.0/PKG-INFO")
        data = headers("sdist")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    if bad == "stale":
        (tmp_path / "old.whl").touch()
    if bad is None:
        release.check_archives(tmp_path, "2.0.0")
    else:
        with pytest.raises(ValueError):
            release.check_archives(tmp_path, "2.0.0")


def test_publication_requires_matching_release_notes_and_instructions(tmp_path):
    (tmp_path / "CITATION.cff").write_text("version: 2.0.0\ndate-released: 2026-01-01")
    (tmp_path / "CHANGELOG.md").write_text("2.0.0 (2026-01-01)")
    (tmp_path / "changelog.d").mkdir()
    for name in (
        "README.md",
        "docs/getting-started/index.md",
        "docs/examples/IIT_4.0_demo.ipynb",
    ):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text("pyphi==2.0.0")
    page = tmp_path / "docs/howto/cluster.md"
    built = tmp_path / "docs/_build/.jupyter_cache/base.ipynb"
    for path in (page, built):
        path.parent.mkdir(parents=True)
    for text in (
        'pip install "pyphi[emd] @ git+https://github.com/wmayner/pyphi.git"',
        "This page describes the preview of **PyPhi 2.0**.",
        "PyPhi 2.0 is a **development preview**.",
    ):
        built.write_text(text)
        release.check_metadata(tmp_path, "2.0.0")
        page.write_text(text)
        with pytest.raises(ValueError, match=r"cluster\.md still describes the preview"):
            release.check_metadata(tmp_path, "2.0.0")
        page.unlink()
    with pytest.raises(ValueError, match="CITATION"):
        release.check_metadata(tmp_path, "2.0.1")
    (tmp_path / "changelog.d/pending.fix.md").touch()
    with pytest.raises(ValueError, match="fragments"):
        release.check_metadata(tmp_path, "2.0.0")


def test_only_a_push_of_a_release_tag_can_publish():
    workflow = yaml.load(
        Path(".github/workflows/build.yml").read_bytes(), Loader=yaml.BaseLoader
    )
    assert "workflow_dispatch" in workflow["on"]
    assert workflow["permissions"].get("id-token") is None
    jobs = workflow["jobs"]
    assert [
        name
        for name, job in jobs.items()
        if job.get("permissions", {}).get("id-token") == "write"
    ] == ["publish"]
    publish = jobs["publish"]
    assert (
        publish["if"]
        == "github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')"
    )
    assert publish["environment"]["name"] == "pypi"
    assert publish["needs"] == "test-install"
    assert jobs["test-install"]["needs"] == "build"
    assert all("checkout" not in step.get("uses", "") for step in publish["steps"])
