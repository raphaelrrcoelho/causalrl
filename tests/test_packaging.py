import tomllib
from pathlib import Path


def test_core_install_does_not_require_torch_and_supports_python_311():
    config = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )
    project = config["project"]

    assert project["requires-python"] == ">=3.11"
    assert all(not dependency.startswith("torch") for dependency in project["dependencies"])
    assert "torch>=2.5" in project["optional-dependencies"]["torch"]
    assert "torch>=2.5" in project["optional-dependencies"]["dev"]


def test_public_library_metadata_and_documentation_surface_exist():
    root = Path(__file__).parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert "Documentation" in project["urls"]
    assert "Source" in project["urls"]
    assert "docs" in project["optional-dependencies"]
    for path in (
        "mkdocs.yml",
        "docs/index.md",
        "docs/guarantees.md",
        "docs/benchmarks.md",
        "docs/api.md",
        "CITATION.cff",
        "CONTRIBUTING.md",
        ".github/workflows/docs.yml",
        ".github/workflows/publish.yml",
    ):
        assert (root / path).exists(), f"missing public library surface: {path}"


def test_the_version_users_are_told_to_cite_is_the_packaged_one():
    root = Path(__file__).parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    version = config["project"]["version"]

    assert f'version: "{version}"' in (root / "CITATION.cff").read_text(encoding="utf-8")
    assert f"version = {{{version}}}" in (root / "docs/citing.md").read_text(encoding="utf-8")
