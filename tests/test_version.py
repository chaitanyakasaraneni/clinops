"""The package version, installed or not."""

import importlib
import importlib.metadata
import tomllib
from pathlib import Path

import clinops

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_version_fallback_when_not_installed(monkeypatch):
    # Importing from a source checkout without installing falls back to a
    # "-dev" version, which must name the version in pyproject.toml.
    def not_installed(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", not_installed)
    try:
        importlib.reload(clinops)
        expected = tomllib.loads(PYPROJECT.read_text())["project"]["version"]
        assert clinops.__version__ == f"{expected}-dev"
    finally:
        monkeypatch.undo()
        importlib.reload(clinops)
    assert not clinops.__version__.endswith("-dev")
