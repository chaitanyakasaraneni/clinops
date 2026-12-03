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

    expected = tomllib.loads(PYPROJECT.read_text())["project"]["version"]
    monkeypatch.setattr(importlib.metadata, "version", not_installed)
    try:
        importlib.reload(clinops)
        assert clinops.__version__ == f"{expected}-dev"
    finally:
        monkeypatch.undo()
        importlib.reload(clinops)


def test_version_matches_installed_metadata():
    # Installed: the version comes from the package metadata.
    # Uninstalled checkout: it is the fallback tested above.
    try:
        installed = importlib.metadata.version("clinops")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    expected = tomllib.loads(PYPROJECT.read_text())["project"]["version"]
    assert clinops.__version__ == (installed or f"{expected}-dev")
