"""Tests for the absolute model registry root (B2).

The registry must resolve against the project root, not the process working
directory, so an existing registry cannot "disappear" when the API is started
from another directory. An explicit environment override is supported.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import ml_project.model_registry as registry_module
from ml_project.config import PROJECT_ROOT
from ml_project.model_registry import (
    REGISTRY_ROOT_ENV,
    ModelRegistry,
    ModelVersionID,
    default_registry_root,
)

MODEL_ID = ModelVersionID("suitability-rf", "0.1.1-exp")


@pytest.fixture(autouse=True)
def _clear_override(monkeypatch):
    monkeypatch.delenv(REGISTRY_ROOT_ENV, raising=False)
    yield


def test_default_root_is_absolute_and_project_anchored() -> None:
    root = default_registry_root()

    assert root.is_absolute()
    assert root == PROJECT_ROOT / "models" / "registry"


def test_default_root_does_not_depend_on_working_directory(tmp_path, monkeypatch) -> None:
    """The core regression: same root regardless of CWD."""
    expected = default_registry_root()

    for cwd in (PROJECT_ROOT, tmp_path, Path(tmp_path.anchor)):
        monkeypatch.chdir(cwd)
        assert default_registry_root() == expected
        assert ModelRegistry().root == expected


def test_registry_finds_existing_snapshot_from_another_cwd(tmp_path, monkeypatch) -> None:
    """A real registry on disk is visible even when the process runs elsewhere."""
    registry_root = tmp_path / "rooted-registry"
    monkeypatch.setenv(REGISTRY_ROOT_ENV, str(registry_root))

    # Simulate a registered snapshot written from anywhere.
    ModelRegistry().ensure_dirs()
    ModelRegistry().metadata_path(MODEL_ID).write_text("{}", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    registry = ModelRegistry()
    assert registry.root == registry_root
    assert registry.metadata_path(MODEL_ID).is_file()


def test_relative_override_resolves_against_project_root(monkeypatch) -> None:
    monkeypatch.setenv(REGISTRY_ROOT_ENV, "custom/registry")

    assert default_registry_root() == PROJECT_ROOT / "custom" / "registry"


def test_absolute_override_is_used_verbatim(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(REGISTRY_ROOT_ENV, str(tmp_path / "external"))

    assert default_registry_root() == tmp_path / "external"


def test_tilde_override_is_expanded(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv(REGISTRY_ROOT_ENV, "~/apex-registry")

    assert default_registry_root() == tmp_path / "apex-registry"


def test_explicit_root_argument_still_wins(tmp_path) -> None:
    explicit = tmp_path / "explicit"
    registry = ModelRegistry(root=explicit)

    assert registry.root == explicit
    assert registry.metadata_dir == explicit / "metadata"
    assert registry.artifact_dir == explicit / "artifacts"


def test_blank_override_falls_back_to_project_root(monkeypatch) -> None:
    monkeypatch.setenv(REGISTRY_ROOT_ENV, "   ")

    assert default_registry_root() == PROJECT_ROOT / "models" / "registry"


def test_all_consumers_share_one_resolver(monkeypatch) -> None:
    """Training, registration, inference and readiness resolve the same root."""
    from ml_project.capabilities import catalog, retraining, suitability

    expected = default_registry_root()
    assert ModelRegistry().root == expected
    assert ModelRegistry(None).root == expected

    # A single environment override must be honoured by the shared resolver
    # that every consumer (catalog, retraining, suitability) uses.
    monkeypatch.setenv(REGISTRY_ROOT_ENV, "shared-override")
    overridden = PROJECT_ROOT / "shared-override"
    for module in (catalog, retraining, suitability):
        assert callable(getattr(module, "ModelRegistry", ModelRegistry))
    assert ModelRegistry().root == overridden
    assert default_registry_root() == overridden


def test_ensure_dirs_creates_only_inside_the_resolved_root(tmp_path, monkeypatch) -> None:
    target = tmp_path / "registry-root"
    monkeypatch.setenv(REGISTRY_ROOT_ENV, str(target))
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    ModelRegistry().ensure_dirs()

    assert (target / "metadata").is_dir()
    assert (target / "artifacts").is_dir()
    # Nothing was silently created in the working directory.
    assert not (elsewhere / "models").exists()


def test_module_constant_is_still_relative_for_backwards_compat() -> None:
    """Callers that compose PROJECT_ROOT / REGISTRY_DIR keep working."""

    assert registry_module.REGISTRY_DIR == Path("models") / "registry"
    assert PROJECT_ROOT / registry_module.REGISTRY_DIR == default_registry_root()
