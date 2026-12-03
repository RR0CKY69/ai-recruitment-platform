"""Phase 2.4 — local filesystem model registry for experimental models.

Lightweight JSON + joblib registry under ``models/registry/`` (gitignored).
Experimental only: it never replaces the TF-IDF production matching system,
never deploys/activates a model, and never writes to production model paths.

Design rules:
- Metadata (JSON) and serialized estimators (joblib) are stored separately.
- Artifact integrity is enforced: SHA-256 verified before loading; metadata
  and feature schema validated; missing/corrupted/incompatible artifacts
  rejected. Only artifacts created and registered by this registry load.
- Lifecycle: experimental -> candidate -> approved/rejected with explicit
  transitions only; every transition recorded in status history with UTC
  timestamps. No automatic approval; approval never triggers deployment.
- Registered experimental snapshots are explicitly marked as fitted on the
  complete current training dataset after cross-validation — fitting on all
  available data is NOT independent validation.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from ml_project.config import PROJECT_ROOT
from ml_project.feature_extraction import FEATURE_COLUMNS, TrainingDataset
from ml_project.training_harness import (
    MODEL_FACTORIES,
    dataset_fingerprint,
    validate_feature_subset,
)

REGISTRY_DIR = Path("models") / "registry"

#: Environment variable that overrides the registry location (absolute or
#: project-relative). Used to point training, inference, and readiness checks at
#: the same directory without editing code.
REGISTRY_ROOT_ENV = "ML_MODEL_REGISTRY_DIR"


def default_registry_root() -> Path:
    """Return the absolute default registry root, independent of the CWD.

    Resolution order:
    1. ``ML_MODEL_REGISTRY_DIR`` if set (``~`` expanded; relative values are
       resolved against the project root, never the process CWD).
    2. ``PROJECT_ROOT / models / registry``.

    The previous behaviour (``Path("models") / "registry"``) resolved against
    the process working directory, so starting the API from another directory
    made an existing registry appear missing. Resolving via the authoritative
    project root removes that CWD dependency.
    """
    override = os.environ.get(REGISTRY_ROOT_ENV, "").strip()
    if override:
        candidate = Path(override).expanduser()
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        return candidate
    return PROJECT_ROOT / REGISTRY_DIR
METADATA_SUBDIR = "metadata"
ARTIFACT_SUBDIR = "artifacts"

LIFECYCLE_STATUSES = ("experimental", "candidate", "approved", "rejected")

# Explicit transition graph; anything else is invalid.
VALID_TRANSITIONS: dict[str, set[str]] = {
    "experimental": {"candidate", "rejected"},
    "candidate": {"approved", "rejected", "experimental"},
    "approved": {"rejected"},
    "rejected": set(),
}

_VERSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RegistryError(RuntimeError):
    """Base error for registry operations."""


@dataclass(frozen=True)
class ModelVersionID:
    """Registry identity: ``<model_name>/<version>`` with validation."""

    model_name: str
    version: str

    def __post_init__(self) -> None:
        if not _VERSION_ID_PATTERN.fullmatch(self.model_name):
            raise RegistryError(f"Invalid model name: {self.model_name!r}")
        if not _VERSION_ID_PATTERN.fullmatch(self.version):
            raise RegistryError(f"Invalid model version: {self.version!r}")

    @property
    def metadata_id(self) -> str:
        return f"{self.model_name}__{self.version}"

    def to_dict(self) -> dict[str, str]:
        return {"model_name": self.model_name, "version": self.version}


class ModelRegistry:
    """Filesystem-backed registry: JSON metadata + joblib artifacts."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else default_registry_root()
        self.metadata_dir = self.root / METADATA_SUBDIR
        self.artifact_dir = self.root / ARTIFACT_SUBDIR

    # -- paths ------------------------------------------------------------
    def metadata_path(self, model_id: ModelVersionID) -> Path:
        return self.metadata_dir / f"{model_id.metadata_id}.json"

    def artifact_path(self, model_id: ModelVersionID) -> Path:
        return self.artifact_dir / f"{model_id.metadata_id}.joblib"

    def ensure_dirs(self) -> None:
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    # -- registration -----------------------------------------------------
    def register_model(
        self,
        model_id: ModelVersionID,
        *,
        algorithm: str,
        experiment_id: str | None,
        dataset_fingerprint: str,
        feature_schema_version: str,
        feature_columns: list[str],
        excluded_features: list[str],
        random_seed: int,
        hyperparameters: dict[str, Any],
        validation_strategy: str,
        fold_count: int,
        macro_f1: float,
        balanced_accuracy: float,
        per_class_metrics: dict[str, dict[str, float]],
        artifact_bytes: bytes | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Register a new experimental model version.

        ``artifact_bytes`` is the serialized estimator (joblib bytes); when
        omitted the version is registered metadata-only (no artifact).
        Newly registered models default to ``experimental``; registration
        never approves anything.
        """
        if len(feature_columns) != len(set(feature_columns)):
            raise RegistryError("Feature columns contain duplicates.")
        if model_id.model_name not in {"candidate-ranking", "candidate-segmentation"}:
            unknown = set(feature_columns) - set(FEATURE_COLUMNS)
            if unknown:
                raise RegistryError(
                    f"Feature columns outside the frozen schema: {sorted(unknown)}"
                )
        if not feature_columns:
            raise RegistryError("Feature columns must not be empty.")
        if algorithm not in {*MODEL_FACTORIES, "kmeans"}:
            raise RegistryError(
                f"Unknown algorithm {algorithm!r}; known: "
                f"{sorted(set(MODEL_FACTORIES) | {'kmeans'})}"
            )
        if self.metadata_path(model_id).exists():
            raise RegistryError(f"Model version already registered: {model_id.metadata_id}")

        self.ensure_dirs()
        artifact_relpath: str | None = None
        artifact_sha256: str | None = None
        if artifact_bytes is not None:
            artifact_path = self.artifact_path(model_id)
            if artifact_path.exists():
                raise RegistryError(f"Artifact already exists for {model_id.metadata_id}")
            artifact_path.write_bytes(artifact_bytes)
            artifact_relpath = str(artifact_path.relative_to(self.root))
            artifact_sha256 = _sha256_file(artifact_path)

        metadata: dict[str, Any] = {
            "model_version_id": model_id.metadata_id,
            "model_name": model_id.model_name,
            "version": model_id.version,
            "algorithm": algorithm,
            "experiment_id": experiment_id,
            "dataset_fingerprint": dataset_fingerprint,
            "feature_schema_version": feature_schema_version,
            "feature_columns": list(feature_columns),
            "excluded_features": sorted(set(FEATURE_COLUMNS) - set(feature_columns))
            if excluded_features is None
            else sorted(set(excluded_features)),
            "random_seed": random_seed,
            "hyperparameters": hyperparameters,
            "validation_strategy": validation_strategy,
            "fold_count": fold_count,
            "metrics": {
                "macro_f1": macro_f1,
                "balanced_accuracy": balanced_accuracy,
                "per_class": per_class_metrics,
            },
            "trained_at_utc": _utc_now(),
            "artifact": {
                "path": artifact_relpath,
                "sha256": artifact_sha256,
            },
            "lifecycle_status": "experimental",
            "status_history": [
                {"status": "experimental", "changed_at_utc": _utc_now(), "note": "registered"}
            ],
            "snapshot_methodology": (
                "experimental snapshot fitted on the complete current training dataset "
                "after cross-validation; fitting on all available data is NOT independent "
                "validation"
                if artifact_bytes is not None
                else None
            ),
            "registered_at_utc": _utc_now(),
            "registry_version": 1,
        }
        if extra:
            metadata["extra"] = extra
        self.metadata_path(model_id).write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )
        return metadata

    # -- queries ----------------------------------------------------------
    def list_models(self) -> list[dict[str, Any]]:
        if not self.metadata_dir.exists():
            return []
        records: list[dict[str, Any]] = []
        for path in sorted(self.metadata_dir.glob("*.json")):
            records.append(json.loads(path.read_text(encoding="utf-8")))
        return records

    def get_model_metadata(self, model_id: ModelVersionID) -> dict[str, Any]:
        path = self.metadata_path(model_id)
        if not path.exists():
            raise RegistryError(f"Model version not registered: {model_id.metadata_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    # -- lifecycle --------------------------------------------------------
    def update_model_status(
        self, model_id: ModelVersionID, new_status: str, note: str = ""
    ) -> dict[str, Any]:
        if new_status not in LIFECYCLE_STATUSES:
            raise RegistryError(
                f"Unknown lifecycle status {new_status!r}; valid: {LIFECYCLE_STATUSES}"
            )
        metadata = self.get_model_metadata(model_id)
        current = metadata["lifecycle_status"]
        if new_status == current:
            raise RegistryError(f"Model is already {current!r}.")
        if new_status not in VALID_TRANSITIONS[current]:
            raise RegistryError(
                f"Invalid lifecycle transition {current!r} -> {new_status!r}; "
                f"allowed: {sorted(VALID_TRANSITIONS[current]) or 'none (terminal state)'}"
            )
        metadata["lifecycle_status"] = new_status
        metadata["status_history"].append(
            {"status": new_status, "changed_at_utc": _utc_now(), "note": note}
        )
        self.metadata_path(model_id).write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )
        return metadata

    # -- integrity --------------------------------------------------------
    def verify_model_artifact(self, model_id: ModelVersionID) -> dict[str, Any]:
        """Verify artifact existence and SHA-256 integrity against metadata."""
        metadata = self.get_model_metadata(model_id)
        artifact = metadata.get("artifact") or {}
        relpath = artifact.get("path")
        expected_sha = artifact.get("sha256")
        if not relpath or not expected_sha:
            raise RegistryError(f"Model {model_id.metadata_id} has no registered artifact.")
        artifact_path = self.root / relpath
        if not artifact_path.is_file():
            raise RegistryError(
                f"Artifact missing for {model_id.metadata_id}: {artifact_path}"
            )
        actual_sha = _sha256_file(artifact_path)
        if actual_sha != expected_sha:
            raise RegistryError(
                f"Artifact corrupted for {model_id.metadata_id}: "
                f"expected sha256 {expected_sha}, found {actual_sha}"
            )
        return {"verified": True, "path": str(artifact_path), "sha256": actual_sha}

    # -- loading ----------------------------------------------------------
    def load_registered_model(
        self, model_id: ModelVersionID, *, expected_feature_columns: list[str] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        """Load and validate a registered estimator.

        Verifies artifact SHA-256, validates metadata and feature-schema
        compatibility, then loads the joblib object. Rejects missing,
        corrupted, or incompatible artifacts. Never loads unregistered files.
        """
        metadata = self.get_model_metadata(model_id)
        lifecycle_status = metadata.get("lifecycle_status")
        if lifecycle_status not in LIFECYCLE_STATUSES:
            raise RegistryError(
                f"Model {model_id.metadata_id} has unknown lifecycle status "
                f"{lifecycle_status!r}."
            )
        if lifecycle_status == "rejected":
            raise RegistryError(
                f"Model {model_id.metadata_id} is rejected and cannot be loaded."
            )
        self.verify_model_artifact(model_id)  # existence + sha256 first
        expected_columns = metadata["feature_columns"]
        if (
            expected_feature_columns is not None
            and list(expected_feature_columns) != list(expected_columns)
        ):
            raise RegistryError(
                "Feature schema mismatch: caller expects "
                f"{list(expected_feature_columns)} but model was trained on {expected_columns}"
            )
        if model_id.model_name not in {"candidate-ranking", "candidate-segmentation"}:
            unknown = set(expected_columns) - set(FEATURE_COLUMNS)
            if unknown:
                raise RegistryError(
                    f"Registered feature columns are outside the current frozen schema: "
                    f"{sorted(unknown)}"
                )
        artifact_path = self.root / metadata["artifact"]["path"]
        estimator = joblib.load(artifact_path)
        if model_id.model_name != "candidate-segmentation" and not hasattr(estimator, "predict"):
            raise RegistryError(
                f"Registered artifact for {model_id.metadata_id} is not a fitted estimator."
            )
        return estimator, metadata


# ---------------------------------------------------------------------------
# Experimental snapshot workflow (explicit, minimal)
# ---------------------------------------------------------------------------


def create_experimental_snapshot(
    registry: ModelRegistry,
    model_id: ModelVersionID,
    dataset: TrainingDataset,
    *,
    algorithm: str,
    seed: int,
    experiment_id: str | None,
    workspace_id: str | None = None,
    feature_columns: list[str] | None = None,
    hyperparameters: dict[str, Any] | None = None,
    validation_strategy: str = "GroupKFold grouped by job UUID (5 folds)",
    fold_count: int = 5,
    macro_f1: float | None = None,
    balanced_accuracy: float | None = None,
    per_class_metrics: dict[str, dict[str, float]] | None = None,
    candidates_in_training: int | None = None,
) -> dict[str, Any]:
    """Fit an experimental snapshot on the complete dataset and register it.

    Explicit workflow: the estimator is fitted on the FULL current training
    dataset (all eligible rows) — this is the deployment-shaped artifact but
    it is NOT independent validation; cross-validation metrics are recorded
    separately when provided. The snapshot defaults to the full frozen
    feature schema (E0) or an explicitly validated subset.
    """
    if feature_columns is None:
        subset_cols = list(FEATURE_COLUMNS)
        feature_frame = dataset.features
        excluded: list[str] = []
    else:
        subset_cols = validate_feature_subset(feature_columns)
        feature_frame = dataset.features[subset_cols]
        excluded = sorted(set(FEATURE_COLUMNS) - set(subset_cols))

    factory = MODEL_FACTORIES.get(algorithm)
    if factory is None:
        raise RegistryError(f"Unknown algorithm {algorithm!r}")
    params = hyperparameters if hyperparameters is not None else {}
    estimator = factory(seed)
    if params:
        estimator.set_params(**params)
    # Reproducibility: deterministic feature row order (already ordered by
    # build_training_dataset) and fixed seed make refits identical.
    estimator.fit(feature_frame, dataset.target)

    serialized = io.BytesIO()
    joblib.dump(estimator, serialized)
    artifact_bytes = serialized.getvalue()

    metadata = registry.register_model(
        model_id,
        algorithm=algorithm,
        experiment_id=experiment_id,
        dataset_fingerprint=dataset_fingerprint(dataset, workspace_id=workspace_id),
        feature_schema_version="2.1",
        feature_columns=subset_cols,
        excluded_features=excluded,
        random_seed=seed,
        hyperparameters={
            "explicit": params,
            "defaults_from": f"MODEL_FACTORIES[{algorithm!r}] (Phase 2.2/2.3 configuration)",
        },
        validation_strategy=validation_strategy,
        fold_count=fold_count,
        macro_f1=(float("nan") if macro_f1 is None else macro_f1),
        balanced_accuracy=(float("nan") if balanced_accuracy is None else balanced_accuracy),
        per_class_metrics=per_class_metrics or {},
        artifact_bytes=artifact_bytes,
        extra={
            "snapshot_fitted_on": "complete current training dataset",
            "rows_fitted": len(dataset.target),
            "jobs_in_training": int(dataset.job_group.nunique()),
            "candidates_in_training": candidates_in_training,
            "training_pair_ids": sorted(str(value) for value in dataset.pair_id),
            "independent_validation": False,
            **({"workspace_id": workspace_id} if workspace_id is not None else {}),
        },
    )
    return metadata
