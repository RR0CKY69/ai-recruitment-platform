"""Tests for the five independent ML capabilities (no database writes)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ml_project.capabilities import ranking, semantic, suitability, time_to_hire
from ml_project.capabilities.catalog import build_catalog
from ml_project.capabilities.segmentation import (
    MIN_CANDIDATES,
    segment_candidates,
    training_readiness,
)
from ml_project.capabilities.status import CapabilityUnavailable
from ml_project.feature_extraction import build_training_dataset
from ml_project.model_registry import ModelRegistry, ModelVersionID, create_experimental_snapshot
from ml_project.models import (
    Base,
    Candidate,
    CandidateSkill,
    EvaluationLabel,
    Job,
    JobCandidate,
    JobRequirement,
    User,
    Workspace,
    WorkspaceMember,
)


@pytest.fixture(autouse=True)
def local_artifact_storage(monkeypatch):
    monkeypatch.setenv("ML_ARTIFACT_STORAGE_BACKEND", "local")


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = Session(engine, expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def seeded(db):
    user = User(email="ml@example.test", password_hash="p", full_name="Reviewer", is_active=True)
    ws = Workspace(name="ML", slug="ml")
    db.add_all([user, ws])
    db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=user.id, role="RECRUITER"))
    jobs = []
    for index in range(3):
        job = Job(
            workspace_id=ws.id,
            legacy_job_id=f"J{index}",
            title=f"Engineer {index}",
            description=f"Build python platforms number {index} with data pipelines",
            status="OPEN",
            minimum_experience_years=index,
        )
        db.add(job)
        jobs.append(job)
    db.flush()
    for job in jobs:
        db.add(
            JobRequirement(
                job_id=job.id,
                requirement_type="REQUIRED_SKILL",
                description="python",
            )
        )
        for label in (0, 1, 2):
            candidate = Candidate(
                workspace_id=ws.id,
                legacy_candidate_id=f"C{job.legacy_job_id}{label}",
                full_name=f"Candidate {job.legacy_job_id}{label}",
                current_title=f"Engineer Level {label}",
                summary=f"Profile variant {label} with python data pipelines",
                experience_years=label + 2,
                location="Remote",
            )
            db.add(candidate)
            db.flush()
            db.add(CandidateSkill(candidate_id=candidate.id, name="python", normalized_name="python"))
            db.add(CandidateSkill(candidate_id=candidate.id, name="sql", normalized_name="sql"))
            assoc = JobCandidate(workspace_id=ws.id, job_id=job.id, candidate_id=candidate.id)
            db.add(assoc)
            db.flush()
            db.add(
                EvaluationLabel(
                    job_candidate_id=assoc.id,
                    reviewer_id=user.id,
                    relevance_label=label,
                    review_status="REVIEWED",
                )
            )
    # Extra unassigned candidates so segmentation has enough rows.
    for index in range(16):
        candidate = Candidate(
            workspace_id=ws.id,
            legacy_candidate_id=f"X{index}",
            full_name=f"Standalone {index}",
            current_title="Specialist " * (index % 3 + 1),
            summary="x" * (40 + index * 12),
            experience_years=index % 9,
            location="Remote",
        )
        db.add(candidate)
        db.flush()
        for skill_index in range(index % 6 + 1):
            db.add(
                CandidateSkill(
                    candidate_id=candidate.id,
                    name=f"skill-{skill_index}",
                    normalized_name=f"skill-{skill_index}",
                    years_experience=(index + skill_index) % 6,
                )
            )
    db.commit()
    return {"workspace": ws, "jobs": jobs, "reviewer": user}


def _registry_with_snapshot(db, root: Path) -> ModelRegistry:
    dataset = build_training_dataset(db)
    workspace_id = db.scalar(select(Workspace.id))
    registry = ModelRegistry(root=root)
    create_experimental_snapshot(
        registry,
        ModelVersionID(suitability.MODEL_NAME, suitability.MODEL_VERSION),
        dataset,
        algorithm="random_forest",
        seed=42,
        experiment_id="test_corrected",
        workspace_id=str(workspace_id),
        hyperparameters={"n_estimators": 20, "n_jobs": 1},
        macro_f1=0.5,
        balanced_accuracy=0.5,
    )
    return registry


def test_segmentation_returns_clusters_without_sensitive_features(db, seeded):
    candidates = db.scalars(
        select(Candidate).where(Candidate.workspace_id == seeded["workspace"].id)
    ).all()
    result = segment_candidates(list(candidates))

    assert result["n_candidates"] == len(candidates)
    assert result["n_clusters"] >= 2
    assert result["silhouette_score"] is not None
    assert sum(segment["size"] for segment in result["segments"]) == len(candidates)
    assert {assignment["candidate_id"] for assignment in result["assignments"]} == {
        str(candidate.id) for candidate in candidates
    }
    used = {feature["name"] for feature in result["features"]}
    assert used <= {
        "experience_years",
        "skills_count",
        "avg_skill_years",
        "summary_length",
        "title_token_count",
    }
    assert not used & {"name", "email", "location", "education"}
    assert any("not suitability" in warning for warning in result["warnings"])


def test_segmentation_blocked_below_minimum(db, seeded):
    candidates = db.scalars(
        select(Candidate)
        .where(Candidate.workspace_id == seeded["workspace"].id)
        .limit(MIN_CANDIDATES - 1)
    ).all()
    with pytest.raises(CapabilityUnavailable) as error:
        segment_candidates(list(candidates))
    assert "at least" in str(error.value)


def test_segmentation_readiness_uses_profiles_and_workspace_scoped_fingerprint(db, seeded):
    candidates = db.scalars(
        select(Candidate)
        .where(Candidate.workspace_id == seeded["workspace"].id)
        .order_by(Candidate.id)
    ).all()

    readiness = training_readiness(
        list(candidates), workspace_id=seeded["workspace"].id
    )
    reordered = training_readiness(
        list(reversed(candidates)), workspace_id=seeded["workspace"].id
    )
    other_workspace = training_readiness(
        list(candidates), workspace_id="00000000-0000-0000-0000-000000000001"
    )

    assert readiness["eligible"] is True
    assert readiness["eligible_candidates"] == len(candidates)
    assert readiness["eligible_pairs"] == readiness["required_pairs"] == 0
    assert readiness["dataset_fingerprint"] == reordered["dataset_fingerprint"]
    assert readiness["dataset_fingerprint"] != other_workspace["dataset_fingerprint"]


def test_segmentation_readiness_blocks_too_few_usable_profiles(db, seeded):
    candidates = db.scalars(
        select(Candidate)
        .where(Candidate.workspace_id == seeded["workspace"].id)
        .order_by(Candidate.id)
        .limit(MIN_CANDIDATES - 1)
    ).all()

    readiness = training_readiness(list(candidates), workspace_id=seeded["workspace"].id)

    assert readiness["eligible"] is False
    assert readiness["eligible_candidates"] == MIN_CANDIDATES - 1
    assert "usable workspace profiles" in readiness["reason"]


def test_suitability_unavailable_without_registered_snapshot(db, seeded, tmp_path):
    job = seeded["jobs"][0]
    candidates = [
        assoc.candidate
        for assoc in db.scalars(
            select(JobCandidate).where(JobCandidate.job_id == job.id)
        ).all()
    ]
    with pytest.raises(CapabilityUnavailable):
        suitability.predict_job_suitability(
            db, job, candidates, registry_root=tmp_path / "empty-registry"
        )


def test_suitability_predictions_are_experimental_and_ordered(db, seeded, tmp_path):
    registry = _registry_with_snapshot(db, tmp_path / "registry")
    job = seeded["jobs"][0]
    candidates = [
        assoc.candidate
        for assoc in db.scalars(
            select(JobCandidate).where(JobCandidate.job_id == job.id)
        ).all()
    ]
    before = db.scalar(select(func.count()).select_from(JobCandidate))

    result = suitability.predict_job_suitability(
        db, job, candidates, registry_root=registry.root
    )

    assert result["state"] == "experimental"
    assert result["lifecycle_status"] == "experimental"
    assert result["uncalibrated_probabilities"] is True
    assert result["human_review_required"] is True
    assert len(result["feature_columns"]) == 12
    assert result["artifact_sha256"]
    scores = [prediction["expected_relevance"] for prediction in result["predictions"]]
    assert scores == sorted(scores, reverse=True)
    for prediction in result["predictions"]:
        assert set(prediction["class_probabilities"]) == {
            "Not suitable",
            "Partially suitable",
            "Suitable",
        }
        assert 0.0 <= prediction["expected_relevance"] <= 2.0
        assert set(prediction["signals"]) == {
            "matched_skills",
            "missing_skills",
            "skill_coverage_percent",
            "experience_gap",
            "experience_unknown",
            "tfidf_similarity",
            "location_compatibility",
        }
        assert len(prediction["rationale"]) == 4
    assert db.scalar(select(func.count()).select_from(JobCandidate)) == before
    registry.verify_model_artifact(ModelVersionID(suitability.MODEL_NAME, suitability.MODEL_VERSION))


def test_suitability_cache_reloads_lifecycle_metadata(db, seeded, tmp_path):
    registry = _registry_with_snapshot(db, tmp_path / "registry")
    job = seeded["jobs"][0]
    candidates = [
        assoc.candidate
        for assoc in db.scalars(select(JobCandidate).where(JobCandidate.job_id == job.id)).all()
    ]

    first = suitability.predict_job_suitability(
        db, job, candidates, registry_root=registry.root
    )
    assert first["state"] == "experimental"

    registry.update_model_status(
        ModelVersionID(suitability.MODEL_NAME, suitability.MODEL_VERSION),
        "rejected",
        note="regression test",
    )
    with pytest.raises(CapabilityUnavailable, match="rejected"):
        suitability.predict_job_suitability(
            db, job, candidates, registry_root=registry.root
        )


def test_suitability_missing_readonly_credentials_during_inference(monkeypatch):
    """Missing ReadOnly credentials during metadata lookup → CapabilityUnavailable."""
    from ml_project.artifact_storage import ArtifactStorageError
    from ml_project.config import ArtifactStorageSettings

    class NoCredsStorage:
        def download_metadata(self, version):
            raise ArtifactStorageError(
                "Tigris credentials are not configured for this operation."
            )

    settings = ArtifactStorageSettings(
        backend="tigris",
        bucket="apex-recruit-ml-artifacts",
        endpoint_url="https://t3.storage.dev",
        region="auto",
        read_access_key_id=None,
        read_secret_access_key=None,
        write_access_key_id="write-key",
        write_secret_access_key="write-secret",
    )

    monkeypatch.setattr(
        "ml_project.artifact_storage.get_artifact_storage",
        lambda settings, read_only=False: NoCredsStorage(),
    )

    with pytest.raises(CapabilityUnavailable, match="could not read suitability metadata"):
        suitability._load_model_from_storage(settings)


def test_suitability_tigris_metadata_download_failure(monkeypatch):
    """Tigris metadata download failure during inference → CapabilityUnavailable."""
    from ml_project.artifact_storage import ArtifactStorageError
    from ml_project.config import ArtifactStorageSettings

    class FailingStorage:
        def download_metadata(self, version):
            raise ArtifactStorageError("Tigris unavailable while downloading metadata")

    settings = ArtifactStorageSettings(
        backend="tigris",
        bucket="apex-recruit-ml-artifacts",
        endpoint_url="https://t3.storage.dev",
        region="auto",
        read_access_key_id="read-key",
        read_secret_access_key="read-secret",
        write_access_key_id="write-key",
        write_secret_access_key="write-secret",
    )

    monkeypatch.setattr(
        "ml_project.artifact_storage.get_artifact_storage",
        lambda settings, read_only=False: FailingStorage(),
    )

    with pytest.raises(CapabilityUnavailable, match="could not read suitability metadata"):
        suitability._load_model_from_storage(settings)


def test_suitability_tigris_verification_network_failure(monkeypatch):
    """Tigris verification network failure → CapabilityUnavailable."""
    from ml_project.artifact_storage import ArtifactStorageError
    from ml_project.config import ArtifactStorageSettings

    class VerifyFailStorage:
        def download_metadata(self, version):
            return {
                "artifact": {"sha256": "abc123"},
                "lifecycle_status": "experimental",
            }

        def verify_model_sha256(self, version, expected_sha):
            raise ArtifactStorageError("Tigris unavailable during verification")

    settings = ArtifactStorageSettings(
        backend="tigris",
        bucket="apex-recruit-ml-artifacts",
        endpoint_url="https://t3.storage.dev",
        region="auto",
        read_access_key_id="read-key",
        read_secret_access_key="read-secret",
        write_access_key_id="write-key",
        write_secret_access_key="write-secret",
    )

    monkeypatch.setattr(
        "ml_project.artifact_storage.get_artifact_storage",
        lambda settings, read_only=False: VerifyFailStorage(),
    )

    with pytest.raises(
        CapabilityUnavailable, match="checksum verification failed"
    ):
        suitability._load_model_from_storage(settings)


def test_suitability_tigris_metadata_exists_failure(monkeypatch):
    """Tigris metadata_exists() failure during probe → CapabilityUnavailable."""
    from ml_project.artifact_storage import ArtifactStorageError
    from ml_project.config import ArtifactStorageSettings

    class MetadataExistsFailStorage:
        def metadata_exists(self, version):
            raise ArtifactStorageError(
                "Tigris unavailable while checking metadata existence"
            )

    settings = ArtifactStorageSettings(
        backend="tigris",
        bucket="apex-recruit-ml-artifacts",
        endpoint_url="https://t3.storage.dev",
        region="auto",
        read_access_key_id="read-key",
        read_secret_access_key="read-secret",
        write_access_key_id="write-key",
        write_secret_access_key="write-secret",
    )

    monkeypatch.setattr(
        "ml_project.artifact_storage.get_artifact_storage",
        lambda settings, read_only=False: MetadataExistsFailStorage(),
    )

    with pytest.raises(
        CapabilityUnavailable, match="could not check suitability metadata existence"
    ):
        suitability._probe_model_from_storage(settings)


def test_suitability_tigris_download_model_failure(monkeypatch):
    """Tigris download_model() failure during inference → CapabilityUnavailable."""
    from ml_project.artifact_storage import ArtifactStorageError
    from ml_project.config import ArtifactStorageSettings

    class DownloadFailStorage:
        def download_metadata(self, version):
            return {
                "artifact": {"sha256": "abc123"},
                "lifecycle_status": "experimental",
                "feature_columns": ["tfidf_similarity"],
            }

        def verify_model_sha256(self, version, expected_sha):
            return True

        def download_model(self, version):
            raise ArtifactStorageError("Tigris unavailable while downloading model")

    settings = ArtifactStorageSettings(
        backend="tigris",
        bucket="apex-recruit-ml-artifacts",
        endpoint_url="https://t3.storage.dev",
        region="auto",
        read_access_key_id="read-key",
        read_secret_access_key="read-secret",
        write_access_key_id="write-key",
        write_secret_access_key="write-secret",
    )

    monkeypatch.setattr(
        "ml_project.artifact_storage.get_artifact_storage",
        lambda settings, read_only=False: DownloadFailStorage(),
    )

    with pytest.raises(
        CapabilityUnavailable, match="could not download suitability artifact"
    ):
        suitability._load_model_from_storage(settings)


def test_ranking_orders_experimental_scores_and_reports_readiness(db, seeded):
    predictions = [
        {"candidate_id": "a", "candidate_name": "A", "predicted_label": 0, "expected_relevance": 0.4},
        {"candidate_id": "b", "candidate_name": "B", "predicted_label": 2, "expected_relevance": 1.8},
        {"candidate_id": "c", "candidate_name": "C", "predicted_label": 1, "expected_relevance": 1.1},
    ]
    ranked = ranking.rank_by_expected_relevance(predictions, k=2)
    assert [row["candidate_id"] for row in ranked] == ["b", "c"]
    assert [row["rank"] for row in ranked] == [1, 2]

    readiness = ranking.ranking_readiness(db)
    assert set(readiness["metrics_contract"]) == {"ndcg_at_5", "precision_at_5", "recall_at_10"}
    assert readiness["feasible_now"] is False
    assert readiness["state"] == "not_trained"
    assert readiness["dataset"]["rows"] > 0
    assert all("meets_gate" in fold for fold in readiness["folds"])


def test_ranking_evaluation_reuses_shared_metrics():
    result = ranking.evaluate_ranked_job(
        ["a", "b", "c"], {"a": 2, "b": 1, "c": 0}
    )
    assert result["evaluation_status"] == "complete"
    assert result["ndcg_at_5"] == pytest.approx(1.0)
    assert result["precision_at_5"] == pytest.approx(1 / 5)


def test_semantic_status_is_honest_about_missing_dependency():
    status = semantic.status()
    assert status["baseline"].startswith("tfidf-cosine")
    assert status["evaluated"] is False
    assert status["evaluation_status"] == "not_evaluated"
    assert isinstance(status["resource_note"], str)
    assert semantic.PROVISIONING_SCRIPT in status["resource_note"]
    if status["dependency_available"] and status["model_weights_available"]:
        assert status["state"] == "experimental"
        assert status["available"] is True
    elif status["dependency_available"]:
        assert status["state"] == "unavailable_model"
        assert status["available"] is False
    else:
        assert status["state"] == "unavailable_dependency"
        assert status["install_hint"]


def test_semantic_comparison_uses_injected_encoder():
    frame = pd.DataFrame(
        [
            {"candidate_id": "c1", "current_title": "Python Dev", "summary": "python sql", "skills": "python"},
            {"candidate_id": "c2", "current_title": "Designer", "summary": "figma", "skills": "figma"},
        ]
    )

    def encoder(texts):
        vectors = []
        for text in texts:
            lowered = text.casefold()
            vectors.append([1.0 if "python" in lowered else 0.0, 1.0 if "figma" in lowered else 0.0])
        matrix = np.asarray(vectors)
        return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)

    result = semantic.compare_with_tfidf("python engineer", frame, encoder=encoder)
    assert result["state"] == "experimental"
    assert result["n_candidates"] == 2
    pairs = {pair["candidate_id"]: pair for pair in result["pairs"]}
    assert pairs["c1"]["semantic_similarity"] == pytest.approx(1.0)
    assert pairs["c1"]["semantic_similarity"] > pairs["c2"]["semantic_similarity"]
    assert 0.0 <= pairs["c1"]["tfidf_similarity"] <= 1.0


def test_time_to_hire_is_blocked_without_fill_history(db, seeded):
    readiness = time_to_hire.readiness(db)
    assert readiness["state"] == "blocked_insufficient_data"
    assert readiness["feasible_now"] is False
    assert readiness["observed"]["jobs_closed"] == 0
    assert readiness["blockers"]
    assert set(readiness["metrics_contract"]) == {"mae", "rmse", "r2"}
    with pytest.raises(CapabilityUnavailable):
        time_to_hire.predict_time_to_hire()


def test_catalog_covers_all_five_capabilities(db, seeded, tmp_path):
    registry = _registry_with_snapshot(db, tmp_path / "registry")
    import ml_project.model_registry as registry_module

    original = registry_module.REGISTRY_DIR
    registry_module.REGISTRY_DIR = registry.root
    try:
        catalog = build_catalog(db, seeded["workspace"].id)
    finally:
        registry_module.REGISTRY_DIR = original

    keys = [capability["key"] for capability in catalog["capabilities"]]
    assert keys == ["suitability", "ranking", "segmentation", "semantic_matching", "time_to_hire"]
    states = {capability["key"]: capability["state"] for capability in catalog["capabilities"]}
    assert states["suitability"] == "experimental"
    assert states["ranking"] == "not_trained"
    assert states["segmentation"] == "experimental"
    assert states["time_to_hire"] == "blocked_insufficient_data"
    assert catalog["baseline"]["name"].startswith("TF-IDF")
    assert catalog["registry"]["model_version_id"] == (
        f"{suitability.MODEL_NAME}__{suitability.MODEL_VERSION}"
    )
    suitability_status = next(
        capability for capability in catalog["capabilities"] if capability["key"] == "suitability"
    )
    assert suitability_status["limitations"][0].startswith(
        "Model 0.1.634-exp was trained on 9 pairs across 3 job groups."
    )
    # The model's historical training snapshot is distinguished from the
    # current eligible dataset so a stale-looking count cannot be misread.
    assert catalog["dataset"]["last_successful_training"]["rows_fitted"] == 9
    assert catalog["dataset"]["current"]["eligible_pairs"] == 9
    readiness = {
        capability["key"]: capability["details"]["training_readiness"]
        for capability in catalog["capabilities"]
        if capability["key"] in {"suitability", "ranking", "segmentation"}
    }
    assert readiness["suitability"]["eligible_pairs"] == 9
    assert readiness["suitability"]["required_pairs"] == 10
    assert readiness["suitability"]["eligible_jobs"] == 3
    assert readiness["suitability"]["required_jobs"] == 2
    assert readiness["suitability"]["can_train_now"] is False
    assert readiness["ranking"]["required_jobs"] == ranking.MIN_TOTAL_JOB_GROUPS
    assert readiness["ranking"]["required_pairs"] > readiness["ranking"]["eligible_pairs"]
    assert readiness["ranking"]["can_train_now"] is False
    assert readiness["segmentation"]["eligible_candidates"] >= MIN_CANDIDATES
    assert readiness["segmentation"]["required_candidates"] == MIN_CANDIDATES
    assert readiness["segmentation"]["eligible_pairs"] == 0
    assert readiness["segmentation"]["required_pairs"] == 0
    assert readiness["segmentation"]["can_train_now"] is False


def test_suitability_falls_back_when_shared_registry_table_missing(
    db, seeded, tmp_path, monkeypatch
):
    """M1: a missing ``registered_models`` table (migration not applied) must
    not 500 suitability inference; it falls back to the local pinned model."""
    from sqlalchemy.exc import NoSuchTableError

    registry = _registry_with_snapshot(db, tmp_path / "registry")
    job = seeded["jobs"][0]
    candidates = [
        assoc.candidate
        for assoc in db.scalars(
            select(JobCandidate).where(JobCandidate.job_id == job.id)
        ).all()
    ]

    original_scalar = db.scalar
    calls = {"n": 0}

    def flaky_scalar(statement, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            # Simulate the shared registry tables not existing yet.
            raise NoSuchTableError("registered_models")
        return original_scalar(statement, *args, **kwargs)

    monkeypatch.setattr(db, "scalar", flaky_scalar)

    result = suitability.predict_job_suitability(
        db, job, candidates, registry_root=registry.root
    )

    # Inference succeeded via the local pinned model, not a 500.
    assert result["state"] == "experimental"
    assert result["model_version_id"] == (
        f"{suitability.MODEL_NAME}__{suitability.MODEL_VERSION}"
    )
    assert len(result["predictions"]) == 3
    assert calls["n"] == 1  # the shared-registry query was the one that failed


def test_suitability_falls_back_when_postgres_reports_missing_registry_table(
    db, seeded, tmp_path, monkeypatch
):
    """A PostgreSQL UndefinedTable must clear the failed transaction and fall back."""
    from types import SimpleNamespace

    from sqlalchemy.exc import ProgrammingError

    registry = _registry_with_snapshot(db, tmp_path / "registry")
    job = seeded["jobs"][0]
    candidates = [
        assoc.candidate
        for assoc in db.scalars(
            select(JobCandidate).where(JobCandidate.job_id == job.id)
        ).all()
    ]
    original_scalar = db.scalar
    calls = {"n": 0}

    def flaky_scalar(statement, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ProgrammingError(
                "relation does not exist",
                {},
                SimpleNamespace(sqlstate="42P01"),
            )
        return original_scalar(statement, *args, **kwargs)

    monkeypatch.setattr(db, "scalar", flaky_scalar)

    result = suitability.predict_job_suitability(
        db, job, candidates, registry_root=registry.root
    )

    assert result["state"] == "experimental"
    assert result["model_version_id"] == (
        f"{suitability.MODEL_NAME}__{suitability.MODEL_VERSION}"
    )
    assert len(result["predictions"]) == 3
    assert calls["n"] == 1


def test_ranking_tigris_fallback_works_without_local_registry(
    db, seeded, tmp_path, monkeypatch
):
    """An empty Vercel filesystem must use Tigris metadata without shadowing imports."""
    import hashlib
    import io

    import joblib
    from sklearn.ensemble import RandomForestRegressor

    workspace_id = seeded["workspace"].id
    job = seeded["jobs"][0]
    candidates = list(
        db.scalars(
            select(Candidate).where(
                Candidate.workspace_id == workspace_id,
                Candidate.id.in_(
                    select(JobCandidate.candidate_id).where(JobCandidate.job_id == job.id)
                ),
            )
        ).all()
    )
    dataset = build_training_dataset(db, workspace_id=workspace_id)
    estimator = RandomForestRegressor(n_estimators=3, random_state=42).fit(
        dataset.features, dataset.target
    )
    buffer = io.BytesIO()
    joblib.dump(estimator, buffer)
    artifact = buffer.getvalue()
    checksum = hashlib.sha256(artifact).hexdigest()
    metadata = {
        "model_name": ranking.RANKING_MODEL_NAME,
        "version": ranking.RANKING_MODEL_VERSION,
        "model_version_id": f"{ranking.RANKING_MODEL_NAME}__{ranking.RANKING_MODEL_VERSION}",
        "dataset_fingerprint": "test-fingerprint",
        "extra": {"workspace_id": str(workspace_id)},
        "artifact": {"sha256": checksum},
        "feature_columns": list(dataset.features.columns),
    }

    class TigrisSettings:
        is_tigris = True

    class FakeStorage:
        def download_metadata(self, _version):
            return metadata

        def download_model(self, _version):
            return artifact

        def verify_model_sha256(self, _version, expected):
            return expected == checksum

    monkeypatch.setattr(
        ranking,
        "get_artifact_storage_settings",
        lambda: TigrisSettings(),
    )
    monkeypatch.setattr(
        ranking,
        "get_artifact_storage",
        lambda _settings, read_only=True: FakeStorage(),
    )

    result = ranking.predict_trained_job_ranking(
        db, job, candidates, registry_root=tmp_path / "empty-registry"
    )

    assert result is not None
    assert result["model_version"] == ranking.RANKING_MODEL_VERSION
    assert len(result["entries"]) == len(candidates)
    assert [entry["rank"] for entry in result["entries"]] == list(
        range(1, len(candidates) + 1)
    )
