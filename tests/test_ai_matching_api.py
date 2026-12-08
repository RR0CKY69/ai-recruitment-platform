"""API tests for the experimental AI Matching Center surface."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from ml_project.api.dependencies import get_api_session
from ml_project.api.main import app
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
    MatchResult,
    User,
    Workspace,
    WorkspaceMember,
)
from ml_project.security import hash_password

TEST_PASSWORD = "AI matching test password"


@pytest.fixture
def ai_client(monkeypatch, tmp_path):
    monkeypatch.setenv("JWT_SECRET_KEY", "ai-matching-test-secret-key-at-least-32-bytes")
    monkeypatch.setenv("JWT_ACCESS_TOKEN_MINUTES", "15")
    monkeypatch.setenv("JWT_ISSUER", "test-ai-matching")
    monkeypatch.setenv("JWT_AUDIENCE", "test-ai-clients")
    monkeypatch.setenv("ML_ARTIFACT_STORAGE_BACKEND", "local")
    monkeypatch.setattr("ml_project.config.load_dotenv", lambda *_args, **_kwargs: None)

    import ml_project.model_registry as registry_module

    registry_root = tmp_path / "registry"
    monkeypatch.setattr(registry_module, "REGISTRY_DIR", registry_root)

    engine = create_engine(
        "sqlite+pysqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)

    def override_session():
        with factory() as session:
            yield session

    previous = app.dependency_overrides.copy()
    app.dependency_overrides[get_api_session] = override_session
    try:
        with TestClient(app) as client:
            yield client, factory, registry_root
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)
        engine.dispose()


def _seed(factory, *, outsiders: bool = False):
    with factory.begin() as session:
        user = User(
            email="ai@example.test",
            password_hash=hash_password(TEST_PASSWORD),
            full_name="AI",
            is_active=True,
        )
        ws = Workspace(name="AI WS", slug="ai-ws")
        session.add_all([user, ws])
        session.flush()
        session.add(WorkspaceMember(user_id=user.id, workspace_id=ws.id, role="ADMIN"))
        session.flush()
        jobs = []
        for index in range(3):
            job = Job(
                workspace_id=ws.id,
                created_by_id=user.id,
                legacy_job_id=f"J{index}",
                title=f"Engineer {index}",
                description=f"python data platform role {index}",
                location="Remote",
                minimum_experience_years=index,
                status="OPEN",
            )
            session.add(job)
            session.flush()
            jobs.append(job)
            session.add(
                JobRequirement(job_id=job.id, requirement_type="REQUIRED_SKILL", description="python")
            )
            for label in (0, 1, 2):
                candidate = Candidate(
                    workspace_id=ws.id,
                    created_by_id=user.id,
                    legacy_candidate_id=f"C{job.legacy_job_id}{label}",
                    full_name=f"Cand {job.legacy_job_id}{label}",
                    current_title=f"Engineer {label}",
                    summary=f"python profile {label}",
                    experience_years=label + 2,
                    location="Remote",
                )
                session.add(candidate)
                session.flush()
                session.add(
                    CandidateSkill(candidate_id=candidate.id, name="python", normalized_name="python")
                )
                assoc = JobCandidate(workspace_id=ws.id, job_id=job.id, candidate_id=candidate.id)
                session.add(assoc)
                session.flush()
                session.add(
                    EvaluationLabel(
                        job_candidate_id=assoc.id,
                        reviewer_id=user.id,
                        relevance_label=label,
                        review_status="REVIEWED",
                    )
                )
        outsider_ws_id = None
        if outsiders:
            outsider = User(
                email="outsider@example.test",
                password_hash=hash_password(TEST_PASSWORD),
                full_name="Out",
                is_active=True,
            )
            other = Workspace(name="Other", slug="other")
            session.add_all([outsider, other])
            session.flush()
            session.add(WorkspaceMember(user_id=outsider.id, workspace_id=other.id, role="ADMIN"))
            outsider_ws_id = other.id
        return ws.id, user.email, [job.id for job in jobs], outsider_ws_id


def _login(client, email):
    return client.post("/auth/login", json={"email": email, "password": TEST_PASSWORD}).json()[
        "access_token"
    ]


def _register_snapshot(factory, registry_root, workspace_id):
    with factory() as session:
        dataset = build_training_dataset(session, workspace_id=workspace_id)
    registry = ModelRegistry(root=registry_root)
    create_experimental_snapshot(
        registry,
        ModelVersionID("suitability-rf", "0.1.634-exp"),
        dataset,
        algorithm="random_forest",
        seed=42,
        experiment_id="test",
        workspace_id=str(workspace_id),
        hyperparameters={"n_estimators": 20, "n_jobs": 1},
        macro_f1=0.5,
        balanced_accuracy=0.5,
    )


def test_capabilities_endpoint_reports_honest_states(ai_client):
    client, factory, _root = ai_client
    ws_id, email, _jobs, _outsider = _seed(factory)
    token = _login(client, email)

    response = client.get(
        "/matching/capabilities",
        params={"workspace_id": str(ws_id)},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    body = response.json()
    keys = [capability["key"] for capability in body["capabilities"]]
    assert keys == ["suitability", "ranking", "segmentation", "semantic_matching", "time_to_hire"]
    states = {capability["key"]: capability["state"] for capability in body["capabilities"]}
    assert states["suitability"] == "not_trained"  # no snapshot registered yet
    assert states["ranking"] == "not_trained"
    assert states["time_to_hire"] == "blocked_insufficient_data"
    assert body["baseline"]["status"].startswith("production baseline")

    # The dataset panel reads this exact section; it must be present over HTTP
    # and must separate current availability from the (absent) training run.
    dataset = body["dataset"]
    assert dataset["has_successful_training"] is False
    assert dataset["last_successful_training"] is None
    for key in (
        "available_jobs",
        "eligible_training_jobs",
        "available_pairs",
        "eligible_training_pairs",
        "last_training_jobs",
        "last_training_pairs",
    ):
        assert key in dataset["comparison"]
    assert dataset["comparison"]["eligible_training_jobs"] == 3
    assert dataset["retraining"]["is_automatic"] is False
    # Suitability readiness reflects the suitability gate, not the 30-job
    # time-to-hire requirement.
    assert dataset["eligibility"]["minimums"]["job_groups"] == 2
    assert "30" not in " ".join(dataset["eligibility"]["blockers"])
    assert states["time_to_hire"] == "blocked_insufficient_data"


def test_suitability_endpoint_predicts_without_database_writes(ai_client):
    client, factory, registry_root = ai_client
    ws_id, email, jobs, _outsider = _seed(factory)
    _register_snapshot(factory, registry_root, ws_id)
    token = _login(client, email)

    with factory() as session:
        before = session.scalar(select(func.count()).select_from(MatchResult))

    response = client.post(
        "/matching/suitability",
        json={"workspace_id": str(ws_id), "job_id": str(jobs[0])},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["state"] == "experimental"
    assert body["human_review_required"] is True
    assert body["uncalibrated_probabilities"] is True
    assert len(body["predictions"]) == 3
    assert body["artifact_sha256"]

    with factory() as session:
        after = session.scalar(select(func.count()).select_from(MatchResult))
    assert before == after


def test_suitability_unavailable_returns_503(ai_client):
    client, factory, _root = ai_client
    ws_id, email, jobs, _outsider = _seed(factory)
    token = _login(client, email)
    response = client.post(
        "/matching/suitability",
        json={"workspace_id": str(ws_id), "job_id": str(jobs[0])},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["capability"] == "suitability"


def test_segmentation_endpoint_blocks_small_workspaces(ai_client):
    client, factory, _root = ai_client
    ws_id, email, _jobs, _outsider = _seed(factory)
    token = _login(client, email)
    response = client.get(
        "/matching/segmentation",
        params={"workspace_id": str(ws_id)},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 409
    assert response.json()["detail"]["state"] == "blocked_insufficient_data"


def test_ranking_endpoint_orders_experimental_scores(ai_client):
    client, factory, registry_root = ai_client
    ws_id, email, jobs, _outsider = _seed(factory)
    _register_snapshot(factory, registry_root, ws_id)
    token = _login(client, email)
    response = client.post(
        "/matching/ranking",
        json={"workspace_id": str(ws_id), "job_id": str(jobs[0])},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_kind"] == "heuristic"
    assert body["basis"]
    assert body["limitations"]
    rows = body["entries"]
    assert [row["rank"] for row in rows] == [1, 2, 3]
    scores = [row["expected_relevance"] for row in rows]
    assert scores == sorted(scores, reverse=True)

    readiness = client.get(
        "/matching/ranking/readiness",
        params={"workspace_id": str(ws_id)},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert readiness.status_code == 200
    assert readiness.json()["feasible_now"] is False


def test_ranking_readiness_passes_workspace_scope_to_dataset_builder(ai_client, monkeypatch):
    client, factory, _root = ai_client
    ws_id, email, _jobs, _outsider = _seed(factory)
    token = _login(client, email)
    observed = {}

    def readiness(session, workspace_id=None):
        observed["workspace_id"] = workspace_id
        return {
            "capability": "ranking",
            "state": "not_trained",
            "feasible_now": False,
            "gate": {},
            "dataset": {"rows": 0, "jobs": 0, "fingerprint": "empty"},
            "jobs": {},
            "folds": [],
            "metrics_contract": ["ndcg_at_5", "precision_at_5", "recall_at_10"],
            "reason": "test",
        }

    monkeypatch.setattr(
        "ml_project.api.routers.ai_matching.ranking.ranking_readiness", readiness
    )
    response = client.get(
        "/matching/ranking/readiness",
        params={"workspace_id": str(ws_id)},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    assert observed["workspace_id"] == ws_id


def test_retrain_endpoint_is_admin_only_and_passes_workspace_scope(ai_client, monkeypatch):
    client, factory, _root = ai_client
    workspace_id, email, _jobs, _outsider = _seed(factory)
    token = _login(client, email)
    observed = {}

    def retrain(_session, *, workspace_id):
        observed["workspace_id"] = workspace_id
        return {
            "model_version_id": "suitability-rf__0.1.2-exp",
            "dataset_fingerprint": "workspace-fingerprint",
            "lifecycle_status": "experimental",
            "artifact_sha256": None,
            "eligibility": {
                "eligible": True,
                "pairs": 18,
                "job_groups": 3,
                "relevance_levels": [0, 1, 2],
                "minimums": {"pairs": 10, "job_groups": 2, "relevance_levels": 2},
                "blockers": [],
            },
        }

    monkeypatch.setattr("ml_project.api.routers.matching.retrain_suitability", retrain)
    response = client.post(
        "/matching/retrain",
        json={"workspace_id": str(workspace_id)},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200, response.text
    assert observed["workspace_id"] == workspace_id
    assert response.json()["model_version_id"] == "suitability-rf__0.1.2-exp"


def test_retrain_endpoint_rejects_recruiters(ai_client, monkeypatch):
    client, factory, _root = ai_client
    workspace_id, _email, _jobs, _outsider = _seed(factory)
    with factory.begin() as session:
        recruiter = User(
            email="recruiter@example.test",
            password_hash=hash_password(TEST_PASSWORD),
            full_name="Recruiter",
            is_active=True,
        )
        session.add(recruiter)
        session.flush()
        session.add(
            WorkspaceMember(
                user_id=recruiter.id, workspace_id=workspace_id, role="RECRUITER"
            )
        )
    token = _login(client, "recruiter@example.test")
    monkeypatch.setattr(
        "ml_project.api.routers.matching.retrain_suitability",
        lambda *_args, **_kwargs: pytest.fail("unauthorized retraining was invoked"),
    )

    response = client.post(
        "/matching/retrain",
        json={"workspace_id": str(workspace_id)},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 403
    assert "administrator" in response.json()["detail"].lower()


def test_workspace_isolation_for_ai_capabilities(ai_client):
    client, factory, _root = ai_client
    ws_id, _email, jobs, outsider_ws = _seed(factory, outsiders=True)
    outsider_token = _login(client, "outsider@example.test")

    # Outsider cannot read the owning workspace's capabilities.
    forbidden = client.get(
        "/matching/capabilities",
        params={"workspace_id": str(ws_id)},
        headers={"Authorization": f"Bearer {outsider_token}"},
    )
    assert forbidden.status_code == 403

    # Outsider cannot target another workspace's job.
    cross = client.post(
        "/matching/suitability",
        json={"workspace_id": str(outsider_ws), "job_id": str(jobs[0])},
        headers={"Authorization": f"Bearer {outsider_token}"},
    )
    assert cross.status_code == 404

    # Unauthenticated access is rejected.
    anonymous = client.get("/matching/capabilities", params={"workspace_id": str(ws_id)})
    assert anonymous.status_code == 401


def test_semantic_status_reports_missing_dependency_with_typed_resource_note(
    ai_client, monkeypatch
):
    client, factory, _root = ai_client
    ws_id, email, _jobs, _outsider = _seed(factory)
    token = _login(client, email)

    from ml_project.capabilities import semantic

    # Force a deterministic "dependency missing" state regardless of the host
    # environment, without importing or downloading any model weights.
    semantic.invalidate_model_provisioning_cache()  # clear caches BEFORE patching
    monkeypatch.setattr(semantic, "provider_available", lambda: False)
    monkeypatch.setattr(
        semantic,
        "model_weights_available",
        lambda: (False, f"'{semantic.PROVIDER_MODULE}' is not installed"),
    )

    response = client.get(
        "/matching/semantic/status",
        params={"workspace_id": str(ws_id)},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    body = response.json()

    # resource_note must satisfy the schema-declared str | None contract.
    assert isinstance(body["resource_note"], str)
    # Both the model resource explanation and the provisioning command survive.
    assert "90 MB" in body["resource_note"]
    assert semantic.PROVISIONING_SCRIPT in body["resource_note"]
    assert body["provisioning_instructions"] == semantic.PROVISIONING_SCRIPT

    # Semantic matching is honestly reported unavailable.
    assert body["state"] == "unavailable_dependency"
    assert body["available"] is False
    assert body["dependency_available"] is False
    assert body["install_hint"] == semantic.INSTALL_HINT

    # TF-IDF remains the production baseline.
    assert body["baseline"].startswith("tfidf-cosine")

    # The payload must validate against the declared response model verbatim.
    from ml_project.api.schemas import SemanticStatusResponse

    assert SemanticStatusResponse(**body).resource_note == body["resource_note"]

    # The same malformed value previously leaked through the catalog's free-form
    # details mapping; it must now be a string there too.
    capabilities = client.get(
        "/matching/capabilities",
        params={"workspace_id": str(ws_id)},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert capabilities.status_code == 200
    semantic_card = next(
        capability
        for capability in capabilities.json()["capabilities"]
        if capability["key"] == "semantic_matching"
    )
    assert isinstance(semantic_card["details"]["resource_note"], str)

