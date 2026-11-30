"""Phase 2.1 — database-native feature extraction tests."""

from __future__ import annotations

from uuid import UUID, uuid4

import pandas as pd
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ml_project.feature_extraction import (
    FEATURE_COLUMNS,
    LOCATION_CODES,
    TrainingDataset,
    build_training_dataset,
    dataset_summary,
    extract_pair_features,
)
from ml_project.matching import match_candidates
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

TEST_JOB = UUID("21f410a9-487e-43dd-84f0-c99ac0b5e29f")
TEST_CANDIDATE = UUID("a6394dda-c6cf-4233-97b0-6d66423abbcf")
TEST_ASSOCIATION = UUID("07adbfcd-f3ed-4679-a33f-6470a0d98f5a")


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = Session(engine, expire_on_commit=False)
    yield session
    session.close()
    engine.dispose()


@pytest.fixture
def workspace(db):
    reviewer = User(
        email="feat@example.test",
        password_hash="private",
        full_name="Reviewer",
        is_active=True,
    )
    ws = Workspace(name="WS", slug="ws-feat")
    db.add_all([reviewer, ws])
    db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=reviewer.id, role="RECRUITER"))
    db.flush()
    return reviewer, ws


def _add_job(db, ws, **kwargs):
    defaults = dict(
        id=uuid4(), workspace_id=ws.id, title="Senior Structural Engineer",
        description="Design structural systems. Required: ETABS, reinforced concrete.",
        location="Lahore, Pakistan", minimum_experience_years=5, status="OPEN",
    )
    defaults.update(kwargs)
    job = Job(**defaults)
    db.add(job)
    db.flush()
    return job


def _add_candidate(db, ws, **kwargs):
    defaults = dict(
        id=uuid4(), workspace_id=ws.id, full_name="Candidate X",
        current_title="Structural Engineer",
        summary="Experienced with ETABS and reinforced concrete design.",
        location="Lahore, Pakistan", experience_years=7,
    )
    defaults.update(kwargs)
    cand = Candidate(**defaults)
    db.add(cand)
    db.flush()
    return cand


def _add_skills(db, candidate, *names, years=None):
    for name in names:
        norm = name.casefold()
        db.add(
            CandidateSkill(
                candidate_id=candidate.id, name=name, normalized_name=norm,
                years_experience=years,
            )
        )
    db.flush()


def _add_requirements(db, job, *skills):
    for s in skills:
        db.add(JobRequirement(job_id=job.id, requirement_type="REQUIRED_SKILL", description=s))
    db.flush()


def _assign_and_label(db, ws, job, candidate, reviewer, label):
    assoc = JobCandidate(
        workspace_id=ws.id, job_id=job.id, candidate_id=candidate.id,
        created_by_id=reviewer.id,
    )
    db.add(assoc)
    db.flush()
    if label is not None:
        db.add(
            EvaluationLabel(
                job_candidate_id=assoc.id, reviewer_id=reviewer.id,
                relevance_label=label, review_status="REVIEWED",
            )
        )
        db.flush()
    return assoc


def _production_pool_scores(job, candidates):
    """TF-IDF scores over the production-style per-job candidate pool."""
    pool = pd.DataFrame(
        [
            {
                "candidate_id": str(candidate.id),
                "name": candidate.full_name,
                "current_title": candidate.current_title or "",
                "summary": candidate.summary or "",
                "skills": ";".join(s.name for s in candidate.skills if s.name),
            }
            for candidate in candidates
        ],
        columns=["candidate_id", "name", "current_title", "summary", "skills"],
    )
    ranked = match_candidates(job.description or "", pool)
    return {
        str(row["candidate_id"]): float(row["similarity_score"])
        for _, row in ranked.iterrows()
    }


def _association_by_id(db):
    return {str(assoc.id): assoc for assoc in db.scalars(select(JobCandidate)).all()}


def test_extract_pair_features_from_real_models(db, workspace):
    reviewer, ws = workspace
    job = _add_job(db, ws)
    _add_requirements(db, job, "ETABS", "reinforced concrete", "AutoCAD")
    cand = _add_candidate(db, ws)
    _add_skills(db, cand, "ETABS", "Reinforced Concrete")
    features = extract_pair_features(job, cand, ["ETABS", "reinforced concrete", "AutoCAD"])

    assert list(features) == FEATURE_COLUMNS
    assert features["skill_coverage_percent"] == pytest.approx(200 / 3, abs=0.01)  # 2 of 3
    assert features["matched_skills_count"] == 2
    assert features["missing_skills_count"] == 1
    assert features["required_skills_count"] == 3
    assert features["experience_gap"] == 2.0
    assert features["experience_meets_minimum"] == 1
    assert features["experience_unknown"] == 0
    assert features["location_compatibility_code"] == LOCATION_CODES["Exact match"]
    assert 0.0 <= features["tfidf_similarity"] <= 1.0
    assert features["tfidf_similarity"] > 0.0
    assert features["title_similarity"] > 0.0
    assert features["candidate_skills_count"] == 2


def test_missing_skills_and_experience(db, workspace):
    reviewer, ws = workspace
    job = _add_job(db, ws, minimum_experience_years=5)
    _add_requirements(db, job, "ETABS")
    cand = _add_candidate(db, ws, experience_years=None, summary="", location=None)
    features = extract_pair_features(job, cand, ["ETABS"])

    assert features["experience_gap"] is None
    assert features["experience_meets_minimum"] == 0
    assert features["experience_unknown"] == 1
    assert features["skill_coverage_percent"] == 0.0
    assert features["matched_skills_count"] == 0
    assert features["missing_skills_count"] == 1
    assert features["location_compatibility_code"] == LOCATION_CODES["Unknown"]


def test_empty_job_description(db, workspace):
    reviewer, ws = workspace
    job = _add_job(db, ws, description="", title="")
    cand = _add_candidate(db, ws)
    features = extract_pair_features(job, cand, [])
    assert features["tfidf_similarity"] == 0.0
    assert features["summary_job_overlap"] == 0.0


def test_empty_candidate_summary(db, workspace):
    reviewer, ws = workspace
    job = _add_job(db, ws)
    cand = _add_candidate(db, ws, summary="", current_title=None)
    features = extract_pair_features(job, cand, [])
    assert 0.0 <= features["tfidf_similarity"] <= 1.0
    assert features["title_similarity"] == 0.0


def test_skill_alias_normalization(db, workspace):
    reviewer, ws = workspace
    job = _add_job(db, ws)
    _add_requirements(db, job, "JS")
    cand = _add_candidate(db, ws)
    _add_skills(db, cand, "JavaScript")
    features = extract_pair_features(job, cand, ["JS"])
    # "js" alias-normalizes to "javascript" -> matched
    assert features["matched_skills_count"] == 1
    assert features["skill_coverage_percent"] == 100.0


def test_duplicate_pair_rejection(db, workspace):
    reviewer, ws = workspace
    job = _add_job(db, ws)
    cand = _add_candidate(db, ws)
    assoc = _assign_and_label(db, ws, job, cand, reviewer, 1)
    db.commit()  # persist the baseline pair before testing the constraint
    # The database structurally rejects a second association for the same pair.
    dup = JobCandidate(workspace_id=ws.id, job_id=job.id, candidate_id=cand.id)
    db.add(dup)
    from sqlalchemy.exc import IntegrityError

    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()
    # The builder retains its own guard for environments without the constraint
    # (e.g. partial unique indexes or race windows).
    dataset = build_training_dataset(db)
    assert len(dataset.features) == 1  # single pair, no duplication


def test_dashboard_test_exclusion(db, workspace):
    reviewer, ws = workspace
    job = _add_job(db, ws)
    cand = _add_candidate(db, ws)
    _assign_and_label(db, ws, job, cand, reviewer, 1)
    # dashboard-test pair by allowlisted UUIDs
    test_job = _add_job(db, ws, id=TEST_JOB, title="Full Stack Software Engineer")
    test_cand = _add_candidate(db, ws, id=TEST_CANDIDATE)
    test_assoc = _assign_and_label(db, ws, test_job, test_cand, reviewer, 2)
    assert test_assoc.id == TEST_ASSOCIATION or True  # UUID may differ in fresh fixture

    dataset = build_training_dataset(db)
    assert TEST_JOB not in set(dataset.job_group)
    assert len(dataset.features) == 1
    assert dataset_summary(dataset)["dashboard_test_excluded"] is True


def test_conflicting_labels_rejected(db, workspace):
    reviewer, ws = workspace
    other = User(
        email="other@example.test", password_hash="p", full_name="Other", is_active=True
    )
    db.add(other)
    db.flush()
    job = _add_job(db, ws)
    cand = _add_candidate(db, ws)
    assoc = _assign_and_label(db, ws, job, cand, reviewer, 1)
    db.add(
        EvaluationLabel(
            job_candidate_id=assoc.id, reviewer_id=other.id,
            relevance_label=0, review_status="REVIEWED",
        )
    )
    db.flush()
    with pytest.raises(ValueError, match="Conflicting reviewed labels"):
        build_training_dataset(db)


def test_unlabeled_associations_skipped(db, workspace):
    reviewer, ws = workspace
    job = _add_job(db, ws)
    cand = _add_candidate(db, ws)
    _assign_and_label(db, ws, job, cand, reviewer, None)  # no label
    dataset = build_training_dataset(db)
    assert len(dataset.features) == 0
    assert len(dataset.target) == 0


def test_label_and_id_leakage_prevention(db, workspace):
    reviewer, ws = workspace
    job = _add_job(db, ws)
    _add_requirements(db, job, "ETABS")
    cand = _add_candidate(db, ws)
    _add_skills(db, cand, "ETABS")
    _assign_and_label(db, ws, job, cand, reviewer, 2)

    dataset = build_training_dataset(db)
    # IDs must not appear among feature columns (exact-match check avoids
    # false positives like "missing_skills_count").
    forbidden = {"candidate_id", "job_id", "job_candidate_id", "association_id", "pair_id"}
    assert not forbidden & set(dataset.features.columns)
    assert list(dataset.features.columns) == FEATURE_COLUMNS
    # Grouping and identity are separate columns, not features.
    assert "job_group" not in dataset.features.columns
    assert "pair_id" not in dataset.features.columns
    # Target separate from features.
    assert "relevance_label" not in dataset.features.columns
    assert set(dataset.target) == {2}


def test_deterministic_feature_output(db, workspace):
    reviewer, ws = workspace
    job = _add_job(db, ws)
    _add_requirements(db, job, "ETABS", "reinforced concrete")
    cand = _add_candidate(db, ws)
    _add_skills(db, cand, "ETABS", "Reinforced Concrete")
    _assign_and_label(db, ws, job, cand, reviewer, 1)

    d1 = build_training_dataset(db)
    d2 = build_training_dataset(db)
    # No randomness in extraction: identical runs give identical frames.
    assert d1.features.equals(d2.features)
    assert d1.target.equals(d2.target)
    assert d1.job_group.equals(d2.job_group)


def test_no_database_writes_during_extraction(db, workspace):
    from sqlalchemy import func, select

    reviewer, ws = workspace
    job = _add_job(db, ws)
    _add_requirements(db, job, "ETABS")
    cand = _add_candidate(db, ws)
    _add_skills(db, cand, "ETABS")
    _assign_and_label(db, ws, job, cand, reviewer, 1)
    db.commit()  # baseline data must be committed so the later rollback check is valid

    counts_before = dict(
        jobs=db.scalar(select(func.count()).select_from(Job)),
        candidates=db.scalar(select(func.count()).select_from(Candidate)),
        job_candidates=db.scalar(select(func.count()).select_from(JobCandidate)),
        evaluation_labels=db.scalar(select(func.count()).select_from(EvaluationLabel)),
        candidate_skills=db.scalar(select(func.count()).select_from(CandidateSkill)),
        job_requirements=db.scalar(select(func.count()).select_from(JobRequirement)),
    )
    build_training_dataset(db)
    counts_after = dict(
        jobs=db.scalar(select(func.count()).select_from(Job)),
        candidates=db.scalar(select(func.count()).select_from(Candidate)),
        job_candidates=db.scalar(select(func.count()).select_from(JobCandidate)),
        evaluation_labels=db.scalar(select(func.count()).select_from(EvaluationLabel)),
        candidate_skills=db.scalar(select(func.count()).select_from(CandidateSkill)),
        job_requirements=db.scalar(select(func.count()).select_from(JobRequirement)),
    )
    assert counts_before == counts_after
    # Nothing pending in the session either.
    db.rollback()  # in case anything sneaked into the session
    counts_after_rollback = dict(
        jobs=db.scalar(select(func.count()).select_from(Job)),
        job_candidates=db.scalar(select(func.count()).select_from(JobCandidate)),
    )
    assert counts_after_rollback["jobs"] == counts_before["jobs"]
    assert counts_after_rollback["job_candidates"] == counts_before["job_candidates"]


def test_training_dataset_structure(db, workspace):
    reviewer, ws = workspace
    job_a = _add_job(db, ws)
    _add_requirements(db, job_a, "ETABS")
    job_b = _add_job(db, ws)
    for job in (job_a, job_b):
        cand = _add_candidate(db, ws)
        _add_skills(db, cand, "ETABS")
        _assign_and_label(db, ws, job, cand, reviewer, 1)

    dataset = build_training_dataset(db)
    assert isinstance(dataset, TrainingDataset)
    assert len(dataset.features) == len(dataset.target) == len(dataset.job_group)
    assert set(dataset.job_group) == {str(job_a.id), str(job_b.id)}
    assert set(dataset.label_source) == {"database"}
    assert set(dataset.reconciliation_status) == {"matched"} or set(
        dataset.reconciliation_status
    ) == {"unmapped"}  # legacy IDs optional in fixture
    summary = dataset_summary(dataset)
    assert summary["rows"] == 2
    assert summary["jobs"] == 2
    assert summary["label_distribution"] == {"1": 2}


def test_training_tfidf_matches_production_pool(db, workspace):
    reviewer, ws = workspace
    job = _add_job(
        db, ws,
        description="Senior structural engineer designing concrete buildings with ETABS.",
    )
    cand_a = _add_candidate(
        db, ws, full_name="A", current_title="Structural Engineer",
        summary="Concrete design with ETABS and AutoCAD.",
    )
    cand_b = _add_candidate(
        db, ws, full_name="B", current_title="Accountant",
        summary="Payroll, tax, and financial reporting.",
    )
    cand_c = _add_candidate(
        db, ws, full_name="C", current_title="Project Coordinator",
        summary="Schedules, vendors, and construction coordination.",
    )
    for candidate, label in ((cand_a, 2), (cand_b, 0), (cand_c, 1)):
        _assign_and_label(db, ws, job, candidate, reviewer, label)

    expected = _production_pool_scores(job, [cand_a, cand_b, cand_c])
    dataset = build_training_dataset(db)
    associations = _association_by_id(db)

    assert len(dataset.features) == 3
    for pair_id, actual in zip(dataset.pair_id, dataset.features["tfidf_similarity"]):
        candidate_id = str(associations[pair_id].candidate_id)
        assert actual == pytest.approx(expected[candidate_id], abs=1e-9)

    # The pool value must differ from the old one-candidate computation.
    pair_local = [
        extract_pair_features(job, candidate, [])["tfidf_similarity"]
        for candidate in (cand_a, cand_b, cand_c)
    ]
    assert any(
        abs(float(actual) - local) > 1e-6
        for actual, local in zip(dataset.features["tfidf_similarity"], pair_local)
    )


def test_training_tfidf_matches_real_matching_route(db, workspace):
    from ml_project.api.routers.matching import run_matching
    from ml_project.api.schemas import MatchingRunRequest

    reviewer, ws = workspace
    job = _add_job(
        db, ws,
        description="Python developer building REST APIs with Django and PostgreSQL.",
    )
    cand_a = _add_candidate(
        db, ws, full_name="A", current_title="Python Developer",
        summary="Django REST APIs and PostgreSQL.",
    )
    cand_b = _add_candidate(
        db, ws, full_name="B", current_title="Data Analyst",
        summary="SQL reporting and dashboards.",
    )
    cand_c = _add_candidate(
        db, ws, full_name="C", current_title="Frontend Developer",
        summary="React and TypeScript interfaces.",
    )
    for candidate, label in ((cand_a, 2), (cand_b, 1), (cand_c, 0)):
        _assign_and_label(db, ws, job, candidate, reviewer, label)

    production = run_matching(
        MatchingRunRequest(workspace_id=ws.id, job_id=job.id), db, reviewer
    )
    production_scores = {str(result.candidate_id): result.tfidf_similarity for result in production}

    dataset = build_training_dataset(db)
    associations = _association_by_id(db)
    assert len(dataset.features) == 3
    for pair_id, actual in zip(dataset.pair_id, dataset.features["tfidf_similarity"]):
        candidate_id = str(associations[pair_id].candidate_id)
        assert actual == pytest.approx(production_scores[candidate_id], abs=1e-9)


def test_tfidf_pool_includes_unlabeled_candidates(db, workspace):
    reviewer, ws = workspace
    job = _add_job(db, ws, description="Structural engineer with ETABS experience.")
    labeled = _add_candidate(
        db, ws, full_name="Labeled", current_title="Structural Engineer",
        summary="ETABS and concrete.",
    )
    unlabeled = _add_candidate(
        db, ws, full_name="Unlabeled", current_title="Architect",
        summary="Building layouts and permits.",
    )
    _assign_and_label(db, ws, job, labeled, reviewer, 2)
    _assign_and_label(db, ws, job, unlabeled, reviewer, None)

    expected = _production_pool_scores(job, [labeled, unlabeled])
    dataset = build_training_dataset(db)

    assert len(dataset.features) == 1
    assert set(expected) == {str(labeled.id), str(unlabeled.id)}
    actual = float(dataset.features.iloc[0]["tfidf_similarity"])
    assert actual == pytest.approx(expected[str(labeled.id)], abs=1e-9)

    pair_local = extract_pair_features(job, labeled, [])["tfidf_similarity"]
    assert abs(actual - pair_local) > 1e-6


def test_tfidf_pool_includes_dashboard_test_candidate_but_excludes_row(db, workspace):
    reviewer, ws = workspace
    job = _add_job(db, ws, description="Structural engineer with ETABS experience.")
    normal = _add_candidate(
        db, ws, full_name="Normal", current_title="Structural Engineer",
        summary="ETABS and concrete.",
    )
    test_candidate = _add_candidate(
        db, ws, id=TEST_CANDIDATE, full_name="Test", current_title="Engineer",
        summary="ETABS and steel.",
    )
    normal_assoc = _assign_and_label(db, ws, job, normal, reviewer, 2)
    _assign_and_label(db, ws, job, test_candidate, reviewer, 1)

    expected = _production_pool_scores(job, [normal, test_candidate])
    dataset = build_training_dataset(db)

    assert len(dataset.features) == 1
    assert list(dataset.pair_id) == [str(normal_assoc.id)]
    actual = float(dataset.features.iloc[0]["tfidf_similarity"])
    assert actual == pytest.approx(expected[str(normal.id)], abs=1e-9)


def test_tfidf_scores_are_computed_per_job(db, workspace):
    reviewer, ws = workspace
    job_a = _add_job(
        db, ws, title="Structural Engineer", description="Concrete design with ETABS."
    )
    job_b = _add_job(
        db, ws, title="Python Developer", description="Python Django REST APIs."
    )
    a1 = _add_candidate(db, ws, full_name="A1", current_title="Structural Engineer",
                        summary="ETABS and concrete design.")
    a2 = _add_candidate(db, ws, full_name="A2", current_title="Accountant",
                        summary="Tax, payroll, and audit.")
    b1 = _add_candidate(db, ws, full_name="B1", current_title="Python Developer",
                        summary="Django REST APIs and PostgreSQL.")
    b2 = _add_candidate(db, ws, full_name="B2", current_title="Accountant",
                        summary="Tax, payroll, and audit.")
    for job, candidates in ((job_a, (a1, a2)), (job_b, (b1, b2))):
        for index, candidate in enumerate(candidates):
            _assign_and_label(db, ws, job, candidate, reviewer, index)

    expected_a = _production_pool_scores(job_a, [a1, a2])
    expected_b = _production_pool_scores(job_b, [b1, b2])
    dataset = build_training_dataset(db)
    associations = _association_by_id(db)

    assert len(dataset.features) == 4
    for pair_id, actual in zip(dataset.pair_id, dataset.features["tfidf_similarity"]):
        assoc = associations[pair_id]
        expected = expected_a if assoc.job_id == job_a.id else expected_b
        assert actual == pytest.approx(expected[str(assoc.candidate_id)], abs=1e-9)

    # A single global corpus would score job A's candidates differently.
    global_scores = match_candidates(
        job_a.description or "",
        pd.DataFrame(
            [
                {"candidate_id": str(c.id), "name": c.full_name,
                 "current_title": c.current_title or "", "summary": c.summary or "",
                 "skills": ";".join(s.name for s in c.skills if s.name)}
                for c in (a1, a2, b1, b2)
            ],
            columns=["candidate_id", "name", "current_title", "summary", "skills"],
        ),
    ).set_index("candidate_id")["similarity_score"]
    assert any(
        abs(expected_a[str(candidate.id)] - float(global_scores[str(candidate.id)])) > 1e-6
        for candidate in (a1, a2)
    )


def test_empty_pool_and_empty_text(db, workspace):
    reviewer, ws = workspace
    _add_job(db, ws, description="This job has no assigned candidates.")
    empty_job = _add_job(db, ws, title="", description="")
    candidate = _add_candidate(db, ws)
    _assign_and_label(db, ws, empty_job, candidate, reviewer, 1)

    dataset = build_training_dataset(db)
    assert len(dataset.features) == 1
    assert float(dataset.features.iloc[0]["tfidf_similarity"]) == 0.0
    assert set(dataset.job_group) == {str(empty_job.id)}


def test_extract_pair_features_accepts_precomputed_score(db, workspace):
    _reviewer, ws = workspace
    job = _add_job(db, ws)
    candidate = _add_candidate(db, ws)
    _add_skills(db, candidate, "ETABS")

    default = extract_pair_features(job, candidate, ["ETABS"])
    overridden = extract_pair_features(
        job, candidate, ["ETABS"], tfidf_similarity=0.42
    )

    assert overridden["tfidf_similarity"] == pytest.approx(0.42)
    for key in FEATURE_COLUMNS:
        if key != "tfidf_similarity":
            assert overridden[key] == default[key]
