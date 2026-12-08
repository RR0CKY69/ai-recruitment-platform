"""Request and response schemas for authentication endpoints."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator


class RegisterRequest(BaseModel):
    """User registration details; password is a plaintext string from the client."""

    model_config = ConfigDict(extra="forbid")

    full_name: str = Field(min_length=1, max_length=200)
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=8, max_length=1024)
    workspace_name: str = Field(min_length=1, max_length=200)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        normalized = value.strip().casefold()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", normalized):
            raise ValueError("Enter a valid email address.")
        return normalized

    @field_validator("full_name")
    @classmethod
    def non_blank_full_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank.")
        return stripped

    @field_validator("workspace_name")
    @classmethod
    def non_blank_workspace_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank.")
        return stripped


class LoginRequest(BaseModel):
    """Login credentials; SecretStr avoids plaintext in model representations."""

    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=320)
    password: SecretStr = Field(min_length=1, max_length=1024)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        normalized = value.strip().casefold()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", normalized):
            raise ValueError("Enter a valid email address.")
        return normalized


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class CurrentUserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: str
    full_name: str
    is_active: bool


class WorkspaceMembershipResponse(BaseModel):
    """Workspace details limited to the authenticated user's membership."""

    workspace_id: UUID
    name: str
    slug: str
    role: Literal["ADMIN", "RECRUITER"]



class WorkspaceDetailResponse(BaseModel):
    """Workspace details and the authenticated user's role."""

    workspace_id: UUID
    name: str
    slug: str
    role: Literal["ADMIN", "RECRUITER"]


class WorkspaceMemberResponse(BaseModel):
    """Public details for one workspace member."""

    membership_id: UUID
    user_id: UUID
    full_name: str
    email: str
    role: Literal["ADMIN", "RECRUITER"]
    created_at: datetime


class AddWorkspaceMemberRequest(BaseModel):
    """Add an existing registered user to a workspace."""

    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=320)
    role: Literal["ADMIN", "RECRUITER"] = "RECRUITER"

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        normalized = value.strip().casefold()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", normalized):
            raise ValueError("Enter a valid email address.")
        return normalized


class UpdateWorkspaceMemberRoleRequest(BaseModel):
    """Change an existing member's workspace role."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["ADMIN", "RECRUITER"]


class UpdateWorkspaceRequest(BaseModel):
    """Update workspace settings."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)

    @field_validator("name")
    @classmethod
    def non_blank_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Workspace name cannot be blank.")
        return stripped

class JobResponse(BaseModel):
    """Workspace-visible job fields, excluding internal creator and audit data."""

    id: UUID
    workspace_id: UUID
    legacy_job_id: str | None
    title: str
    description: str
    required_skills: list[str]
    minimum_experience_years: int | None
    location: str | None
    employment_type: str | None
    status: str
    candidate_count: int


class JobRequest(BaseModel):
    """Fields for creating or updating one workspace job."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: UUID
    title: str = Field(min_length=1, max_length=250)
    description: str = Field(min_length=1)
    required_skills: list[str] = Field(default_factory=list)
    employment_type: str | None = Field(default=None, max_length=100)
    location: str | None = Field(default=None, max_length=250)
    minimum_experience_years: int | None = Field(default=None, ge=0)
    status: Literal["DRAFT", "OPEN", "ON_HOLD", "CLOSED"] = "OPEN"

    @field_validator("title", "description")
    @classmethod
    def non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank.")
        return stripped

    @field_validator("employment_type", "location", mode="before")
    @classmethod
    def empty_to_none(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        return value

    @field_validator("required_skills")
    @classmethod
    def normalize_and_dedup_skills(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        normalized: list[str] = []
        for skill in value:
            cleaned = skill.strip()
            if not cleaned:
                continue
            key = cleaned.casefold()
            if key not in seen:
                seen.add(key)
                normalized.append(cleaned)
        return normalized


class JobDocumentDraft(BaseModel):
    """Structured job fields extracted from an uploaded document for review."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    description: str | None = None
    required_skills: list[str] = Field(default_factory=list)
    employment_type: str | None = None
    location: str | None = None
    minimum_experience_years: int | None = Field(default=None, ge=0)
    extracted_text: str = ""
    extraction_notes: list[str] = Field(default_factory=list)


class JobDocumentImportResponse(BaseModel):
    parsed_job: JobDocumentDraft | None


class CandidateImportPreviewRow(BaseModel):
    row_number: int
    full_name: str
    email: str
    current_title: str | None
    summary: str
    experience_years: int | None
    location: str | None
    skills: list[str]
    linkedin_url: str | None
    errors: list[str]
    existing_candidate_id: UUID | None = None
    already_assigned: bool = False


class CandidateImportPreviewResponse(BaseModel):
    headers: list[str]
    mapping: dict[str, str]
    rows: list[CandidateImportPreviewRow]
    summary: dict[str, int]


class CandidateImportExecutionResponse(BaseModel):
    summary: dict[str, int]
    rows: list[dict[str, object]]


class CandidateSkillResponse(BaseModel):
    """Candidate skill details suitable for workspace members."""

    name: str
    normalized_name: str
    years_experience: int | None


class CandidateSourceResponse(BaseModel):
    """Allowlisted source details; internal source metadata is omitted."""

    provider: str
    source_record_id: str | None
    source_url: str | None
    authorized_basis: str | None


class CandidateResponse(BaseModel):
    """Workspace-visible candidate profile, excluding internal fields."""

    id: UUID
    workspace_id: UUID
    legacy_candidate_id: str | None
    full_name: str
    email: str | None
    current_title: str | None
    summary: str
    skills: list[CandidateSkillResponse]
    sources: list[CandidateSourceResponse]
    experience_years: int | None
    location: str | None


class CandidateMatchingSummaryResponse(BaseModel):
    """Stored matching values available for one existing candidate/job association."""

    model_name: str
    model_version: str
    tfidf_similarity: float | None
    skill_coverage: float | None
    experience_compatibility: str | None
    location_compatibility: str | None
    hybrid_score: float | None
    updated_at: datetime


class CandidateAssociatedJobResponse(BaseModel):
    """Workspace job association and any stored matching snapshots."""

    job_id: UUID
    title: str
    status: str
    stage: str
    matching_results: list[CandidateMatchingSummaryResponse]


class CandidateDetailResponse(CandidateResponse):
    """Candidate profile plus workspace-scoped job associations."""

    associated_jobs: list[CandidateAssociatedJobResponse]


class CandidateSourceInput(BaseModel):
    """Source details provided when creating or updating one candidate profile."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1, max_length=150)
    source_record_id: str | None = Field(default=None, max_length=300)
    source_url: str | None = Field(default=None, max_length=2048)
    authorized_basis: str | None = Field(default=None, max_length=300)

    @field_validator("provider", "authorized_basis")
    @classmethod
    def non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank.")
        return stripped

    @field_validator("source_url")
    @classmethod
    def valid_url(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if not re.fullmatch(r"https?://[^\s]+", stripped):
            raise ValueError("Enter a valid source URL.")
        return stripped


class CandidateRequest(BaseModel):
    """Fields for creating or updating one workspace candidate profile."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: UUID
    full_name: str = Field(min_length=1, max_length=200)
    email: str = Field(min_length=1, max_length=320)
    current_title: str | None = Field(default=None, max_length=250)
    summary: str = Field(min_length=1)
    experience_years: int | None = Field(default=None, ge=0)
    location: str | None = Field(default=None, max_length=250)
    skills: list[str] = Field(default_factory=list)
    sources: list[CandidateSourceInput] = Field(default_factory=list)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        normalized = value.strip().casefold()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", normalized):
            raise ValueError("Enter a valid email address.")
        return normalized

    @field_validator("full_name")
    @classmethod
    def non_blank_full_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank.")
        return stripped

    @field_validator("summary")
    @classmethod
    def non_blank_summary(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank.")
        return stripped

    @field_validator("current_title", "location", mode="before")
    @classmethod
    def empty_to_none(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        return value.strip() if isinstance(value, str) else value

    @field_validator("skills")
    @classmethod
    def normalize_and_dedup_skills(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        normalized: list[str] = []
        for skill in value:
            cleaned = skill.strip()
            if not cleaned:
                continue
            key = cleaned.casefold()
            if key not in seen:
                seen.add(key)
                normalized.append(cleaned)
        return normalized


class CandidateProfileResponse(BaseModel):
    """Candidate profile returned by create and update endpoints; includes email."""

    id: UUID
    workspace_id: UUID
    legacy_candidate_id: str | None
    full_name: str
    email: str | None
    current_title: str | None
    summary: str
    skills: list[CandidateSkillResponse]
    sources: list[CandidateSourceResponse]
    experience_years: int | None
    location: str | None


class ResumeCandidateDraft(BaseModel):
    """Parsed resume draft for user review before saving a candidate profile."""

    model_config = ConfigDict(extra="forbid")

    full_name: str | None = None
    email: str | None = None
    current_title: str | None = None
    summary: str | None = None
    experience_years: int | None = None
    location: str | None = None
    skills: list[str] = Field(default_factory=list)
    sources: list[CandidateSourceInput] = Field(default_factory=list)


class ResumeUploadResponse(BaseModel):
    """Response for resume upload; parsed_candidate may be null when nothing useful is extracted."""

    parsed_candidate: ResumeCandidateDraft | None


class AssignCandidateRequest(BaseModel):
    """IDs needed to assign one workspace candidate to one workspace job."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: UUID
    candidate_id: UUID


class JobCandidateAssignmentResponse(BaseModel):
    """Assigned candidate card returned by job-candidate assignment endpoints."""

    candidate_id: UUID
    workspace_id: UUID
    full_name: str
    email: str | None
    current_title: str | None
    summary: str
    experience_years: int | None
    location: str | None
    skills: list[CandidateSkillResponse]
    sources: list[CandidateSourceResponse]
    stage: str


class UpdateJobCandidateStageRequest(BaseModel):
    """Stage update for one existing job-candidate assignment in a workspace."""

    model_config = ConfigDict(extra="forbid")

    stage: Literal["SOURCED", "REVIEWING", "SHORTLISTED", "REJECTED", "HIRED"]


class ShortlistCreateRequest(BaseModel):
    """IDs needed to shortlist one job-candidate pair in a workspace."""

    workspace_id: UUID
    job_id: UUID
    candidate_id: UUID


class ShortlistResponse(BaseModel):
    """Public shortlist and profile fields; excludes internal ORM data."""

    shortlist_id: UUID
    workspace_id: UUID
    job_id: UUID
    job_title: str
    candidate_id: UUID
    candidate_name: str
    current_title: str | None
    experience_years: int | None
    candidate_location: str | None
    shortlisted_at: datetime
    recruiter_id: UUID | None
    recruiter_name: str | None
    status: Literal["ACTIVE"]


class EvaluationNoteResponse(BaseModel):
    """A reviewer-authored note attached to one evaluation label."""

    note_id: UUID
    author_id: UUID
    author_name: str | None
    note: str


class LegacyIdConfirmRequest(BaseModel):
    """Human-confirmed legacy ID mapping for an unmapped job or candidate."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: UUID
    legacy_id: str = Field(min_length=1, max_length=100)


class ReviewProgressEntry(BaseModel):
    """Per-job review completion counts for measurability."""

    job_id: UUID
    legacy_job_id: str | None
    job_title: str
    total_pairs: int
    reviewed_pairs: int
    pending_pairs: int
    completion_percent: float


class LabelDistributionEntry(BaseModel):
    """Verified label counts by relevance class in one workspace."""

    label: int
    count: int


class ReconciliationIssueEntry(BaseModel):
    """A reconciliation issue visible to workspace members (no PII)."""

    kind: str
    job_id: str
    candidate_id: str
    detail: str


class DatasetReadinessResponse(BaseModel):
    """Workspace-scoped label-collection readiness metrics for ML planning.

    ``reviewed_pairs`` counts distinct job-candidate associations with at
    least one reviewed label in the workspace. Multiple reviewer labels for
    one association count as one reviewed pair.
    ``conflict_free_verified_pairs`` counts only labels that canonical
    reconciliation verified as conflict-free. Disputed or cross-source
    conflicts must not be treated as clean training data.
    """

    total_pairs: int
    reviewed_pairs: int
    pending_pairs: int
    completion_percent: float
    label_distribution: list[LabelDistributionEntry]
    conflict_free_label_distribution: list[LabelDistributionEntry]
    conflict_free_verified_pairs: int
    conflicts_total: int
    conflicts: list[ReconciliationIssueEntry]
    reconciliation_alert: str | None = None
    jobs_total: int
    jobs_complete: int
    jobs_incomplete: list[ReviewProgressEntry]
    unmapped_records: list[ReconciliationIssueEntry]
    duplicate_pairs: int
    target_verified_pairs: int = 300
    target_class2_examples: int = 50
    target_complete_job_groups: int = 20
    target_jobs: int = 20


class EvaluationResponse(BaseModel):
    """Workspace evaluation entry; a missing label represents an unreviewed pair."""

    evaluation_id: UUID | None
    workspace_id: UUID
    job_id: UUID
    legacy_job_id: str | None
    job_title: str
    candidate_id: UUID
    legacy_candidate_id: str | None
    candidate_name: str
    current_title: str | None
    relevance_label: int | None
    review_status: Literal["reviewed", "needs_human_review"]
    reviewer_id: UUID | None
    reviewer_name: str | None
    notes: list[EvaluationNoteResponse]
    updated_at: datetime | None


class MatchingRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workspace_id: UUID
    job_id: UUID


class MatchingResultResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    job_id: UUID
    candidate_id: UUID
    candidate_name: str
    current_title: str | None = None
    tfidf_similarity: float | None = None
    skill_coverage: float | None = None
    experience_compatibility: str | None = None
    location_compatibility: str | None = None
    semantic_similarity: float | None = None
    hybrid_score: float | None = None
    explanation: dict[str, Any] = Field(default_factory=dict)


class MatchScoreBucketResponse(BaseModel):
    range: str
    count: int


class MatchScoreMetricDistributionResponse(BaseModel):
    score_scale: str
    total_scored_matches: int
    buckets: list[MatchScoreBucketResponse]


class MatchScoreDistributionResponse(BaseModel):
    experimental_combined_score: MatchScoreMetricDistributionResponse
    tfidf_similarity: MatchScoreMetricDistributionResponse


class EvaluationUpsertRequest(BaseModel):
    """Update the authenticated reviewer's label and optionally one of their notes."""
    workspace_id: UUID
    job_id: UUID
    candidate_id: UUID
    expected_updated_at: datetime | None
    relevance_label: int | None = Field(default=None, ge=0, le=2, strict=True)
    review_status: Literal["reviewed", "needs_human_review"]
    note: str | None = Field(default=None, min_length=1, max_length=10000)
    note_id: UUID | None = None

    @field_validator("note")
    @classmethod
    def note_must_contain_text(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("A note cannot be blank.")
        return value.strip() if value is not None else None

    @model_validator(mode="after")
    def status_requires_compatible_label(self):
        if self.review_status == "reviewed" and self.relevance_label is None:
            raise ValueError("A reviewed evaluation requires a relevance label.")
        if self.review_status == "needs_human_review" and self.relevance_label is not None:
            raise ValueError("An evaluation needing review cannot have a relevance label.")
        if self.review_status == "needs_human_review" and (self.note is not None or self.note_id):
            raise ValueError("Reviewer notes require a reviewed evaluation.")
        if self.note_id is not None and self.note is None:
            raise ValueError("A note is required when updating an existing note.")
        return self


# ---------------------------------------------------------------------------
# AI Matching Center (experimental capability surface)
# ---------------------------------------------------------------------------


class CapabilityStatusResponse(BaseModel):
    """Readiness of one ML capability, including its honest state."""

    key: str
    name: str
    purpose: str
    method: str
    state: Literal[
        "available",
        "experimental",
        "not_trained",
        "blocked_insufficient_data",
        "unavailable_dependency",
        "unavailable_model",
        "unavailable_integrity",
        "trainable",
    ]
    trained: bool
    evaluated: bool
    integration: str
    limitations: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class CapabilityCatalogResponse(BaseModel):
    workspace_id: UUID
    baseline: dict[str, Any]
    capabilities: list[CapabilityStatusResponse]
    registry: dict[str, Any]
    dataset: dict[str, Any] = Field(default_factory=dict)


class SuitabilityPredictRequest(BaseModel):
    workspace_id: UUID
    job_id: UUID


class RankingEntryResponse(BaseModel):
    rank: int
    candidate_id: UUID
    candidate_name: str | None = None
    predicted_class: str | None = None
    expected_relevance: float
    explanation_components: dict[str, Any] = Field(default_factory=dict)
    rationale: list[str] = Field(default_factory=list)
    tie_break_explanation: str


class RankingResponse(BaseModel):
    capability: str
    state: Literal["not_trained", "trainable", "experimental", "unavailable"]
    model_kind: Literal["heuristic", "trained"]
    basis: str
    model_version_id: str | None = None
    model_version: str | None = None
    dataset_fingerprint: str | None = None
    artifact_sha256: str | None = None
    readiness: dict[str, Any]
    limitations: list[str] = Field(default_factory=list)
    entries: list[RankingEntryResponse]


class SemanticStatusResponse(BaseModel):
    capability: str
    state: Literal[
        "experimental",
        "unavailable_dependency",
        "unavailable_model",
    ]
    provider_module: str
    model_name: str
    dependency_available: bool
    model_weights_available: bool
    available: bool
    evaluated: bool
    evaluation_status: Literal[
        "evaluated",
        "not_evaluated",
        "invalid_report",
        "model_mismatch",
        "fingerprint_mismatch",
    ]
    baseline: str
    install_hint: str | None = None
    weights_error: str | None = None
    resource_note: str | None = None
    provisioning_instructions: str | None = None
    evaluation_report: dict[str, Any] = Field(default_factory=dict)


class SemanticCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workspace_id: UUID
    job_id: UUID
    top_k: int = Field(default=5, ge=1, le=20)


class SemanticCompareResponse(BaseModel):
    capability: str
    state: str
    model_name: str | None = None
    n_candidates: int = 0
    pairs: list[dict[str, Any]] = Field(default_factory=list)
    semantic_ranking: list[UUID] = Field(default_factory=list)
    tfidf_ranking: list[dict[str, Any]] = Field(default_factory=list)
    ranking_overlap_at_5: float | None = None
    pearson_correlation: float | None = None
    inference_latency_ms: float | None = None
    evaluation_status: str
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    reason: str | None = None
    install_hint: str | None = None


class TimeToHireAnalyticsResponse(BaseModel):
    capability: str
    state: Literal["descriptive_only", "insufficient_history"]
    prediction_available: bool
    metrics: dict[str, Any] = Field(default_factory=dict)
    coverage: dict[str, Any] = Field(default_factory=dict)
    blockers: list[str] = Field(default_factory=list)


class LifecycleTimelineResponse(BaseModel):
    job_id: UUID
    workspace_id: UUID
    events: list[dict[str, Any]] = Field(default_factory=list)
    available: bool
    message: str | None = None


class SuitabilitySignals(BaseModel):
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    skill_coverage_percent: float
    experience_gap: float | None = None
    experience_unknown: bool
    tfidf_similarity: float
    location_compatibility: str


class SuitabilityPredictionResponse(BaseModel):
    candidate_id: UUID
    candidate_name: str
    predicted_label: int = Field(ge=0, le=2)
    predicted_class: str
    class_probabilities: dict[str, float] = Field(default_factory=dict)
    expected_relevance: float
    max_probability: float | None = None
    signals: SuitabilitySignals
    rationale: list[str] = Field(default_factory=list)


class SuitabilityResponse(BaseModel):
    capability: str
    state: str
    model_version_id: str
    algorithm: str
    lifecycle_status: str
    dataset_fingerprint: str
    feature_schema_version: str
    feature_columns: list[str]
    validation_strategy: str
    fold_count: int
    cross_validation_metrics: dict[str, Any]
    artifact_sha256: str | None = None
    predictions: list[SuitabilityPredictionResponse]
    class_labels: dict[int, str]
    uncalibrated_probabilities: bool
    human_review_required: bool
    warnings: list[str] = Field(default_factory=list)


class SegmentationSegmentResponse(BaseModel):
    segment: int
    label: str
    size: int
    profiles: dict[str, float]
    candidate_ids: list[UUID] = Field(default_factory=list)
    candidate_names: list[str] = Field(default_factory=list)


class SegmentationAssignmentResponse(BaseModel):
    candidate_id: UUID
    candidate_name: str
    segment: int
    segment_label: str = "Registered cluster"


class SegmentationResponse(BaseModel):
    capability: str
    state: str
    n_candidates: int
    n_clusters: int
    silhouette_score: float | None = None
    model_version_id: str | None = None
    model_version: str | None = None
    dataset_fingerprint: str | None = None
    artifact_sha256: str | None = None
    features: list[dict[str, str]] = Field(default_factory=list)
    segments: list[SegmentationSegmentResponse] = Field(default_factory=list)
    assignments: list[SegmentationAssignmentResponse]
    excluded_attributes: list[str] = Field(default_factory=list)
    stability_note: str = "Supplementary stability analysis is not part of the registered model history."
    warnings: list[str] = Field(default_factory=list)


class RetrainRequest(BaseModel):
    workspace_id: UUID


class RetrainResponse(BaseModel):
    model_version_id: str
    dataset_fingerprint: str
    lifecycle_status: str
    artifact_sha256: str | None = None
    eligibility: dict[str, Any]


# ---------------------------------------------------------------------------
# Dashboard overview (workspace-scoped, read-only)
# ---------------------------------------------------------------------------


class DashboardKpisResponse(BaseModel):
    active_jobs: int
    total_candidates: int
    matches: int
    reviewed: int
    pending_review: int


class DashboardActivityPointResponse(BaseModel):
    date: str
    matches: int
    reviewed: int


class DashboardJobCountResponse(BaseModel):
    job_id: UUID
    title: str
    count: int


class DashboardPipelineStageResponse(BaseModel):
    stage: str
    count: int


class DashboardRecentJobResponse(BaseModel):
    job_id: UUID
    title: str
    status: str
    candidate_count: int
    updated_at: datetime


class DashboardRecentCandidateResponse(BaseModel):
    candidate_id: UUID
    full_name: str
    current_title: str | None = None
    created_at: datetime


class DashboardRecentActivityResponse(BaseModel):
    id: UUID
    action: str
    entity_type: str
    created_at: datetime


class DashboardOverviewResponse(BaseModel):
    workspace_id: UUID
    kpis: DashboardKpisResponse
    activity: list[DashboardActivityPointResponse]
    candidates_per_job: list[DashboardJobCountResponse]
    pipeline: list[DashboardPipelineStageResponse]
    recent_jobs: list[DashboardRecentJobResponse]
    recent_candidates: list[DashboardRecentCandidateResponse]
    recent_activity: list[DashboardRecentActivityResponse]
    ai_capabilities: list[CapabilityStatusResponse]
    dataset: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Durable ML training jobs
# ---------------------------------------------------------------------------


class TrainingJobSubmitRequest(BaseModel):
    """Request to submit one model for durable (asynchronous) training."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: UUID
    model_type: Literal["suitability", "ranking", "segmentation"]

    @field_validator("model_type")
    @classmethod
    def non_blank_model_type(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("model_type cannot be blank.")
        return stripped


class TrainingJobSubmitAllRequest(BaseModel):
    """Request to submit every eligible model for durable training."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: UUID


class TrainingHistoryArchiveRequest(BaseModel):
    """Explicit confirmation to archive retryable training attempts."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: UUID
    confirmed: Literal[True]


class TrainingHistoryArchiveResponse(BaseModel):
    archived_queued_jobs: int
    archived_failed_jobs: int
    cancelled_outbox_events: int


class TrainingJobResponse(BaseModel):
    """Durable training job record, workspace-scoped."""

    id: UUID
    workspace_id: UUID
    requested_by_id: UUID
    model_type: str
    dataset_fingerprint: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifact_reference: str | None = None
    retry_count: int = 0
    error_details: str | None = None
    archived_at: datetime | None = None
    archived_from_status: str | None = None


class TrainingJobSubmitResponse(BaseModel):
    """Immediate response to a training submission: the job id and status."""

    job_id: UUID
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]


class TrainingJobListResponse(BaseModel):
    """Workspace-scoped training history."""

    jobs: list[TrainingJobResponse]


class ModelTrainingReadinessResponse(BaseModel):
    """Readiness to durably train one model type in a workspace."""

    model_type: str
    eligible: bool
    can_train_now: bool
    blockers: list[str] = Field(default_factory=list)
    reason: str
    dataset_fingerprint: str | None = None
    eligible_jobs: int = 0
    eligible_pairs: int = 0
    required_jobs: int = 0
    required_pairs: int = 0


class TrainingReadinessResponse(BaseModel):
    """Current model readiness for every trainable model type in a workspace."""

    workspace_id: UUID
    durable_training_available: bool
    models: list[ModelTrainingReadinessResponse]



# ---------------------------------------------------------------------------
# Operational health (durable training worker, outbox, registry)
# ---------------------------------------------------------------------------


class TrainingWorkerHealthEntry(BaseModel):
    """Non-secret operational state for one worker process."""

    worker_id: str
    deployment_id: str | None = None
    region: str
    topic: str
    consumer_group: str
    status: str
    configured: bool
    healthy: bool
    heartbeat_age_seconds: int | None = None
    last_heartbeat_at: datetime | None = None
    last_poll_success_at: datetime | None = None
    last_poll_success_age_seconds: int | None = None
    last_message_received_at: datetime | None = None
    last_claim_at: datetime | None = None
    last_job_completed_at: datetime | None = None
    poll_error_count: int = 0
    last_error_type: str | None = None
    last_error_at: datetime | None = None
    #: ``error`` classes raised by the last poll, if any (names only).
    queue_configuration_matches: bool | None = None


class QueuedJobSla(BaseModel):
    """Counts of jobs exceeding SLA in each non-terminal state."""

    queued_over_sla: int = 0
    running_lease_expired: int = 0
    failed_retry_exhausted: int = 0
    oldest_queued_age_seconds: int | None = None
    sla_seconds: int


class OutboxHealth(BaseModel):
    """Pending outbox publication state."""

    pending_count: int = 0
    oldest_pending_age_seconds: int | None = None
    failed_count: int = 0


class RegistryHealth(BaseModel):
    """Shared PostgreSQL model registry consistency summary."""

    registered_models: int = 0
    pending_registrations: int = 0
    failed_registrations: int = 0
    active_inference_models: int = 0
    #: Registered records whose artifact could not be found (checked lazily).
    missing_artifacts: int | None = None
    checksum_mismatches: int | None = None
    artifact_verification: Literal["not_checked", "ok", "issues", "unavailable"] = "not_checked"
    artifact_verification_note: str | None = None


class TrainingHealthResponse(BaseModel):
    """Protected operational health for the durable training pipeline.

    ``status`` is one of ``healthy`` / ``degraded`` / ``unavailable``. A worker
    is only reported healthy when it has *recently polled successfully*; being
    configured or having attempted a poll is never enough.
    """

    status: Literal["healthy", "degraded", "unavailable"]
    reasons: list[str] = Field(default_factory=list)
    checked_at: datetime
    durable_training_enabled: bool
    worker_stale_after_seconds: int
    workers: list[TrainingWorkerHealthEntry] = Field(default_factory=list)
    any_worker_healthy: bool = False
    outbox: OutboxHealth
    queued_jobs: QueuedJobSla
    registry: RegistryHealth
    queue_configuration: dict[str, Any] = Field(default_factory=dict)
