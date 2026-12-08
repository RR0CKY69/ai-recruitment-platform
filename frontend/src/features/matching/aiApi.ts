import { apiClient } from '../../services/apiClient'

export type CapabilityState =
  | 'available'
  | 'experimental'
  | 'not_trained'
  | 'blocked_insufficient_data'
  | 'unavailable_dependency'
  | 'unavailable_model'
  | 'unavailable_integrity'
  | 'trainable'

export interface CapabilityStatus {
  key: string
  name: string
  purpose: string
  method: string
  state: CapabilityState
  trained: boolean
  evaluated: boolean
  integration: string
  limitations: string[]
  details: Record<string, unknown>
}

export interface ModelTrainingReadiness {
  eligible: boolean
  can_train_now: boolean
  eligible_jobs: number
  required_jobs: number
  eligible_candidates: number
  required_candidates: number
  eligible_pairs: number
  required_pairs: number
  newly_eligible_pairs: number | null
  additional_jobs_required?: number
  additional_candidates_required?: number
  additional_pairs_required?: number
  previously_used?: {
    jobs: number | null
    candidates: number | null
    pairs: number | null
  }
  reason: string
  training_supported?: boolean
  training_unavailable_reason?: string
}

export interface DatasetAvailability {
  workspace_id: string
  current: {
    stored_jobs: number
    stored_pairs: number
    active_pairs: number
    removed_pairs: number
    reviewed_active_pairs: number
    eligible_jobs: number
    eligible_pairs: number
    ineligible_active_pairs: number
    eligible_job_ids: string[]
    label_distribution: Record<string, number>
    dataset_fingerprint: string
  }
  eligibility: {
    eligible: boolean
    pairs: number
    job_groups: number
    relevance_levels: number[]
    minimums: { pairs: number; job_groups: number; relevance_levels: number }
    blockers: string[]
  }
  last_successful_training: {
    model_version_id: string | null
    version: string | null
    lifecycle_status: string | null
    trained_at_utc: string | null
    rows_fitted: number | null
    jobs_in_training: number | null
    candidates_in_training: number | null
    dataset_fingerprint: string | null
    metrics?: { macro_f1?: number; balanced_accuracy?: number }
    experiment_id: string | null
    is_active_inference_model: boolean
    active_inference_model: {
      version: string | null
      rows_fitted: number | null
      jobs_in_training: number | null
      candidates_in_training: number | null
      trained_at_utc: string | null
      metrics?: { macro_f1?: number; balanced_accuracy?: number }
    } | null
    other_snapshots: {
      model_version_id: string | null
      version: string | null
      rows_fitted: number | null
      jobs_in_training: number | null
      trained_at_utc: string | null
      is_active_inference_model: boolean
      metrics?: { macro_f1?: number; balanced_accuracy?: number }
    }[]
  } | null
  pairs_pending_next_training: number | null
  newly_eligible_pairs: number | null
  new_data_comparable: boolean
  dataset_changed_since_last_training: boolean
  has_successful_training: boolean
  comparison: {
    available_jobs: number
    eligible_training_jobs: number
    last_training_jobs: number | null
    available_pairs: number
    eligible_training_pairs: number
    last_training_pairs: number | null
    note: string
  }
  retraining: {
    available: boolean
    is_automatic: false
    command: string
    note: string
    blockers: string[]
    training_supported?: boolean
    durable_tracking?: boolean
  }
}

export interface CapabilityCatalog {
  workspace_id: string
  baseline: { name: string; status: string; module: string }
  capabilities: CapabilityStatus[]
  registry: Record<string, unknown>
  dataset?: DatasetAvailability
}

export interface SuitabilityPrediction {
  candidate_id: string
  candidate_name: string
  predicted_label: number
  predicted_class: string
  class_probabilities: Record<string, number>
  expected_relevance: number
  max_probability: number | null
  signals: {
    matched_skills: string[]
    missing_skills: string[]
    skill_coverage_percent: number
    experience_gap: number | null
    experience_unknown: boolean
    tfidf_similarity: number
    location_compatibility: string | null
  }
  rationale: string[]
}

export interface SuitabilityResponse {
  capability: string
  state: string
  model_version_id: string
  algorithm: string
  lifecycle_status: string
  dataset_fingerprint: string
  feature_schema_version: string
  feature_columns: string[]
  validation_strategy: string
  fold_count: number
  cross_validation_metrics: {
    macro_f1?: number
    balanced_accuracy?: number
  }
  artifact_sha256: string | null
  predictions: SuitabilityPrediction[]
  class_labels: Record<string, string>
  uncalibrated_probabilities: boolean
  human_review_required: boolean
  warnings: string[]
}

export interface RankingEntry {
  rank: number
  candidate_id: string
  candidate_name: string | null
  predicted_class: string | null
  expected_relevance: number
  explanation_components: Record<string, number | null>
  rationale: string[]
  tie_break_explanation: string
}

export interface RankingResponse {
  capability: string
  state: 'experimental'
  model_kind: 'heuristic' | 'trained'
  basis: string
  model_version_id?: string | null
  model_version?: string | null
  dataset_fingerprint?: string | null
  artifact_sha256?: string | null
  readiness: RankingReadiness
  limitations: string[]
  entries: RankingEntry[]
}

export interface RankingReadiness {
  feasible_now: boolean
  state: 'not_trained' | 'trainable'
  reason: string
  jobs_needed?: number
  folds_passing?: number
  folds_required?: number
  jobs?: Record<string, { pairs: number; graded_levels: number[]; ready: boolean; gaps: string[] }>
  dataset?: { rows: number; jobs: number; fingerprint: string }
  folds?: { fold: number; validation_jobs: number; meets_gate: boolean }[]
}

export interface SemanticStatusResponse {
  capability: 'semantic_matching'
  state: 'experimental' | 'unavailable_dependency' | 'unavailable_model'
  provider_module: string
  model_name: string
  dependency_available: boolean
  model_weights_available: boolean
  available: boolean
  evaluated: boolean
  evaluation_status: string
  baseline: string
  install_hint: string | null
  weights_error: string | null
  resource_note: string | null
  provisioning_instructions: string | null
  evaluation_report: Record<string, unknown>
}

export interface SemanticCompareResponse {
  capability: string
  state: string
  model_name?: string | null
  n_candidates: number
  pairs: {
    candidate_id: string
    tfidf_similarity: number
    semantic_similarity: number
    tfidf_rank?: number
    semantic_rank?: number
  }[]
  semantic_ranking: string[]
  tfidf_ranking: {
    candidate_id: string
    tfidf_similarity: number
  }[]
  ranking_overlap_at_5?: number | null
  pearson_correlation?: number | null
  inference_latency_ms?: number | null
  evaluation_status: string
  limitations: string[]
  warnings: string[]
  reason?: string
  install_hint?: string
}

export interface TimeToHireAnalytics {
  capability: string
  state: 'descriptive_only' | 'insufficient_history'
  prediction_available: false
  metrics: {
    total_jobs_with_open_event: number
    total_jobs_with_fill_event: number
    jobs_with_complete_history: number
    median_time_to_fill_days: number | null
    mean_time_to_fill_days: number | null
    filled_jobs_included: number
    open_job_ages: { job_id: string; title: string; status: string; opened_at: string; age_days: number }[]
    stage_duration_distributions: { transition: string; count: number; median_days: number; mean_days: number }[]
  }
  coverage: {
    jobs_total: number
    jobs_with_lifecycle_events: number
    jobs_missing_open_event: number
    jobs_missing_fill_event: number
    complete_records: number
    coverage_percentage: number
  }
  blockers: string[]
}

export interface LifecycleTimeline {
  job_id: string
  workspace_id: string
  available: boolean
  message: string | null
  events: {
    kind: 'job' | 'stage'
    event_type: string
    occurred_at: string
    from_stage?: string | null
    to_stage?: string | null
    candidate_id?: string | null
    actor_id?: string | null
  }[]
}

export interface SegmentationResult {
  capability: string
  state: string
  n_candidates: number
  n_clusters: number
  silhouette_score: number | null
  segments: {
    segment: number
    label: string
    size: number
    profiles: Record<string, number>
    candidate_ids: string[]
    candidate_names: string[]
  }[]
  assignments: { candidate_id: string; candidate_name: string; segment: number; segment_label: string }[]
  features: { name: string; description: string; rationale: string }[]
  excluded_attributes: string[]
  stability_note: string
  warnings: string[]
}

export const fetchCapabilities = (workspaceId: string) =>
  apiClient
    .get<CapabilityCatalog>('/matching/capabilities', { params: { workspace_id: workspaceId } })
    .then(r => r.data)

export const predictSuitability = (workspaceId: string, jobId: string) =>
  apiClient
    .post<SuitabilityResponse>('/matching/suitability', { workspace_id: workspaceId, job_id: jobId })
    .then(r => r.data)

export const rankCandidates = (workspaceId: string, jobId: string) =>
  apiClient
    .post<RankingResponse>('/matching/ranking', { workspace_id: workspaceId, job_id: jobId })
    .then(r => r.data)

export const fetchSemanticStatus = (workspaceId: string, refresh = false) =>
  apiClient
    .get<SemanticStatusResponse>('/matching/semantic/status', {
      params: { workspace_id: workspaceId, ...(refresh ? { refresh: true } : {}) },
    })
    .then(r => r.data)

export const compareSemantic = (workspaceId: string, jobId: string) =>
  apiClient
    .post<SemanticCompareResponse>('/matching/semantic/compare', {
      workspace_id: workspaceId,
      job_id: jobId,
    })
    .then(r => r.data)

export const fetchTimeToHireAnalytics = (workspaceId: string) =>
  apiClient
    .get<TimeToHireAnalytics>('/matching/time-to-hire/analytics', { params: { workspace_id: workspaceId } })
    .then(r => r.data)

export const fetchLifecycleTimeline = (workspaceId: string, jobId: string) =>
  apiClient
    .get<LifecycleTimeline>('/matching/time-to-hire/timeline', {
      params: { workspace_id: workspaceId, job_id: jobId },
    })
    .then(r => r.data)

export const fetchSegmentation = (workspaceId: string) =>
  apiClient
    .get<SegmentationResult>('/matching/segmentation', { params: { workspace_id: workspaceId } })
    .then(r => r.data)

export interface RetrainResponse {
  model_version_id: string
  dataset_fingerprint: string
  lifecycle_status: string
  artifact_sha256: string | null
  eligibility: {
    eligible: boolean
    pairs: number
    job_groups: number
    relevance_levels: number[]
    minimums: { pairs: number; job_groups: number; relevance_levels: number }
    blockers: string[]
  }
}

export const retrainSuitability = (workspaceId: string) =>
  apiClient
    .post<RetrainResponse>('/matching/retrain', { workspace_id: workspaceId })
    .then(r => r.data)
