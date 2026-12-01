import { apiClient } from '../../services/apiClient'
import type { CapabilityState, CapabilityStatus } from '../matching/aiApi'

export interface Job {
  job_id: string
  title: string
  status: string
  location?: string
  description: string
  required_skills: string[]
  minimum_experience_years: number | null
  employment_type: string | null
  candidate_count: number
}
export interface Candidate {
  candidate_id: string
  full_name: string
  email?: string
  current_title?: string
  location?: string
  summary: string
  experience_years: number | null
  skills: { name: string; normalized_name: string; years_experience: number | null }[]
  sources: { provider: string; source_record_id: string | null; source_url: string | null; authorized_basis: string | null }[]
}
export interface CandidateDetail extends Candidate {
  associated_jobs: {
    job_id: string
    title: string
    status: string
    stage: string
    matching_results: {
      model_name: string
      model_version: string
      tfidf_similarity: number | null
      skill_coverage: number | null
      experience_compatibility: string | null
      location_compatibility: string | null
      hybrid_score: number | null
      updated_at: string
    }[]
  }[]
}
export interface EvaluationNote {
  note_id: string
  author_id: string
  author_name: string | null
  note: string
}
export interface Evaluation {
  evaluation_id?: string | null
  workspace_id?: string
  job_id: string
  legacy_job_id?: string | null
  job_title?: string
  candidate_id: string
  legacy_candidate_id?: string | null
  candidate_name?: string
  current_title?: string | null
  relevance_label: number | null
  review_status: string
  reviewer_id?: string | null
  reviewer_name?: string | null
  notes?: EvaluationNote[]
  updated_at?: string | null
}
export interface ReviewProgress {
  job_id: string
  legacy_job_id: string | null
  job_title: string
  total_pairs: number
  reviewed_pairs: number
  pending_pairs: number
  completion_percent: number
}
export interface ReconciliationIssue {
  kind: string
  job_id: string
  candidate_id: string
  detail: string
}
export interface ReadinessSummary {
  total_pairs: number
  reviewed_pairs: number
  pending_pairs: number
  completion_percent: number
  label_distribution: { label: number; count: number }[]
  jobs_total: number
  jobs_complete: number
  jobs_incomplete: ReviewProgress[]
  unmapped_records: ReconciliationIssue[]
  conflicts: ReconciliationIssue[]
  duplicate_pairs: number
  target_verified_pairs: number
  target_class2_examples: number
  target_complete_job_groups: number
  target_jobs: number
}
export interface ApiHealth { status: string }
export interface MatchScoreBucket { range: string; count: number }
export interface MatchScoreMetricDistribution {
  score_scale: string
  total_scored_matches: number
  buckets: MatchScoreBucket[]
}
export interface MatchScoreDistribution {
  experimental_combined_score: MatchScoreMetricDistribution
  tfidf_similarity: MatchScoreMetricDistribution
}

export interface DashboardCapabilityDetails {
  // Time-to-Hire
  observed?: Record<string, number>
  blockers?: string[]
  target_definition?: string
  metrics_contract?: string[]
  analytics_state?: 'descriptive_only' | 'insufficient_history'
  analytics_metrics?: {
    open_job_ages?: { job_id: string; title: string; status: string; opened_at: string; age_days: number }[]
    stage_duration_distributions?: { transition: string; count: number; median_days: number; mean_days: number }[]
  } & Record<string, unknown>
  analytics_coverage?: { coverage_percentage?: number } & Record<string, unknown>
  analytics_blockers?: string[]
  // Segmentation
  features?: { name: string; description: string; rationale: string }[]
  min_candidates?: number
  workspace_candidates?: number
  // Ranking
  feasible_now?: boolean
  gate?: Record<string, unknown>
  folds?: unknown[]
  reason?: string
  // Semantic matching (same shape as SemanticStatusResponse)
  dependency_available?: boolean
  model_weights_available?: boolean
  provisioning_instructions?: string | null
  [key: string]: unknown
}

export type DashboardCapability = Pick<CapabilityStatus, 'key' | 'name' | 'purpose' | 'method' | 'trained' | 'evaluated' | 'integration' | 'limitations'> & {
  state: CapabilityState
  details?: DashboardCapabilityDetails
}

export interface DashboardOverview {
  workspace_id: string
  kpis: {
    active_jobs: number
    total_candidates: number
    matches: number
    reviewed: number
    pending_review: number
  }
  activity: { date: string; matches: number; reviewed: number }[]
  candidates_per_job: { job_id: string; title: string; count: number }[]
  pipeline: { stage: string; count: number }[]
  recent_jobs: {
    job_id: string
    title: string
    status: string
    candidate_count: number
    updated_at: string
  }[]
  recent_candidates: {
    candidate_id: string
    full_name: string
    current_title: string | null
    created_at: string
  }[]
  recent_activity: {
    id: string
    action: string
    entity_type: string
    created_at: string
  }[]
  ai_capabilities: DashboardCapability[]
}

interface ApiJob {
  id: string
  description: string
  required_skills: string[]
  minimum_experience_years: number | null
  employment_type: string | null
  title: string
  status: string
  location: string | null
  candidate_count: number
}

interface ApiCandidate {
  id: string
  full_name: string
  email?: string | null
  summary: string
  current_title: string | null
  location: string | null
  experience_years: number | null
  skills: Candidate['skills']
  sources: Candidate['sources']
}

export async function fetchJobs(workspaceId: string): Promise<Job[]> {
  const { data } = await apiClient.get<ApiJob[]>('/jobs', { params: { workspace_id: workspaceId } })
  return data.map(job => ({
    job_id: job.id,
    title: job.title,
    status: job.status,
    location: job.location ?? undefined,
    description: job.description,
    required_skills: job.required_skills,
    minimum_experience_years: job.minimum_experience_years,
    employment_type: job.employment_type,
    candidate_count: job.candidate_count,
  }))
}

export const fetchHealth = () =>
  apiClient.get<ApiHealth>('/health').then(response => response.data)


export async function fetchCandidates(workspaceId: string): Promise<Candidate[]> {
  const { data } = await apiClient.get<ApiCandidate[]>('/candidates', { params: { workspace_id: workspaceId } })
  return data.map(candidate => ({
    candidate_id: candidate.id,
    full_name: candidate.full_name,
    email: candidate.email ?? undefined,
    current_title: candidate.current_title ?? undefined,
    location: candidate.location ?? undefined,
    summary: candidate.summary,
    experience_years: candidate.experience_years,
    skills: candidate.skills,
    sources: candidate.sources,
  }))
}

export const fetchCandidate = (workspaceId: string, candidateId: string) =>
  apiClient.get<CandidateDetail>(`/candidates/${candidateId}`, {
    params: { workspace_id: workspaceId },
  }).then(response => response.data)

export const fetchEvaluations = (workspaceId: string) =>
  apiClient.get<Evaluation[]>('/evaluations', { params: { workspace_id: workspaceId } }).then(r => r.data)

export const fetchMatchScoreDistribution = (workspaceId: string) =>
  apiClient.get<MatchScoreDistribution>('/matching/score-distribution', {
    params: { workspace_id: workspaceId },
  }).then(response => response.data)

export const fetchDashboardOverview = (workspaceId: string) =>
  apiClient.get<DashboardOverview>('/dashboard/overview', {
    params: { workspace_id: workspaceId },
  }).then(response => response.data)

export const fetchModelExperiments = (workspaceId: string) =>
  apiClient.get<{
    available: boolean
    experiment_id: string | null
    workspace_id: string
    workspace_name: string
    artifact_availability: string
    experiments: Array<{
      capability: string
      name: string
      status: string
      lifecycle: string
      deployed: boolean
      algorithm: string
      model_version: string | null
      dataset: {
        reviewed_pairs: number
        job_groups: number
        relevance_levels: number
        fingerprint: string
      }
      metrics: Record<string, number>
      notes: string[]
    }>
  }>('/matching/model-experiments', {
    params: { workspace_id: workspaceId },
  }).then(response => response.data)
