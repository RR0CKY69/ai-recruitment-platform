import { beforeEach, expect, test, vi } from 'vitest'

vi.mock('../../services/apiClient', () => ({
  apiClient: { get: vi.fn() },
}))

import { apiClient } from '../../services/apiClient'
import { fetchCandidate, fetchCandidates, fetchDashboardOverview, fetchHealth, fetchJobs, fetchMatchScoreDistribution } from './api'

beforeEach(() => {
  vi.clearAllMocks()
})

test('maps backend job IDs to the frontend job shape', async () => {
  vi.mocked(apiClient.get).mockResolvedValueOnce({
    data: [{
      id: 'job-uuid',
      title: 'Engineer',
      description: 'Build services.',
      required_skills: ['Python'],
      minimum_experience_years: 3,
      employment_type: 'Full-time',
      status: 'OPEN',
      location: null,
      candidate_count: 7,
    }],
  } as never)

  await expect(fetchJobs('workspace-uuid')).resolves.toEqual([
    {
      job_id: 'job-uuid',
      title: 'Engineer',
      status: 'OPEN',
      location: undefined,
      description: 'Build services.',
      required_skills: ['Python'],
      minimum_experience_years: 3,
      employment_type: 'Full-time',
      candidate_count: 7,
    },
  ])
  expect(apiClient.get).toHaveBeenCalledWith('/jobs', {
    params: { workspace_id: 'workspace-uuid' },
  })
})

test('maps backend candidate IDs to the frontend candidate shape', async () => {
  vi.mocked(apiClient.get).mockResolvedValueOnce({
    data: [{
      id: 'candidate-uuid',
      full_name: 'Candidate',
      summary: 'Experienced developer.',
      current_title: null,
      location: 'Remote',
      experience_years: 6,
      skills: [{ name: 'Python', normalized_name: 'python', years_experience: 5 }],
      sources: [],
    }],
  } as never)

  await expect(fetchCandidates('workspace-uuid')).resolves.toEqual([
    {
      candidate_id: 'candidate-uuid',
      full_name: 'Candidate',
      current_title: undefined,
      location: 'Remote',
      summary: 'Experienced developer.',
      experience_years: 6,
      skills: [{ name: 'Python', normalized_name: 'python', years_experience: 5 }],
      sources: [],
    },
  ])
  expect(apiClient.get).toHaveBeenCalledWith('/candidates', {
    params: { workspace_id: 'workspace-uuid' },
  })
})

test('reads service health from the existing API health endpoint', async () => {
  vi.mocked(apiClient.get).mockResolvedValueOnce({ data: { status: 'ok' } } as never)

  await expect(fetchHealth()).resolves.toEqual({ status: 'ok' })
  expect(apiClient.get).toHaveBeenCalledWith('/health')
})

test('fetches a candidate detail with the active workspace scope', async () => {
  const detail = {
    id: 'candidate-uuid',
    workspace_id: 'workspace-uuid',
    legacy_candidate_id: 'C001',
    full_name: 'Candidate',
    current_title: 'Engineer',
    summary: 'Experienced developer.',
    skills: [],
    sources: [],
    experience_years: 6,
    location: 'Remote',
    associated_jobs: [],
  }
  vi.mocked(apiClient.get).mockResolvedValueOnce({ data: detail } as never)

  await expect(fetchCandidate('workspace-uuid', 'candidate-uuid')).resolves.toEqual(detail)
  expect(apiClient.get).toHaveBeenCalledWith('/candidates/candidate-uuid', {
    params: { workspace_id: 'workspace-uuid' },
  })
})

test('fetches persisted match score buckets for the active workspace', async () => {
  const distribution = {
    experimental_combined_score: {
      score_scale: '0–100 experimental combined score',
      total_scored_matches: 1,
      buckets: [{ range: '0–20', count: 1 }],
    },
    tfidf_similarity: {
      score_scale: '0–100 scale (cosine similarity × 100)',
      total_scored_matches: 1,
      buckets: [{ range: '0–20', count: 1 }],
    },
  }
  vi.mocked(apiClient.get).mockResolvedValueOnce({ data: distribution } as never)

  await expect(fetchMatchScoreDistribution('workspace-7')).resolves.toEqual(distribution)
  expect(apiClient.get).toHaveBeenCalledWith('/matching/score-distribution', {
    params: { workspace_id: 'workspace-7' },
  })
})

test('retains the full capability catalog details from the dashboard response', async () => {
  const overview = {
    workspace_id: 'workspace-uuid',
    kpis: { active_jobs: 1, total_candidates: 2, matches: 3, reviewed: 0, pending_review: 3 },
    activity: [],
    candidates_per_job: [],
    pipeline: [],
    recent_jobs: [],
    recent_candidates: [],
    recent_activity: [],
    ai_capabilities: [
      {
        key: 'time_to_hire',
        name: 'Time-to-Hire Prediction',
        purpose: 'Estimate days from job opening to fill.',
        method: 'RandomForestRegressor (contract only, untrained)',
        state: 'blocked_insufficient_data',
        trained: false,
        evaluated: false,
        integration: 'data contract and readiness assessment only',
        limitations: ['Prediction remains unavailable until sufficient reliable history exists.'],
        details: {
          observed: { jobs_total: 2, jobs_with_open_event: 0 },
          blockers: ['no recorded OPENED events: opening timestamps are unavailable'],
          target_definition: 'days from job opening to fill',
          metrics_contract: ['mae', 'rmse', 'r2'],
          analytics_state: 'insufficient_history',
          analytics_metrics: { median_time_to_fill_days: null, filled_jobs_included: 0 },
          analytics_coverage: { jobs_total: 2, coverage_percentage: 0 },
          analytics_blockers: ['No jobs have both recorded OPENED and FILLED events.'],
        },
      },
      {
        key: 'segmentation',
        name: 'Candidate Segmentation',
        purpose: 'Group candidates by non-sensitive profile structure.',
        method: 'K-Means',
        state: 'blocked_insufficient_data',
        trained: false,
        evaluated: false,
        integration: 'on-demand workspace clustering',
        limitations: [],
        details: {
          workspace_candidates: 2,
          min_candidates: 12,
          features: [{ name: 'experience_years', description: 'Years of experience', rationale: 'Seniority only' }],
        },
      },
    ],
  }
  vi.mocked(apiClient.get).mockResolvedValueOnce({ data: overview } as never)

  const result = await fetchDashboardOverview('workspace-uuid')

  expect(apiClient.get).toHaveBeenCalledWith('/dashboard/overview', {
    params: { workspace_id: 'workspace-uuid' },
  })
  const timeToHire = result.ai_capabilities[0]
  expect(timeToHire.details?.observed).toEqual({ jobs_total: 2, jobs_with_open_event: 0 })
  expect(timeToHire.details?.blockers).toEqual(['no recorded OPENED events: opening timestamps are unavailable'])
  expect(timeToHire.details?.target_definition).toBe('days from job opening to fill')
  expect(timeToHire.details?.metrics_contract).toEqual(['mae', 'rmse', 'r2'])
  expect(timeToHire.details?.analytics_blockers).toHaveLength(1)
  expect(timeToHire.details?.analytics_metrics?.median_time_to_fill_days).toBeNull()

  const segmentation = result.ai_capabilities[1]
  expect(segmentation.details?.min_candidates).toBe(12)
  expect(segmentation.details?.features?.[0].name).toBe('experience_years')
  expect(segmentation.purpose).toBe('Group candidates by non-sensitive profile structure.')
  expect(segmentation.method).toBe('K-Means')
  expect(segmentation.integration).toBe('on-demand workspace clustering')
  expect(segmentation.limitations).toEqual([])
})
