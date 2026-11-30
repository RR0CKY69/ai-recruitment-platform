import { beforeEach, expect, test, vi } from 'vitest'

vi.mock('../../services/apiClient', () => ({
  apiClient: { get: vi.fn(), post: vi.fn() },
}))

import { apiClient } from '../../services/apiClient'
import { fetchMatching, runMatching } from './api'
import type { MatchResult } from './api'

beforeEach(() => {
  vi.clearAllMocks()
})

// Mirrors the eight keys written by ml_project/api/routers/matching.py for every match row.
const explanation = {
  matched_skills: ['Python'],
  missing_skills: ['Go'],
  experience_required: '3 years',
  experience_candidate: 'Unknown',
  experience_unknown: true,
  location_unknown: false,
  combined_score: 68,
}

const result: MatchResult = {
  job_id: 'job-1',
  candidate_id: 'candidate-1',
  candidate_name: 'Alice',
  current_title: null,
  tfidf_similarity: 0.8,
  skill_coverage: 0.5,
  experience_compatibility: 'Unknown',
  location_compatibility: 'Exact match',
  semantic_similarity: null,
  hybrid_score: 68,
  explanation,
}

test('matching explanation preserves all eight backend properties', async () => {
  vi.mocked(apiClient.get).mockResolvedValueOnce({ data: [result] } as never)

  const [match] = await fetchMatching('workspace-1', 'job-1')

  expect(Object.keys(match.explanation).sort()).toEqual([
    'combined_score',
    'experience_candidate',
    'experience_required',
    'experience_unknown',
    'location_unknown',
    'matched_skills',
    'missing_skills',
  ].sort())
  expect(match.explanation.matched_skills).toEqual(['Python'])
  expect(match.explanation.missing_skills).toEqual(['Go'])
  expect(match.explanation.experience_required).toBe('3 years')
  expect(match.explanation.experience_candidate).toBe('Unknown')
  expect(match.explanation.experience_unknown).toBe(true)
  expect(match.explanation.location_unknown).toBe(false)
  expect(match.explanation.combined_score).toBe(68)
  expect(apiClient.get).toHaveBeenCalledWith('/matching', {
    params: { workspace_id: 'workspace-1', job_id: 'job-1' },
  })
})

test('a freshly run match still exposes the explanation fields without weakening null safety', async () => {
  vi.mocked(apiClient.post).mockResolvedValueOnce({ data: [result] } as never)

  const [match] = await runMatching('workspace-1', 'job-1')

  // Nullable fields stay nullable; consumers keep using null-safe access on the explanation.
  expect(match.semantic_similarity).toBeNull()
  expect(match.current_title).toBeNull()
  expect(match.explanation?.combined_score).toBe(68)
  expect(match.explanation?.matched_skills ?? []).toEqual(['Python'])
  expect(apiClient.post).toHaveBeenCalledWith('/matching/run', {
    workspace_id: 'workspace-1',
    job_id: 'job-1',
  })
})
