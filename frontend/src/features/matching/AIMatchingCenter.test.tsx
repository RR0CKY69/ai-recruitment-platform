import { expect, test, vi } from 'vitest'
import { render, screen, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

vi.mock('./aiApi', () => ({
  fetchCapabilities: vi.fn(),
  fetchRankingReadiness: vi.fn(),
  fetchSemanticStatus: vi.fn(),
  fetchTimeToHireAnalytics: vi.fn(),
  predictSuitability: vi.fn(),
  rankCandidates: vi.fn(),
  compareSemantic: vi.fn(),
  fetchSegmentation: vi.fn(),
}))

import { fetchCapabilities, fetchRankingReadiness, fetchSemanticStatus, fetchTimeToHireAnalytics } from './aiApi'
import AIMatchingCenter from './AIMatchingCenter'

const capabilities = {
  workspace_id: 'ws-1',
  baseline: { name: 'TF-IDF + cosine similarity', status: 'production baseline (unchanged)', module: 'm' },
  registry: {},
  capabilities: [
    {
      key: 'suitability',
      name: 'Suitability Prediction',
      purpose: 'p',
      method: 'm',
      state: 'experimental' as const,
      trained: true,
      evaluated: true,
      integration: 'i',
      limitations: ['Model 0.1.1-exp was trained on 69 pairs across 8 job groups.'],
      details: {
        registry: {
          model_name: 'suitability-rf',
          version: '0.1.1-exp',
          model_version_id: 'suitability-rf__0.1.1-exp',
          rows_fitted: 69,
          jobs_in_training: 8,
          lifecycle_status: 'experimental',
        },
      },
    },
  ],
  dataset: {
    workspace_id: 'ws-1',
    has_successful_training: true,
    current: {
      stored_jobs: 16,
      stored_pairs: 105,
      active_pairs: 105,
      removed_pairs: 0,
      reviewed_active_pairs: 80,
      eligible_jobs: 9,
      eligible_pairs: 74,
      ineligible_active_pairs: 31,
      eligible_job_ids: [],
      label_distribution: { '0': 20, '1': 30, '2': 24 },
      dataset_fingerprint: 'current-fp',
    },
    eligibility: {
      eligible: true,
      pairs: 74,
      job_groups: 9,
      relevance_levels: [0, 1, 2],
      minimums: { pairs: 10, job_groups: 2, relevance_levels: 2 },
      blockers: [],
    },
    last_successful_training: {
      model_version_id: 'suitability-rf__0.1.1-exp',
      version: '0.1.1-exp',
      lifecycle_status: 'experimental',
      trained_at_utc: '2026-11-25T00:00:00+00:00',
      rows_fitted: 69,
      jobs_in_training: 8,
      dataset_fingerprint: 'snapshot-fp',
      experiment_id: 'retrain',
      is_active_inference_model: true,
      active_inference_model: null,
      other_snapshots: [],
    },
    pairs_pending_next_training: 5,
    dataset_changed_since_last_training: true,
    comparison: {
      available_jobs: 16,
      eligible_training_jobs: 9,
      last_training_jobs: 8,
      available_pairs: 105,
      eligible_training_pairs: 74,
      last_training_pairs: 69,
      note: 'Current availability is measured now.',
    },
    retraining: {
      available: true,
      is_automatic: false,
      command: 'python scripts/retrain_suitability.py',
      note: 'Retraining is explicit.',
      blockers: [],
    },
  },
}

const timeToHire = {
  capability: 'time_to_hire',
  state: 'insufficient_history' as const,
  prediction_available: false as const,
  metrics: {
    total_jobs_with_open_event: 0,
    total_jobs_with_fill_event: 0,
    jobs_with_complete_history: 0,
    median_time_to_fill_days: null,
    mean_time_to_fill_days: null,
    filled_jobs_included: 0,
    open_job_ages: [],
    stage_duration_distributions: [],
  },
  coverage: {
    jobs_total: 0,
    jobs_with_lifecycle_events: 0,
    jobs_missing_open_event: 0,
    jobs_missing_fill_event: 0,
    complete_records: 0,
    coverage_percentage: 0,
  },
  blockers: [],
}

function renderCenter() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <AIMatchingCenter wsId="ws-1" jobId="job-1" />
    </QueryClientProvider>,
  )
}

test('the dataset panel is mounted and shows current data next to the training snapshot', async () => {
  vi.mocked(fetchCapabilities).mockResolvedValue(capabilities as never)
  vi.mocked(fetchRankingReadiness).mockResolvedValue({ feasible_now: false } as never)
  vi.mocked(fetchSemanticStatus).mockResolvedValue({ dependency_available: false } as never)
  vi.mocked(fetchTimeToHireAnalytics).mockResolvedValue(timeToHire as never)

  renderCenter()

  const panel = await screen.findByRole('region', { name: 'Training dataset availability' })
  expect(panel).toBeInTheDocument()
  // Current dataset (live) vs historical training snapshot (frozen) are distinct.
  expect(within(panel).getByTestId('eligible-jobs')).toHaveTextContent('9')
  expect(within(panel).getByTestId('eligible-pairs')).toHaveTextContent('74')
  expect(within(panel).getByTestId('last-training-jobs')).toHaveTextContent('8')
  expect(within(panel).getByTestId('last-training-pairs')).toHaveTextContent('69')
  expect(within(panel).getByText('New eligible data since last training')).toBeInTheDocument()

  // The panel is fed by /matching/capabilities, called with the workspace id.
  expect(fetchCapabilities).toHaveBeenCalledWith('ws-1')
})

test('the panel is absent when the backend omits the dataset section', async () => {
  vi.mocked(fetchCapabilities).mockResolvedValue({
    ...capabilities,
    dataset: undefined,
  } as never)
  vi.mocked(fetchRankingReadiness).mockResolvedValue({ feasible_now: false } as never)
  vi.mocked(fetchSemanticStatus).mockResolvedValue({ dependency_available: false } as never)
  vi.mocked(fetchTimeToHireAnalytics).mockResolvedValue(timeToHire as never)

  renderCenter()

  await screen.findByText('Additional ML capabilities')
  expect(screen.queryByRole('region', { name: 'Training dataset availability' })).toBeNull()
})
