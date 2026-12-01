import { expect, test, vi } from 'vitest'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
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
  retrainSuitability: vi.fn(),
}))

import {
  fetchCapabilities,
  fetchRankingReadiness,
  fetchSemanticStatus,
  fetchTimeToHireAnalytics,
  predictSuitability,
  rankCandidates,
  fetchSegmentation,
  retrainSuitability,
} from './aiApi'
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

const suitabilityResult = {
  model_version_id: 'suitability-rf__0.1.2-exp',
  lifecycle_status: 'experimental',
  fold_count: 3,
  cross_validation_metrics: {},
  predictions: [{
    candidate_id: 'candidate-1',
    candidate_name: 'Suitability Candidate',
    predicted_label: 2,
    predicted_class: 'Strong fit',
    class_probabilities: { 'Strong fit': 0.9 },
    expected_relevance: 1.8,
    signals: {
      matched_skills: ['Python'],
      missing_skills: [],
      skill_coverage_percent: 100,
      experience_gap: 1,
      experience_unknown: false,
      tfidf_similarity: 0.7,
      location_compatibility: 'Compatible',
    },
    rationale: ['Required skills match.'],
  }],
}

const rankingResult = {
  capability: 'ranking',
  state: 'experimental',
  model_kind: 'heuristic',
  basis: 'Expected relevance',
  readiness: { feasible_now: false, state: 'not_trained', reason: 'Readiness gate not met.' },
  limitations: [],
  entries: [{
    rank: 1,
    candidate_id: 'candidate-2',
    candidate_name: 'Ranked Candidate',
    predicted_class: 'Possible fit',
    expected_relevance: 1.2,
    explanation_components: {},
    rationale: ['Some relevant skills.'],
    tie_break_explanation: 'Score order.',
  }],
}

const segmentationResult = {
  capability: 'segmentation',
  state: 'experimental',
  n_candidates: 12,
  n_clusters: 2,
  silhouette_score: 0.4,
  segments: [{
    segment: 0,
    label: 'Mid-Level · Broad Skills',
    size: 6,
    profiles: { experience_years: 5, skills_count: 5 },
    candidate_ids: ['candidate-3'],
    candidate_names: ['Segmented Candidate'],
  }],
  assignments: [],
  features: [],
  excluded_attributes: ['location'],
  stability_note: 'Membership may change.',
  warnings: ['Similarity only.'],
}

function setupBaseQueries() {
  vi.mocked(fetchCapabilities).mockResolvedValue(capabilities as never)
  vi.mocked(fetchRankingReadiness).mockResolvedValue({ feasible_now: false } as never)
  vi.mocked(fetchSemanticStatus).mockResolvedValue({ dependency_available: false } as never)
  vi.mocked(fetchTimeToHireAnalytics).mockResolvedValue(timeToHire as never)
}

function renderCenter(wsId = 'ws-1') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const view = render(
    <QueryClientProvider client={client}>
      <AIMatchingCenter wsId={wsId} jobId="job-1" job={{ title: 'Staff Engineer' }} />
    </QueryClientProvider>,
  )
  return { ...view, client }
}

test('the dataset panel is mounted and shows current data next to the training snapshot', async () => {
  setupBaseQueries()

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
  setupBaseQueries()
  vi.mocked(fetchCapabilities).mockResolvedValue({
    ...capabilities,
    dataset: undefined,
  } as never)

  renderCenter()

  await screen.findByText('Additional ML capabilities')
  expect(screen.queryByRole('region', { name: 'Training dataset availability' })).toBeNull()
})

test('model runs expand their result and previous output can be reopened', async () => {
  setupBaseQueries()
  vi.mocked(predictSuitability).mockResolvedValue(suitabilityResult as never)
  vi.mocked(rankCandidates).mockResolvedValue(rankingResult as never)
  vi.mocked(fetchSegmentation).mockResolvedValue(segmentationResult as never)
  const user = userEvent.setup()
  renderCenter()

  await user.click(await screen.findByRole('button', { name: 'Run suitability check' }))
  expect(await screen.findByText('Suitability Candidate')).toBeInTheDocument()
  expect(
    within(screen.getByTestId('output-panel-suitability')).getByText(
      'Job being evaluated: Staff Engineer',
    ),
  ).toBeInTheDocument()
  expect(predictSuitability).toHaveBeenCalledWith('ws-1', 'job-1')

  await user.click(screen.getByRole('button', { name: 'Order by score' }))
  expect(await screen.findByText('Ranked Candidate')).toBeInTheDocument()
  expect(screen.queryByText('Suitability Candidate')).toBeNull()

  const suitabilityPanel = screen.getByTestId('output-panel-suitability')
  await user.click(within(suitabilityPanel).getByRole('button', { name: 'Expand results' }))
  expect(screen.getByText('Suitability Candidate')).toBeInTheDocument()
  expect(screen.queryByText('Ranked Candidate')).toBeNull()

  await user.click(screen.getByRole('button', { name: 'Cluster workspace' }))
  expect(await screen.findByText(/Segmented Candidate/)).toBeInTheDocument()
  expect(screen.queryByText('Suitability Candidate')).toBeNull()

  const rankingPanel = screen.getByTestId('output-panel-ranking')
  await user.click(within(rankingPanel).getByRole('button', { name: 'Expand results' }))
  expect(screen.getByText('Ranked Candidate')).toBeInTheDocument()
  expect(screen.queryByText('Segmented Candidate')).toBeNull()
})

test('training is workspace-scoped, disables duplicate clicks, and reports the returned run', async () => {
  setupBaseQueries()
  const retrainResponse = {
    model_version_id: 'suitability-rf__0.1.3-exp',
    dataset_fingerprint: 'fingerprint',
    lifecycle_status: 'experimental',
    artifact_sha256: null,
    eligibility: {
      eligible: true,
      pairs: 74,
      job_groups: 9,
      relevance_levels: [0, 1, 2],
      minimums: { pairs: 10, job_groups: 2, relevance_levels: 2 },
      blockers: [],
    },
  }
  let resolveTraining!: (value: typeof retrainResponse) => void
  const training = new Promise<typeof retrainResponse>(resolve => {
    resolveTraining = resolve
  })
  vi.mocked(retrainSuitability).mockReturnValue(training as never)
  const user = userEvent.setup()
  renderCenter()

  const trainButton = await screen.findByRole('button', { name: 'Train model' })
  await user.click(trainButton)
  expect(retrainSuitability).toHaveBeenCalledWith('ws-1')
  expect(trainButton).toBeDisabled()
  expect(screen.getByRole('button', { name: 'Training…' })).toBeDisabled()

  resolveTraining(retrainResponse)
  const datasetPanel = screen.getByRole('region', { name: 'Training dataset availability' })
  expect(await within(datasetPanel).findByRole('status')).toHaveTextContent(retrainResponse.model_version_id)
})

test('model output errors are shown without fabricating a result', async () => {
  setupBaseQueries()
  vi.mocked(predictSuitability).mockRejectedValue(new Error('request failed'))
  const user = userEvent.setup()
  renderCenter()

  await user.click(await screen.findByRole('button', { name: 'Run suitability check' }))
  expect(await screen.findByRole('alert')).toHaveTextContent('Model run failed')
  expect(screen.queryByRole('table')).toBeNull()
})

test('model output shows loading and an honest empty result', async () => {
  setupBaseQueries()
  let resolvePrediction!: (value: typeof suitabilityResult) => void
  const pendingPrediction = new Promise<typeof suitabilityResult>(resolve => {
    resolvePrediction = resolve
  })
  vi.mocked(predictSuitability).mockReturnValue(pendingPrediction as never)
  const user = userEvent.setup()
  renderCenter()

  await user.click(await screen.findByRole('button', { name: 'Run suitability check' }))
  expect(await screen.findByText('Running model…')).toBeInTheDocument()
  resolvePrediction({ ...suitabilityResult, predictions: [] })
  expect(
    await screen.findByText('No predictions were returned for the assigned candidates.'),
  ).toBeInTheDocument()
})

test('training errors do not display a success message', async () => {
  setupBaseQueries()
  const error = Object.assign(new Error('request failed'), {
    isAxiosError: true,
    response: { data: { detail: { reason: 'Training data is not eligible.' } } },
  })
  vi.mocked(retrainSuitability).mockRejectedValue(error)
  const user = userEvent.setup()
  renderCenter()

  await user.click(await screen.findByRole('button', { name: 'Train model' }))
  expect(await screen.findByRole('alert')).toHaveTextContent('Training data is not eligible.')
  expect(screen.queryByText(/snapshot trained/)).toBeNull()
})

test('model output from a previous workspace is not shown after switching workspaces', async () => {
  setupBaseQueries()
  vi.mocked(predictSuitability).mockResolvedValue(suitabilityResult as never)
  const user = userEvent.setup()
  const { rerender, client } = renderCenter()

  await user.click(await screen.findByRole('button', { name: 'Run suitability check' }))
  expect(await screen.findByText('Suitability Candidate')).toBeInTheDocument()

  rerender(
    <QueryClientProvider client={client}>
      <AIMatchingCenter wsId="ws-2" jobId="job-1" job={{ title: 'Staff Engineer' }} />
    </QueryClientProvider>,
  )

  expect(screen.queryByText('Suitability Candidate')).toBeNull()
  expect(predictSuitability).toHaveBeenCalledWith('ws-1', 'job-1')
})
