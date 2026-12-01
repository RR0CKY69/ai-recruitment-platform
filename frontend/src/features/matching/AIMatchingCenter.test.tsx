import { expect, test, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

vi.mock('./aiApi', () => ({
  fetchCapabilities: vi.fn(),
  fetchRankingReadiness: vi.fn(),
  fetchSegmentation: vi.fn(),
  fetchTimeToHireAnalytics: vi.fn(),
  predictSuitability: vi.fn(),
  rankCandidates: vi.fn(),
  retrainSuitability: vi.fn(),
}))

import {
  fetchCapabilities,
  fetchRankingReadiness,
  fetchTimeToHireAnalytics,
  predictSuitability,
  rankCandidates,
  retrainSuitability,
} from './aiApi'
import AIMatchingCenter from './AIMatchingCenter'

const catalog = {
  workspace_id: 'ws-1',
  baseline: { name: 'TF-IDF + cosine similarity', status: 'production baseline', module: 'm' },
  registry: {},
  capabilities: [
    { key: 'suitability', name: 'Suitability Prediction', purpose: 'p', method: 'm', state: 'experimental', trained: true, evaluated: true, integration: 'i', limitations: [], details: { registry: {} } },
    { key: 'ranking', name: 'Candidate Ranking', purpose: 'p', method: 'm', state: 'not_trained', trained: false, evaluated: false, integration: 'i', limitations: [], details: {} },
    { key: 'segmentation', name: 'Candidate Segmentation', purpose: 'p', method: 'm', state: 'experimental', trained: false, evaluated: false, integration: 'i', limitations: [], details: {} },
  ],
  dataset: {
    workspace_id: 'ws-1',
    current: {
      eligible_jobs: 9, eligible_pairs: 74, eligible_job_ids: ['j1'],
      stored_jobs: 16, stored_pairs: 105, active_pairs: 105, removed_pairs: 0,
      reviewed_active_pairs: 80, ineligible_active_pairs: 31,
      label_distribution: { '0': 20, '1': 30, '2': 24 }, dataset_fingerprint: 'current-fingerprint',
    },
    eligibility: {
      eligible: true, pairs: 74, job_groups: 9, relevance_levels: [0, 1, 2],
      minimums: { pairs: 10, job_groups: 2, relevance_levels: 2 }, blockers: [],
    },
    last_successful_training: {
      model_version_id: 'suitability-rf__0.1.1-exp', version: '0.1.1-exp',
      lifecycle_status: 'experimental', trained_at_utc: null,
      rows_fitted: 69, jobs_in_training: 8, dataset_fingerprint: 'snapshot-fingerprint',
      experiment_id: 'retrain', is_active_inference_model: true, active_inference_model: null,
      other_snapshots: [],
    },
    pairs_pending_next_training: 5, dataset_changed_since_last_training: true,
    has_successful_training: true,
    comparison: {
      available_jobs: 16, eligible_training_jobs: 9, last_training_jobs: 8,
      available_pairs: 105, eligible_training_pairs: 74, last_training_pairs: 69,
      note: '',
    },
    retraining: { available: true, is_automatic: false, command: 'python scripts/retrain_suitability.py', note: '', blockers: [] },
  },
}

function setup() {
  vi.mocked(fetchCapabilities).mockResolvedValue(catalog as never)
  vi.mocked(fetchRankingReadiness).mockResolvedValue({ feasible_now: true, state: 'trainable', reason: 'Ready', jobs_needed: 0, folds_passing: 5, folds_required: 5 } as never)
  vi.mocked(fetchTimeToHireAnalytics).mockResolvedValue({ capability: 'time_to_hire', state: 'insufficient_history', prediction_available: false, metrics: {}, coverage: {}, blockers: ['Insufficient lifecycle history'] } as never)
}

function renderCenter(wsId = 'ws-1') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <AIMatchingCenter wsId={wsId} jobId="job-1" job={{ title: 'Staff Engineer' }} />
    </QueryClientProvider>,
  )
}

test('shows only the training panel and five model cards', async () => {
  setup()
  renderCenter()
  expect(await screen.findByRole('region', { name: 'Training dataset availability' })).toBeInTheDocument()
  expect(screen.getByTestId('model-card-suitability')).toBeInTheDocument()
  expect(screen.getByTestId('model-card-ranking')).toBeInTheDocument()
  expect(screen.getByTestId('model-card-segmentation')).toBeInTheDocument()
  expect(screen.getByTestId('model-card-semantic')).toBeInTheDocument()
  expect(screen.getByTestId('model-card-time-to-hire')).toBeInTheDocument()
})

test('one dynamic output replaces the previous model output', async () => {
  setup()
  vi.mocked(predictSuitability).mockResolvedValue({
    capability: 'suitability',
    state: 'experimental',
    model_version_id: 'suitability-rf__0.1.2-exp',
    algorithm: 'Random Forest',
    lifecycle_status: 'experimental',
    dataset_fingerprint: 'fp',
    feature_schema_version: '1',
    feature_columns: [],
    validation_strategy: 'GroupKFold',
    fold_count: 3,
    cross_validation_metrics: {},
    predictions: [{ candidate_id: 'c1', candidate_name: 'Suitability Candidate', predicted_label: 2, predicted_class: 'Strong fit', class_probabilities: {}, expected_relevance: 2, max_probability: 0.9, signals: { matched_skills: [], missing_skills: [], skill_coverage_percent: 100, experience_gap: 0, experience_unknown: false, tfidf_similarity: 0.7, location_compatibility: 'Compatible' }, rationale: [] }],
    class_labels: {},
    uncalibrated_probabilities: true,
    human_review_required: true,
    warnings: [],
  } as never)
  vi.mocked(rankCandidates).mockResolvedValue({
    capability: 'ranking', state: 'experimental', model_kind: 'heuristic', basis: 'Expected relevance',
    readiness: { feasible_now: true, state: 'trainable', reason: 'Ready' },
    limitations: [], entries: [{ rank: 1, candidate_id: 'c2', candidate_name: 'Ranked Candidate', predicted_class: 'Strong fit', expected_relevance: 2, explanation_components: {}, rationale: [], tie_break_explanation: '' }],
  } as never)
  const user = userEvent.setup()
  renderCenter()

  await user.click(await screen.findByRole('button', { name: 'Run Suitability Prediction' }))
  expect(await screen.findByText('Suitability Candidate')).toBeInTheDocument()

  await user.click(screen.getByRole('button', { name: 'Run Candidate Ranking' }))
  expect(await screen.findByText('Ranked Candidate')).toBeInTheDocument()
  expect(screen.queryByText('Suitability Candidate')).not.toBeInTheDocument()
  expect(screen.getAllByRole('region', { name: 'Model output' })).toHaveLength(1)
})

test('individual suitability training is workspace scoped and prevents duplicate submissions', async () => {
  setup()
  let resolveTraining!: (value: unknown) => void
  vi.mocked(retrainSuitability).mockReturnValue(new Promise(resolve => { resolveTraining = resolve }) as never)
  const user = userEvent.setup()
  renderCenter()
  const trainButton = await screen.findByRole('button', { name: 'Train Suitability Model' })
  await user.click(trainButton)
  expect(retrainSuitability).toHaveBeenCalledWith('ws-1')
  expect(trainButton).toBeDisabled()
  resolveTraining({ model_version_id: 'suitability-rf__0.1.2-exp', dataset_fingerprint: 'fp', lifecycle_status: 'experimental', artifact_sha256: null, eligibility: {} })
  expect(await screen.findByText(/Suitability training complete/)).toBeInTheDocument()
})

test('model output errors are shown honestly', async () => {
  setup()
  vi.mocked(predictSuitability).mockRejectedValue(new Error('request failed'))
  const user = userEvent.setup()
  renderCenter()
  await user.click(await screen.findByRole('button', { name: 'Run Suitability Prediction' }))
  expect(await screen.findByText('Model run failed')).toBeInTheDocument()
})

test('workspace switching clears the active output', async () => {
  setup()
  vi.mocked(predictSuitability).mockResolvedValue({
    capability: 'suitability',
    state: 'experimental',
    model_version_id: 'suitability-rf__0.1.2-exp',
    algorithm: 'Random Forest',
    lifecycle_status: 'experimental',
    dataset_fingerprint: 'fp',
    feature_schema_version: '1',
    feature_columns: [],
    validation_strategy: 'GroupKFold',
    fold_count: 3,
    cross_validation_metrics: {},
    predictions: [{ candidate_id: 'c1', candidate_name: 'Old Workspace Candidate', predicted_label: 2, predicted_class: 'Strong fit', class_probabilities: {}, expected_relevance: 2, signals: { matched_skills: [], missing_skills: [], skill_coverage_percent: 100, experience_gap: 0, experience_unknown: false, tfidf_similarity: 0.7, location_compatibility: null }, rationale: [] }],
    class_labels: {},
    uncalibrated_probabilities: true,
    human_review_required: true,
    warnings: [],
  } as never)
  const user = userEvent.setup()
  const view = renderCenter('ws-1')
  await user.click(await screen.findByRole('button', { name: 'Run Suitability Prediction' }))
  expect(await screen.findByText('Old Workspace Candidate')).toBeInTheDocument()

  view.rerender(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <AIMatchingCenter wsId="ws-2" jobId="job-1" job={{ title: 'Staff Engineer' }} />
    </QueryClientProvider>,
  )
  expect(screen.queryByText('Old Workspace Candidate')).not.toBeInTheDocument()
})
