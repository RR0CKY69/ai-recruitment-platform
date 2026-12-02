import { expect, test, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

vi.mock('./aiApi', () => ({
  fetchCapabilities: vi.fn(),
  fetchSegmentation: vi.fn(),
  fetchTimeToHireAnalytics: vi.fn(),
  predictSuitability: vi.fn(),
  rankCandidates: vi.fn(),
}))

import {
  fetchCapabilities,
  fetchTimeToHireAnalytics,
  predictSuitability,
  rankCandidates,
} from './aiApi'
import AIMatchingCenter from './AIMatchingCenter'

const catalog = {
  workspace_id: 'ws-1',
  baseline: { name: 'TF-IDF + cosine similarity', status: 'production baseline', module: 'm' },
  registry: {},
  capabilities: [
    { key: 'suitability', name: 'Suitability Prediction', purpose: 'p', method: 'm', state: 'experimental', trained: true, evaluated: true, integration: 'i', limitations: [], details: { registry: {}, training_readiness: { eligible: true, can_train_now: false, eligible_jobs: 9, required_jobs: 2, eligible_candidates: 20, required_candidates: 0, eligible_pairs: 74, required_pairs: 10, newly_eligible_pairs: 5, additional_jobs_required: 0, additional_candidates_required: 0, additional_pairs_required: 0, reason: 'Dataset meets the suitability training gate.', previously_used: { jobs: 8, candidates: 18, pairs: 69 }, training_unavailable_reason: 'No durable training worker.' } } },
    { key: 'ranking', name: 'Candidate Ranking', purpose: 'p', method: 'm', state: 'not_trained', trained: false, evaluated: false, integration: 'i', limitations: [], details: { training_readiness: { eligible: true, can_train_now: false, eligible_jobs: 15, required_jobs: 15, eligible_candidates: 20, required_candidates: 0, eligible_pairs: 75, required_pairs: 75, newly_eligible_pairs: null, additional_jobs_required: 0, additional_candidates_required: 0, additional_pairs_required: 0, reason: 'No ranker is registered.', previously_used: { jobs: null, candidates: null, pairs: null }, training_unavailable_reason: 'No durable training worker.' } } },
    { key: 'segmentation', name: 'Candidate Segmentation', purpose: 'p', method: 'm', state: 'experimental', trained: false, evaluated: false, integration: 'i', limitations: [], details: { training_readiness: { eligible: true, can_train_now: false, eligible_jobs: 0, required_jobs: 0, eligible_candidates: 20, required_candidates: 12, eligible_pairs: 0, required_pairs: 0, newly_eligible_pairs: null, additional_jobs_required: 0, additional_candidates_required: 0, additional_pairs_required: 0, reason: 'Candidate population meets K-Means requirements.', previously_used: { jobs: null, candidates: null, pairs: null }, training_unavailable_reason: 'No durable training worker.' } } },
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
    newly_eligible_pairs: 5,
    new_data_comparable: true,
    retraining: { available: false, is_automatic: false, command: 'python scripts/retrain_suitability.py --workspace-id <workspace_uuid>', note: 'No durable job store or background worker is configured.', blockers: ['Durable training unavailable.'], training_supported: false, durable_tracking: false },
  },
}

function setup() {
  vi.mocked(fetchCapabilities).mockResolvedValue(catalog as never)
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

test('keeps model cards concise and puts detailed readiness counts behind disclosure', async () => {
  setup()
  const user = userEvent.setup()
  renderCenter()

  expect(await screen.findAllByText('Training readiness')).toHaveLength(5)
  expect(screen.getAllByText('Dataset eligible')).toHaveLength(3)
  const firstDetails = screen.getAllByText('Dataset details')[0]
  expect(firstDetails.closest('details')).not.toHaveAttribute('open')
  await user.click(firstDetails)
  expect(firstDetails.closest('details')).toHaveAttribute('open')
  expect(screen.getAllByText(/Eligible \/ required:/)).toHaveLength(3)
  expect(screen.getAllByText(/Previously used:/)).toHaveLength(3)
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
  expect(predictSuitability).toHaveBeenCalledWith('ws-1', 'job-1')
  expect(screen.getByText('Algorithm: Random Forest Classifier')).toBeInTheDocument()
  expect(screen.getByText('Execution status: Completed')).toBeInTheDocument()
  expect(screen.getByText(/Uncalibrated class probabilities.*human reviewer remains responsible/)).toBeInTheDocument()

  await user.click(screen.getByRole('button', { name: 'Run Candidate Ranking (heuristic)' }))
  expect(await screen.findByText('Ranked Candidate')).toBeInTheDocument()
  expect(screen.queryByText('Suitability Candidate')).not.toBeInTheDocument()
  expect(screen.getAllByRole('region', { name: 'Model output' })).toHaveLength(1)
})

test('training stays disabled and explains the missing durable worker', async () => {
  setup()
  renderCenter()
  expect(await screen.findByText('Training unavailable')).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: 'Train Suitability Prediction' })).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: /Train all eligible models/i })).toBeDisabled()
  expect(screen.getByText(/no durable job store or background worker is configured/i)).toBeInTheDocument()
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
