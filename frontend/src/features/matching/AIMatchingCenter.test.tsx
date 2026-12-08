import { expect, test, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

vi.mock('./aiApi', () => ({
  fetchCapabilities: vi.fn(),
  fetchSegmentation: vi.fn(),
  fetchTimeToHireAnalytics: vi.fn(),
  predictSuitability: vi.fn(),
  rankCandidates: vi.fn(),
}))

vi.mock('./api', () => ({
  fetchMatching: vi.fn(),
}))

const submitModelTraining = vi.fn()
const fetchTrainingHistory = vi.fn()
const fetchTrainingJob = vi.fn()
const fetchTrainingReadiness = vi.fn()
const submitAllEligibleModels = vi.fn()
const clearTrainingHistory = vi.fn()
const fetchModelExperiments = vi.fn()

vi.mock('../ml-models/api', () => ({
  submitModelTraining: (...args: unknown[]) => submitModelTraining(...args),
  fetchTrainingHistory: (...args: unknown[]) => fetchTrainingHistory(...args),
  fetchTrainingJob: (...args: unknown[]) => fetchTrainingJob(...args),
  fetchTrainingReadiness: (...args: unknown[]) => fetchTrainingReadiness(...args),
  submitAllEligibleModels: (...args: unknown[]) => submitAllEligibleModels(...args),
  clearTrainingHistory: (...args: unknown[]) => clearTrainingHistory(...args),
  fetchModelExperiments: (...args: unknown[]) => fetchModelExperiments(...args),
}))

import {
  fetchCapabilities,
  fetchTimeToHireAnalytics,
  predictSuitability,
  rankCandidates,
} from './aiApi'
import { fetchMatching } from './api'
import type { ModelTrainingReadiness } from './aiApi'
import type { TrainingJob } from '../ml-models/api'
import AIMatchingCenter from './AIMatchingCenter'

const catalog = {
  workspace_id: 'ws-1',
  baseline: { name: 'TF-IDF + cosine similarity', status: 'production baseline', module: 'm' },
  registry: {},
  capabilities: [
    { key: 'suitability', name: 'Suitability Prediction', purpose: 'p', method: 'm', state: 'experimental', trained: true, evaluated: true, integration: 'i', limitations: [], details: { registry: {}, training_readiness: { eligible: true, can_train_now: false, training_supported: false, eligible_jobs: 9, required_jobs: 2, eligible_candidates: 20, required_candidates: 0, eligible_pairs: 74, required_pairs: 10, newly_eligible_pairs: 5, additional_jobs_required: 0, additional_candidates_required: 0, additional_pairs_required: 0, reason: 'Dataset meets the suitability training gate.', previously_used: { jobs: 8, candidates: 18, pairs: 69 }, training_unavailable_reason: 'No durable training worker.' } } },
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
  fetchTrainingReadiness.mockResolvedValue({
    workspace_id: 'ws-1',
    durable_training_available: true,
    models: [{ model_type: 'suitability', can_train_now: true, reason: 'ready' }],
  })
  fetchTrainingHistory.mockResolvedValue([])
  fetchTrainingJob.mockResolvedValue(undefined)
  submitModelTraining.mockReset()
  fetchModelExperiments.mockResolvedValue({ available: false, experiments: [] })
  vi.mocked(fetchMatching).mockResolvedValue([])
}

function renderCenter(wsId = 'ws-1') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <AIMatchingCenter wsId={wsId} jobId="job-1" job={{ title: 'Staff Engineer' }} />
    </QueryClientProvider>,
  )
}

function trainableCatalog() {
  const result = structuredClone(catalog)
  const suitability = result.capabilities.find((item) => item.key === 'suitability')! as {
    details: { training_readiness: ModelTrainingReadiness }
  }
  suitability.details.training_readiness = {
    ...suitability.details.training_readiness,
    can_train_now: true,
    training_supported: true,
  }
  result.dataset!.retraining = {
    ...result.dataset!.retraining,
    available: true,
    training_supported: true,
  }
  return result
}

function trainingJob(id: string, status: TrainingJob['status']): TrainingJob {
  return {
    id,
    workspace_id: 'ws-1',
    requested_by_id: 'user-1',
    model_type: 'suitability',
    dataset_fingerprint: 'fingerprint',
    status,
    created_at: '2026-12-01T00:00:00Z',
    started_at: null,
    completed_at: null,
    metrics: {},
    artifact_reference: null,
    retry_count: 0,
    error_details: null,
  }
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
  expect(screen.getByText('Algorithm: RandomForestClassifier · 0.1.634-exp')).toBeInTheDocument()
  expect(screen.getByText('Execution status: Completed')).toBeInTheDocument()
  expect(screen.getByText(/Uncalibrated class probabilities.*human reviewer remains responsible/)).toBeInTheDocument()

  await user.click(screen.getByRole('button', { name: 'Run Candidate Ranking' }))
  expect(await screen.findByText('Ranked Candidate')).toBeInTheDocument()
  expect(screen.queryByText('Suitability Candidate')).not.toBeInTheDocument()
  expect(screen.getAllByRole('region', { name: 'Model output' })).toHaveLength(1)
})

test('ranking joins supporting scores by candidate UUID', async () => {
  setup()
  vi.mocked(predictSuitability).mockResolvedValue({
    capability: 'suitability',
    state: 'experimental',
    model_version_id: 'suitability-rf__0.1.634-exp',
    algorithm: 'RandomForestClassifier',
    lifecycle_status: 'experimental',
    dataset_fingerprint: 'fp',
    feature_schema_version: '1',
    feature_columns: [],
    validation_strategy: 'GroupKFold',
    fold_count: 5,
    cross_validation_metrics: {},
    predictions: [{
      candidate_id: 'candidate-1',
      candidate_name: 'Candidate One',
      predicted_label: 2,
      predicted_class: 'Suitable',
      class_probabilities: {},
      expected_relevance: 2,
      max_probability: 0.9,
      signals: {
        matched_skills: [],
        missing_skills: [],
        skill_coverage_percent: 70,
        experience_gap: 1,
        experience_unknown: false,
        tfidf_similarity: 0.7,
        location_compatibility: 'Compatible',
      },
      rationale: [],
    }],
    class_labels: {},
    uncalibrated_probabilities: true,
    human_review_required: true,
    warnings: [],
  } as never)
  vi.mocked(rankCandidates).mockResolvedValue({
    capability: 'ranking',
    state: 'experimental',
    model_kind: 'trained',
    basis: 'Registered ranking model',
    readiness: { feasible_now: true, state: 'trainable', reason: 'Ready' },
    limitations: [],
    entries: [{
      rank: 1,
      candidate_id: 'candidate-1',
      candidate_name: 'Candidate One',
      predicted_class: null,
      expected_relevance: 1.03,
      explanation_components: {},
      rationale: [],
      tie_break_explanation: '',
    }],
  } as never)
  vi.mocked(fetchMatching).mockResolvedValue([{
    job_id: 'job-1',
    candidate_id: 'candidate-1',
    candidate_name: 'Candidate One',
    current_title: null,
    tfidf_similarity: 0.88,
    skill_coverage: 0.75,
    experience_compatibility: 'Meets minimum',
    location_compatibility: 'Compatible',
    semantic_similarity: null,
    hybrid_score: null,
    explanation: {},
  }])

  const user = userEvent.setup()
  renderCenter()
  await user.click(await screen.findByRole('button', { name: 'Run Candidate Ranking' }))

  expect(await screen.findByText('Suitable')).toBeInTheDocument()
  expect(screen.getByText('1.03 / 2')).toBeInTheDocument()
  expect(screen.getByText('0.880')).toBeInTheDocument()
  expect(screen.getByText('75.0%')).toBeInTheDocument()
  expect(screen.getByText('Meets minimum')).toBeInTheDocument()
})

test('training stays disabled and explains the missing durable worker', async () => {
  setup()
  renderCenter()
  expect(await screen.findByText('Training unavailable')).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: 'Train Suitability Prediction' })).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: /Train all eligible models/i })).toBeDisabled()
  expect(screen.getByText(/no durable job store or background worker is configured/i)).toBeInTheDocument()
})

test('HTTP 409 displays FastAPI detail.reason without blanking the dashboard', async () => {
  setup()
  vi.mocked(fetchCapabilities).mockResolvedValue(trainableCatalog() as never)
  const existingJobId = 'bfa8835a-4e16-444e-966d-95a07d48ed73'
  const reason =
    `A suitability training job for this unchanged dataset is already in progress (job ${existingJobId}); ` +
    'wait for it to finish before submitting again.'
  fetchTrainingHistory.mockResolvedValue([trainingJob(existingJobId, 'queued')])
  fetchTrainingReadiness.mockImplementation(async () => {
    const canTrainNow = submitModelTraining.mock.calls.length === 0
    return {
      workspace_id: 'ws-1',
      durable_training_available: true,
      models: [{
        model_type: 'suitability',
        can_train_now: canTrainNow,
        reason: canTrainNow ? 'ready' : reason,
      }],
    }
  })
  submitModelTraining.mockRejectedValue(
    Object.assign(new Error('Request failed with status code 409'), {
      isAxiosError: true,
      response: {
        status: 409,
        data: {
          detail: {
            capability: 'training',
            model_type: 'suitability',
            can_train_now: false,
            blockers: [],
            reason,
          },
        },
      },
    })
  )

  const user = userEvent.setup()
  renderCenter()
  const trainButton = await screen.findByRole('button', { name: 'Train Suitability Prediction' })
  await waitFor(() => expect(trainButton).toBeEnabled())
  await user.click(trainButton)

  expect(await screen.findByRole('alert')).toHaveTextContent(reason)
  expect(screen.getByRole('region', { name: 'AI Matching Capabilities' })).toBeInTheDocument()
  expect(screen.getByTestId(`training-job-status-${existingJobId}`)).toHaveTextContent('Queued')
  expect(trainButton).toBeDisabled()
  expect(submitModelTraining).toHaveBeenCalledTimes(1)
})

test('individual model training still renders a successful HTTP 200 submission', async () => {
  setup()
  vi.mocked(fetchCapabilities).mockResolvedValue(trainableCatalog() as never)
  const created = trainingJob('new-training-job', 'queued')
  fetchTrainingHistory
    .mockResolvedValueOnce([])
    .mockResolvedValue([created])
  submitModelTraining.mockResolvedValue({ job_id: created.id, status: 'queued' })

  const user = userEvent.setup()
  renderCenter()
  const trainButton = await screen.findByRole('button', { name: 'Train Suitability Prediction' })
  await waitFor(() => expect(trainButton).toBeEnabled())
  await user.click(trainButton)

  expect(await screen.findByTestId(`training-job-status-${created.id}`)).toHaveTextContent('Queued')
  expect(submitModelTraining).toHaveBeenCalledWith('ws-1', 'suitability')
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
