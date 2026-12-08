import { expect, test, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactElement } from 'react'

import DatasetTrainingPanel from './DatasetTrainingPanel'
import type { DatasetAvailability } from './aiApi'

function healthFixture() {
  return {
    status: 'healthy',
    reasons: [],
    checked_at: new Date().toISOString(),
    durable_training_enabled: true,
    worker_stale_after_seconds: 120,
    workers: [],
    any_worker_healthy: true,
    outbox: { pending_count: 0, oldest_pending_age_seconds: null, failed_count: 0 },
    queued_jobs: {
      queued_over_sla: 0,
      running_lease_expired: 0,
      failed_retry_exhausted: 0,
      oldest_queued_age_seconds: null,
      sla_seconds: 300,
    },
    registry: {
      registered_models: 0,
      pending_registrations: 0,
      failed_registrations: 0,
      active_inference_models: 0,
      artifact_verification: 'not_checked',
    },
    queue_configuration: {
      topic: 'training-jobs',
      consumer_group: 'ml-training-worker',
      region: 'iad1',
    },
  }
}

vi.mock('../ml-models/api', () => ({
  clearTrainingHistory: vi.fn(),
  fetchTrainingHistory: vi.fn().mockResolvedValue([]),
  fetchTrainingJob: vi.fn(),
  fetchTrainingReadiness: vi.fn().mockResolvedValue({
    workspace_id: 'workspace-1',
    durable_training_available: false,
    models: [],
  }),
  submitAllEligibleModels: vi.fn(),
  fetchTrainingHealth: vi.fn().mockResolvedValue(healthFixture()),
}))

function renderPanel(element: ReactElement) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: 0 } },
  })
  return render(
    <QueryClientProvider client={client}>{element}</QueryClientProvider>
  )
}

const dataset: DatasetAvailability = {
  workspace_id: 'workspace-1',
  current: {
    stored_jobs: 74,
    stored_pairs: 830,
    active_pairs: 725,
    removed_pairs: 105,
    reviewed_active_pairs: 700,
    eligible_jobs: 41,
    eligible_pairs: 690,
    ineligible_active_pairs: 35,
    eligible_job_ids: [],
    label_distribution: { '0': 200, '1': 250, '2': 240 },
    dataset_fingerprint: 'current-fingerprint',
  },
  eligibility: {
    eligible: true,
    pairs: 690,
    job_groups: 41,
    relevance_levels: [0, 1, 2],
    minimums: { pairs: 10, job_groups: 2, relevance_levels: 2 },
    blockers: [],
  },
  last_successful_training: {
    model_version_id: 'suitability-rf__0.1.1-exp',
    version: '0.1.1-exp',
    lifecycle_status: 'experimental',
    trained_at_utc: '2026-11-01T00:00:00+00:00',
    rows_fitted: 69,
    jobs_in_training: 8,
    candidates_in_training: 42,
    dataset_fingerprint: 'snapshot-fingerprint',
    metrics: { macro_f1: 0.73, balanced_accuracy: 0.71 },
    experiment_id: 'retrain_20261101',
    is_active_inference_model: true,
    active_inference_model: {
      version: '0.1.1-exp',
      rows_fitted: 69,
      jobs_in_training: 8,
      candidates_in_training: 42,
      trained_at_utc: '2026-11-01T00:00:00+00:00',
    },
    other_snapshots: [],
  },
  pairs_pending_next_training: 621,
  newly_eligible_pairs: 621,
  new_data_comparable: true,
  dataset_changed_since_last_training: true,
  has_successful_training: true,
  comparison: {
    available_jobs: 74,
    eligible_training_jobs: 41,
    last_training_jobs: 8,
    available_pairs: 725,
    eligible_training_pairs: 690,
    last_training_pairs: 69,
    note: 'Current availability is measured now.',
  },
  retraining: {
    available: false,
    is_automatic: false,
    command: 'python scripts/retrain_suitability.py',
    note: 'No persistent training worker is configured.',
    blockers: ['Durable training is unavailable.'],
    training_supported: false,
    durable_tracking: false,
  },
}

test('dataset panel separates current availability from the last training snapshot', async () => {
  const user = userEvent.setup()
  renderPanel(<DatasetTrainingPanel dataset={dataset} />)

  expect(screen.getByTestId('available-jobs')).toHaveTextContent('74')
  expect(screen.getByTestId('eligible-jobs')).toHaveTextContent('41')
  expect(screen.getByTestId('available-pairs')).toHaveTextContent('725')
  expect(screen.getByTestId('eligible-pairs')).toHaveTextContent('690')
  // Frozen historical snapshot of the model that is serving predictions.
  expect(screen.getByTestId('last-training-pairs')).toHaveTextContent('69')
  expect(screen.getByTestId('last-training-jobs')).toHaveTextContent('8')
  expect(screen.getByText('New eligible data since last training')).toBeInTheDocument()
  await user.click(screen.getByText('Training history'))
  await user.click(screen.getByText('View blockers'))
  expect(screen.getByText(/Durable training is unavailable/)).toBeInTheDocument()
  expect(screen.getByRole('button', { name: /Train all eligible models/i })).toBeDisabled()
  expect(screen.getByText(/macro-F1 0.730 · balanced accuracy 0.710/)).toBeInTheDocument()
})

test('dataset panel explains blockers instead of offering retraining', async () => {
  const user = userEvent.setup()
  renderPanel(
    <DatasetTrainingPanel
      dataset={{
        ...dataset,
        eligibility: {
          ...dataset.eligibility,
          eligible: false,
          blockers: ['needs at least 30 eligible pairs; dataset has 4'],
        },
        retraining: {
          ...dataset.retraining,
          available: false,
          blockers: ['needs at least 30 eligible pairs; dataset has 4'],
        },
      }}
    />,
  )

  expect(screen.getByText('Training unavailable')).toBeInTheDocument()
  await user.click(screen.getByText('View blockers'))
  expect(screen.getByText(/needs at least 30 eligible pairs/)).toBeInTheDocument()
  expect(
    screen.queryByText(/python scripts\/retrain_suitability.py/),
  ).not.toBeInTheDocument()
})

test('dataset panel reports when no successful training run is registered', async () => {
  const user = userEvent.setup()
  renderPanel(
    <DatasetTrainingPanel
      dataset={{
        ...dataset,
        last_successful_training: null,
        pairs_pending_next_training: null,
        newly_eligible_pairs: null,
        new_data_comparable: false,
        dataset_changed_since_last_training: false,
        has_successful_training: false,
        comparison: {
          ...dataset.comparison,
          last_training_jobs: null,
          last_training_pairs: null,
        },
      }}
    />,
  )

  expect(screen.getByTestId('last-training-pairs')).toHaveTextContent('—')
  expect(screen.getByTestId('last-training-jobs')).toHaveTextContent('—')
  expect(screen.getByText('No training run recorded')).toBeInTheDocument()
  await user.click(screen.getByText('Training history'))
  expect(screen.getByText(/No successful training run is recorded/)).toBeInTheDocument()
})
