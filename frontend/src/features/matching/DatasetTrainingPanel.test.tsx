import { expect, test } from 'vitest'
import { render, screen } from '@testing-library/react'

import DatasetTrainingPanel from './DatasetTrainingPanel'
import type { DatasetAvailability } from './aiApi'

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
    dataset_fingerprint: 'snapshot-fingerprint',
    experiment_id: 'retrain_20261101',
    is_active_inference_model: true,
    active_inference_model: {
      version: '0.1.1-exp',
      rows_fitted: 69,
      jobs_in_training: 8,
      trained_at_utc: '2026-11-01T00:00:00+00:00',
    },
    other_snapshots: [],
  },
  pairs_pending_next_training: 621,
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
    available: true,
    is_automatic: false,
    command: 'python scripts/retrain_suitability.py',
    note: 'Retraining is explicit.',
    blockers: [],
  },
}

test('dataset panel separates current availability from the last training snapshot', () => {
  render(<DatasetTrainingPanel dataset={dataset} />)

  expect(screen.getByTestId('available-jobs')).toHaveTextContent('74')
  expect(screen.getByTestId('eligible-jobs')).toHaveTextContent('41')
  expect(screen.getByTestId('available-pairs')).toHaveTextContent('725')
  expect(screen.getByTestId('eligible-pairs')).toHaveTextContent('690')
  // Frozen historical snapshot of the model that is serving predictions.
  expect(screen.getByTestId('last-training-pairs')).toHaveTextContent('69')
  expect(screen.getByTestId('last-training-jobs')).toHaveTextContent('8')
  expect(screen.getByText('New eligible data since last training')).toBeInTheDocument()
  expect(screen.getByText(/python scripts\/retrain_suitability.py/)).toBeInTheDocument()
})

test('dataset panel explains blockers instead of offering retraining', () => {
  render(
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

  expect(screen.getByText(/Retraining is not available yet/)).toBeInTheDocument()
  expect(screen.getByText(/needs at least 30 eligible pairs/)).toBeInTheDocument()
  expect(
    screen.queryByText(/python scripts\/retrain_suitability.py/),
  ).not.toBeInTheDocument()
})

test('dataset panel reports when no successful training run is registered', () => {
  render(
    <DatasetTrainingPanel
      dataset={{
        ...dataset,
        last_successful_training: null,
        pairs_pending_next_training: null,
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
})
