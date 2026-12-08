import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest'
import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactElement } from 'react'

import DatasetTrainingPanel from './DatasetTrainingPanel'
import type { DatasetAvailability } from './aiApi'

const fetchTrainingHealth = vi.fn()
const fetchTrainingHistory = vi.fn()
const fetchTrainingReadiness = vi.fn()

vi.mock('../ml-models/api', () => ({
  clearTrainingHistory: vi.fn(),
  fetchTrainingJob: vi.fn(),
  submitAllEligibleModels: vi.fn(),
  fetchTrainingHistory: (...args: unknown[]) => fetchTrainingHistory(...args),
  fetchTrainingReadiness: (...args: unknown[]) => fetchTrainingReadiness(...args),
  fetchTrainingHealth: (...args: unknown[]) => fetchTrainingHealth(...args),
}))

const WORKSPACE_ID = 'workspace-1'

function dataset(): DatasetAvailability {
  return {
    workspace_id: WORKSPACE_ID,
    current: {
      stored_jobs: 0,
      stored_pairs: 0,
      active_pairs: 0,
      removed_pairs: 0,
      reviewed_active_pairs: 0,
      eligible_jobs: 0,
      eligible_pairs: 0,
      ineligible_active_pairs: 0,
      eligible_job_ids: [],
      label_distribution: {},
      dataset_fingerprint: 'fp',
    },
    eligibility: {
      eligible: false,
      pairs: 0,
      job_groups: 0,
      relevance_levels: [],
      minimums: { pairs: 10, job_groups: 2, relevance_levels: 2 },
      blockers: ['needs data'],
    },
    comparison: {
      available_jobs: 0,
      eligible_training_jobs: 0,
      available_pairs: 0,
      eligible_training_pairs: 0,
      last_training_pairs: null,
      last_training_jobs: null,
    },
    current_pairs_pending_next_training: 0,
    has_successful_training: false,
    dataset_changed_since_last_training: false,
    retraining: { training_supported: true, available: true, blockers: [], note: '' },
  } as unknown as DatasetAvailability
}

function health(overrides: Record<string, unknown> = {}) {
  return {
    status: 'degraded',
    reasons: ['No worker has polled the queue successfully within 120s.'],
    checked_at: new Date().toISOString(),
    durable_training_enabled: true,
    worker_stale_after_seconds: 120,
    workers: [],
    any_worker_healthy: false,
    outbox: { pending_count: 3, oldest_pending_age_seconds: 900, failed_count: 0 },
    queued_jobs: {
      queued_over_sla: 1,
      running_lease_expired: 0,
      failed_retry_exhausted: 0,
      oldest_queued_age_seconds: 600,
      sla_seconds: 300,
    },
    registry: {
      registered_models: 2,
      pending_registrations: 0,
      failed_registrations: 0,
      active_inference_models: 1,
      artifact_verification: 'not_checked',
    },
    queue_configuration: {
      topic: 'training-jobs',
      consumer_group: 'ml-training-worker',
      region: 'iad1',
    },
    ...overrides,
  }
}

function renderPanel(element: ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } })
  return render(<QueryClientProvider client={client}>{element}</QueryClientProvider>)
}

beforeEach(() => {
  fetchTrainingHistory.mockResolvedValue([])
  fetchTrainingReadiness.mockResolvedValue({
    workspace_id: WORKSPACE_ID,
    durable_training_available: true,
    models: [],
  })
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('DatasetTrainingPanel worker health', () => {
  test('renders real backend health state and reasons', async () => {
    fetchTrainingHealth.mockResolvedValue(health())
    const view = renderPanel(<DatasetTrainingPanel dataset={dataset()} />)

    await waitFor(
      () => {
        expect(view.container.textContent).toContain('degraded')
      },
      { timeout: 3000 },
    )
    expect(view.container.textContent).toContain(
      'No worker has polled the queue successfully within 120s.',
    )
    expect(view.container.textContent).toContain('Pending outbox: 3')
  })

  test('uses a safe message when health is unavailable', async () => {
    fetchTrainingHealth.mockRejectedValue(new Error('network down'))
    const view = renderPanel(<DatasetTrainingPanel dataset={dataset()} />)
    // The health block lives in a collapsed <details>; assert on the full text
    // content so visibility semantics never hide the message we care about.
    await waitFor(
      () => {
        expect(view.container.textContent).toContain('Worker health could not be loaded')
      },
      { timeout: 3000 },
    )
  })

  test('never blanks the page while health is loading', async () => {
    fetchTrainingHealth.mockReturnValue(new Promise(() => { }))
    renderPanel(<DatasetTrainingPanel dataset={dataset()} />)
    expect(screen.getByText('Training dataset availability')).toBeInTheDocument()
    expect(screen.getByText(/Checking worker health/, { exact: false })).toBeInTheDocument()
  })
})
