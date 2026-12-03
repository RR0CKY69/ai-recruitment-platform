import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest'
import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import DatasetTrainingPanel from './DatasetTrainingPanel'
import type { DatasetAvailability } from './aiApi'
import type { TrainingJob, TrainingJobStatus } from '../ml-models/api'

// The panel must poll GET /training/jobs/{job_id}, refresh GET /training/jobs
// after submission, and stop polling at a terminal state. The API module is
// mocked so the tests assert the exact request sequence.
const fetchTrainingJob = vi.fn()
const fetchTrainingHistory = vi.fn()
const submitAllEligibleModels = vi.fn()

vi.mock('../ml-models/api', () => ({
  fetchTrainingJob: (...args: unknown[]) => fetchTrainingJob(...args),
  fetchTrainingHistory: (...args: unknown[]) => fetchTrainingHistory(...args),
  submitAllEligibleModels: (...args: unknown[]) => submitAllEligibleModels(...args),
}))

const WORKSPACE_ID = 'workspace-1'

function baseDataset(overrides: Partial<DatasetAvailability> = {}): DatasetAvailability {
  return {
    workspace_id: WORKSPACE_ID,
    current: {
      stored_jobs: 10,
      stored_pairs: 40,
      active_pairs: 40,
      removed_pairs: 0,
      reviewed_active_pairs: 40,
      eligible_jobs: 4,
      eligible_pairs: 40,
      ineligible_active_pairs: 0,
      eligible_job_ids: [],
      label_distribution: { '0': 10, '1': 15, '2': 15 },
      dataset_fingerprint: 'current-fingerprint',
    },
    eligibility: {
      eligible: true,
      pairs: 40,
      job_groups: 4,
      relevance_levels: [0, 1, 2],
      minimums: { pairs: 10, job_groups: 2, relevance_levels: 2 },
      blockers: [],
    },
    last_successful_training: null,
    pairs_pending_next_training: 40,
    newly_eligible_pairs: 40,
    new_data_comparable: true,
    dataset_changed_since_last_training: true,
    has_successful_training: false,
    comparison: {
      available_jobs: 10,
      eligible_training_jobs: 4,
      last_training_jobs: null,
      available_pairs: 40,
      eligible_training_pairs: 40,
      last_training_pairs: null,
      note: 'measured now',
    },
    retraining: {
      available: true,
      is_automatic: false,
      command: 'python scripts/retrain_suitability.py',
      note: 'Durable training is available.',
      blockers: [],
      training_supported: true,
      durable_tracking: true,
    },
    ...overrides,
  }
}

function job(id: string, status: TrainingJobStatus, modelType = 'suitability'): TrainingJob {
  return {
    id,
    workspace_id: WORKSPACE_ID,
    requested_by_id: 'user-1',
    model_type: modelType as TrainingJob['model_type'],
    dataset_fingerprint: 'fp',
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

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  fetchTrainingJob.mockReset()
  fetchTrainingHistory.mockReset()
  submitAllEligibleModels.mockReset()
  fetchTrainingHistory.mockResolvedValue([])
})

afterEach(() => {
  cleanup()
  vi.clearAllTimers()
  vi.useRealTimers()
})

/**
 * Let the component's pending work settle, then cross one poll interval.
 *
 * Testing Library's ``waitFor`` polls on its own timer, which fights
 * ``vi.useFakeTimers``; driving the timer explicitly keeps the assertions
 * deterministic about *when* a poll happens.
 */
async function crossPollInterval() {
  await act(async () => {
    await Promise.resolve()
    await vi.advanceTimersByTimeAsync(3000)
    // Flush the poll's promise chain and the resulting state updates.
    await vi.advanceTimersByTimeAsync(0)
    await Promise.resolve()
    await Promise.resolve()
  })
}

describe('DatasetTrainingPanel durable training polling', () => {
  test('polls GET /training/jobs/{job_id} until a terminal state', async () => {
    // History is authoritative on the server, so it must reflect the same
    // terminal state the per-job poll observes (otherwise a post-terminal
    // refresh would legitimately show the newer server row).
    let serverStatus: TrainingJobStatus = 'queued'
    fetchTrainingHistory.mockImplementation(async () => [job('job-1', serverStatus)])
    fetchTrainingJob.mockImplementation(async () => {
      serverStatus = serverStatus === 'queued' ? 'running' : 'succeeded'
      return job('job-1', serverStatus)
    })

    render(<DatasetTrainingPanel dataset={baseDataset()} />)

    // Initial history load discovers the queued job.
    await act(async () => {
      await Promise.resolve()
    })
    expect(await screen.findByTestId('training-job-status-job-1')).toHaveTextContent('Queued')

    // Polling must target the workspace-scoped endpoint with the job id.
    await crossPollInterval()
    expect(fetchTrainingJob).toHaveBeenCalledWith(WORKSPACE_ID, 'job-1')
    expect(screen.getByTestId('training-job-status-job-1')).toHaveTextContent('Running')

    // A further poll observes the terminal state and changes the badge. Each
    // poll is armed only after the previous one settles, so keep crossing
    // intervals until the terminal badge appears (bounded to avoid a hang).
    // A further poll observes the terminal state and changes the badge. Each
    // poll is armed only after the previous one settles, so keep crossing
    // intervals until the terminal badge appears (bounded to avoid a hang).
    for (let attempt = 0; attempt < 6; attempt += 1) {
      await crossPollInterval()
      if (screen.getByTestId('training-job-status-job-1').textContent === 'Succeeded') break
    }
    expect(screen.getByTestId('training-job-status-job-1')).toHaveTextContent('Succeeded')
    expect(fetchTrainingJob.mock.calls.length).toBeGreaterThanOrEqual(2)
    expect(screen.getByTestId('training-job-status-job-1')).toHaveTextContent('Succeeded')
    expect(fetchTrainingJob.mock.calls.length).toBeGreaterThanOrEqual(2)

    // Terminal: polling must stop.
    const callsAfterTerminal = fetchTrainingJob.mock.calls.length
    await crossPollInterval()
    await crossPollInterval()
    expect(fetchTrainingJob.mock.calls.length).toBe(callsAfterTerminal)
  })

  test('renders failed and cancelled as terminal states', async () => {
    fetchTrainingHistory.mockResolvedValue([job('job-2', 'failed'), job('job-3', 'cancelled')])
    render(<DatasetTrainingPanel dataset={baseDataset()} />)

    expect(await screen.findByTestId('training-job-status-job-2')).toHaveTextContent('Failed')
    expect(screen.getByTestId('training-job-status-job-3')).toHaveTextContent('Cancelled')

    // Terminal jobs are never polled.
    await crossPollInterval()
    expect(fetchTrainingJob).not.toHaveBeenCalled()
  })

  test('refreshes history after submission and tracks the new job', async () => {
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
    submitAllEligibleModels.mockResolvedValue([
      { job_id: 'job-new', status: 'queued' },
    ])
    fetchTrainingHistory
      .mockResolvedValueOnce([]) // mount
      .mockResolvedValueOnce([job('job-new', 'queued')]) // after submit
    fetchTrainingJob.mockResolvedValue(job('job-new', 'running'))

    render(<DatasetTrainingPanel dataset={baseDataset()} />)
    await waitFor(() => expect(fetchTrainingHistory).toHaveBeenCalledTimes(1))

    await user.click(screen.getByRole('button', { name: /Train all eligible models/i }))

    await waitFor(() => expect(submitAllEligibleModels).toHaveBeenCalledWith(WORKSPACE_ID))
    // History is re-read from the server rather than trusting in-memory state.
    await waitFor(() => expect(fetchTrainingHistory).toHaveBeenCalledTimes(2))
    expect(await screen.findByTestId('training-job-status-job-new')).toHaveTextContent('Queued')

    await crossPollInterval()
    expect(fetchTrainingJob).toHaveBeenCalledWith(WORKSPACE_ID, 'job-new')
    expect(screen.getByTestId('training-job-status-job-new')).toHaveTextContent('Running')
  })

  test('loads history on mount so jobs survive a reload', async () => {
    // Simulates a fresh page load with an existing backend history.
    fetchTrainingHistory.mockResolvedValue([job('job-old', 'succeeded')])

    const { unmount } = render(<DatasetTrainingPanel dataset={baseDataset()} />)
    expect(await screen.findByTestId('training-job-status-job-old')).toHaveTextContent('Succeeded')
    unmount()

    // A "reload" renders a new tree and reads history again.
    render(<DatasetTrainingPanel dataset={baseDataset()} />)
    expect(await screen.findByTestId('training-job-status-job-old')).toHaveTextContent('Succeeded')
    expect(fetchTrainingHistory).toHaveBeenCalledTimes(2)
  })

  test('stops polling when the component unmounts', async () => {
    fetchTrainingHistory.mockResolvedValue([job('job-1', 'queued')])
    fetchTrainingJob.mockResolvedValue(job('job-1', 'running'))

    const { unmount } = render(<DatasetTrainingPanel dataset={baseDataset()} />)
    await act(async () => {
      await Promise.resolve()
    })
    expect(screen.getByTestId('training-job-status-job-1')).toHaveTextContent('Queued')

    await crossPollInterval()
    expect(fetchTrainingJob).toHaveBeenCalled()

    const callsBeforeUnmount = fetchTrainingJob.mock.calls.length
    unmount()

    await crossPollInterval()
    await crossPollInterval()
    expect(fetchTrainingJob.mock.calls.length).toBe(callsBeforeUnmount)
    expect(screen.queryByTestId('training-job-status-job-1')).toBeNull()
  })

  test('does not poll a workspace the component is no longer showing', async () => {
    fetchTrainingHistory.mockResolvedValue([job('job-1', 'queued')])
    fetchTrainingJob.mockResolvedValue(job('job-1', 'running'))

    const { rerender } = render(<DatasetTrainingPanel dataset={baseDataset()} />)
    await act(async () => {
      await Promise.resolve()
    })
    expect(fetchTrainingHistory).toHaveBeenCalledWith(WORKSPACE_ID)
    await crossPollInterval()
    expect(fetchTrainingJob).toHaveBeenCalledWith(WORKSPACE_ID, 'job-1')

    // Switch workspace: the old workspace's in-flight job must not be polled.
    const callsBeforeSwitch = fetchTrainingJob.mock.calls.length
    fetchTrainingHistory.mockResolvedValue([])
    rerender(
      <DatasetTrainingPanel
        dataset={baseDataset({ workspace_id: 'workspace-2' })}
      />
    )
    await act(async () => {
      await Promise.resolve()
    })
    expect(fetchTrainingHistory).toHaveBeenCalledWith('workspace-2')

    await crossPollInterval()
    await crossPollInterval()
    expect(fetchTrainingJob.mock.calls.length).toBe(callsBeforeSwitch)
  })

  test('keeps the previous status when a poll request fails', async () => {
    fetchTrainingHistory.mockResolvedValue([job('job-1', 'queued')])
    // Reject only while the job is in flight so the outcome is unambiguous.
    fetchTrainingJob.mockRejectedValueOnce(new Error('network'))

    render(<DatasetTrainingPanel dataset={baseDataset()} />)
    await act(async () => {
      await Promise.resolve()
    })

    await crossPollInterval()
    expect(fetchTrainingJob).toHaveBeenCalled()
    expect(screen.getByTestId('training-job-status-job-1')).toHaveTextContent('Queued')
  })
})
