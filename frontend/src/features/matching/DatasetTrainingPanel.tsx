import type { DatasetAvailability } from './aiApi'
import {
  submitAllEligibleModels,
  fetchTrainingHistory,
  fetchTrainingJob,
  type TrainingJob,
  type TrainingJobStatus,
} from '../ml-models/api'
import { useCallback, useEffect, useRef, useState } from 'react'

/** Poll interval while a job is queued or running. */
const POLL_INTERVAL_MS = 3000

/** Terminal states stop polling. */
const TERMINAL_STATUSES: readonly TrainingJobStatus[] = ['succeeded', 'failed', 'cancelled']

function isTerminal(status: TrainingJobStatus): boolean {
  return TERMINAL_STATUSES.includes(status)
}

function statusLabel(status: TrainingJobStatus): string {
  switch (status) {
    case 'queued':
      return 'Queued'
    case 'running':
      return 'Running'
    case 'succeeded':
      return 'Succeeded'
    case 'failed':
      return 'Failed'
    case 'cancelled':
      return 'Cancelled'
    default:
      return String(status)
  }
}

function count(value: number | null | undefined) {
  return value == null ? '—' : String(value)
}

function metric(value: number | undefined) {
  return value == null || !Number.isFinite(value) ? '—' : value.toFixed(3)
}

function statusTone(status: TrainingJobStatus) {
  switch (status) {
    case 'succeeded':
      return 'success'
    case 'failed':
      return 'error'
    case 'running':
      return 'info'
    case 'queued':
      return 'warning'
    default:
      return 'neutral'
  }
}

interface TrainingJobEntry {
  id: string
  model_type: string
  status: TrainingJobStatus
  dataset_fingerprint?: string
  metrics?: Record<string, unknown>
  error_details?: string | null
}

interface TrainingNotification {
  id: string
  tone: 'success' | 'error' | 'info'
  message: string
}

export default function DatasetTrainingPanel({ dataset }: { dataset: DatasetAvailability }) {
  const {
    current,
    comparison,
    last_successful_training: lastTraining,
    retraining,
  } = dataset
  const pending = dataset.pairs_pending_next_training
  const trainingMessage = retraining.blockers.join('; ') || retraining.note
  const canTrain =
    retraining.training_supported === true &&
    retraining.available === true &&
    dataset.eligibility.eligible === true

  const [trainingJobs, setTrainingJobs] = useState<TrainingJobEntry[]>([])
  const [submitting, setSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState<string | null>(null)
  const [notifications, setNotifications] = useState<TrainingNotification[]>([])

  const notify = useCallback((notification: Omit<TrainingNotification, 'id'>) => {
    if (!mountedRef.current) return
    setNotifications((prev) => [
      ...prev.slice(-4),
      { ...notification, id: `${Date.now()}-${Math.random()}` },
    ])
  }, [])

  // Workspace this component is currently showing. Late responses for a
  // previous workspace must never be written into state.
  const workspaceId = dataset.workspace_id || null
  const activeWorkspaceRef = useRef<string | null>(workspaceId)
  useEffect(() => {
    activeWorkspaceRef.current = workspaceId
  }, [workspaceId])

  // Track mount state so no state update happens after unmount.
  const mountedRef = useRef(true)
  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  const toEntry = (job: TrainingJob): TrainingJobEntry => ({
    id: job.id,
    model_type: job.model_type,
    status: job.status,
    dataset_fingerprint: job.dataset_fingerprint,
    metrics: job.metrics,
    error_details: job.error_details,
  })

  /**
   * Merge freshly fetched jobs into state by id.
   *
   * Job history is owned by the backend (PostgreSQL), so a refresh replaces
   * the list rather than appending: that keeps history correct across page
   * reloads instead of relying on in-memory state from the submit click.
   */
  const applyJobs = useCallback((jobs: TrainingJob[]) => {
    if (!mountedRef.current) return
    setTrainingJobs(jobs.map(toEntry))
  }, [])

  const refreshJobs = useCallback(async () => {
    const ws = activeWorkspaceRef.current
    if (!ws) return
    try {
      const jobs = await fetchTrainingHistory(ws)
      // Ignore a response that arrived after the workspace changed.
      if (activeWorkspaceRef.current !== ws) return
      applyJobs(jobs)
    } catch {
      // History is best-effort; keep previously observed jobs.
    }
  }, [applyJobs])

  // Load the workspace's job history on mount / workspace change so history
  // survives a page reload.
  useEffect(() => {
    if (!workspaceId) {
      setTrainingJobs([])
      return
    }
    setTrainingJobs([])
    void refreshJobs()
  }, [workspaceId, refreshJobs])

  // Track which job ids are still in a non-terminal state.
  const inFlightIds = trainingJobs
    .filter((job) => !isTerminal(job.status))
    .map((job) => job.id)
  const inFlightKey = inFlightIds.join(',')

  // Poll GET /training/jobs/{job_id} for every non-terminal job until it
  // reaches a terminal state; history is then authoritative from the server.
  useEffect(() => {
    if (!workspaceId || inFlightIds.length === 0) return
    let cancelled = false
    let timer: ReturnType<typeof setTimeout> | null = null

    const pollOnce = async () => {
      for (const jobId of inFlightIds) {
        if (cancelled) return
        try {
          const job = await fetchTrainingJob(workspaceId, jobId)
          if (cancelled || activeWorkspaceRef.current !== workspaceId) return
          if (!mountedRef.current) return
          setTrainingJobs((prev) => {
            const previous = prev.find((entry) => entry.id === job.id)
            if (previous && !isTerminal(previous.status) && isTerminal(job.status)) {
              if (job.status === 'succeeded') {
                notify({
                  tone: 'success',
                  message: `${job.model_type} training succeeded (job ${job.id.slice(0, 8)}).`,
                })
              } else if (job.status === 'failed') {
                notify({
                  tone: 'error',
                  message: `${job.model_type} training failed (job ${job.id.slice(0, 8)}): ${job.error_details || 'No error details returned.'}`,
                })
              }
            }
            return prev.some((entry) => entry.id === job.id)
              ? prev.map((entry) => (entry.id === job.id ? toEntry(job) : entry))
              : [...prev, toEntry(job)]
          })
          if (isTerminal(job.status)) {
            // Stop polling this id and reconcile with the server history.
            void refreshJobs()
          }
        } catch (error: any) {
          const status = error?.response?.status
          // Permanent client errors (401/403/404) mean this job can no longer be
          // tracked by polling: stop polling it and surface a meaningful message.
          // Transient errors (429/5xx/network) keep the previous status and retry.
          if (status === 401 || status === 403 || status === 404) {
            setTrainingJobs((prev) =>
              prev.map((entry) =>
                entry.id === jobId
                  ? {
                      ...entry,
                      status: 'failed' as const,
                      error_details: `Training job could not be reached (HTTP ${status}).`,
                    }
                  : entry
              )
            )
            continue
          }
          // Transient polling error: keep the previous status and retry.
        }
      }
      if (!cancelled) {
        timer = setTimeout(pollOnce, POLL_INTERVAL_MS)
      }
    }

    timer = setTimeout(pollOnce, POLL_INTERVAL_MS)
    return () => {
      cancelled = true
      if (timer) clearTimeout(timer)
    }
    // ``inFlightKey`` is the stable identity of the polling set; the array
    // itself is rebuilt on every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [workspaceId, inFlightKey, refreshJobs])

  const handleTrainAll = async () => {
    if (!canTrain || !dataset.workspace_id) return
    setSubmitting(true)
    setSubmitError(null)
    try {
      const submitted = await submitAllEligibleModels(dataset.workspace_id)
      // Show the accepted jobs immediately (queued), then refresh from the
      // server so the list is authoritative and complete.
      if (mountedRef.current) {
        setTrainingJobs((prev) => {
          const byId = new Map(prev.map((entry) => [entry.id, entry]))
          for (const item of submitted) {
            byId.set(item.job_id, {
              ...(byId.get(item.job_id) ?? { model_type: 'suitability' }),
              id: item.job_id,
              status: item.status,
            })
          }
          return Array.from(byId.values())
        })
        notify({
          tone: 'info',
          message: submitted.length
            ? `${submitted.length} eligible model training job(s) submitted.`
            : 'No eligible model training jobs were submitted.',
        })
      }
      await refreshJobs()
    } catch (error: any) {
      setSubmitError(
        error?.response?.data?.detail ||
          error?.message ||
          'Training could not be started.'
      )
    } finally {
      if (mountedRef.current) setSubmitting(false)
    }
  }

  return (
    <section
      className="matching-dataset-panel"
      aria-label="Training dataset availability"
    >
      <div className="matching-dataset-header">
        <h3>Training dataset availability</h3>
        <span className={`status-pill ${dataset.dataset_changed_since_last_training ? 'info' : 'neutral'}`}>
          {!dataset.has_successful_training
            ? 'No training run recorded'
            : dataset.dataset_changed_since_last_training
              ? 'New eligible data since last training'
              : 'Dataset matches last training'}
        </span>
      </div>
      <p className="matching-dataset-note">
        Current availability is measured now. Last-training values are the frozen snapshot of the
        last successful run — training is explicit and never runs automatically.
      </p>

      <p className="matching-dataset-group-label">Training data</p>
      <dl className="matching-dataset-stats">
        <div>
          <dt>Available jobs</dt>
          <dd data-testid="available-jobs">{count(comparison.available_jobs)}</dd>
        </div>
        <div>
          <dt>Eligible training jobs</dt>
          <dd data-testid="eligible-jobs">{count(comparison.eligible_training_jobs)}</dd>
        </div>
        <div>
          <dt>Available candidate-job pairs</dt>
          <dd data-testid="available-pairs">{count(comparison.available_pairs)}</dd>
        </div>
        <div>
          <dt>Eligible training pairs</dt>
          <dd data-testid="eligible-pairs">{count(comparison.eligible_training_pairs)}</dd>
        </div>
        <div>
          <dt>Pairs used in last successful training</dt>
          <dd data-testid="last-training-pairs">{count(comparison.last_training_pairs)}</dd>
        </div>
        <div>
          <dt>Candidates used in last successful training</dt>
          <dd>{count(lastTraining?.candidates_in_training)}</dd>
        </div>
        <div>
          <dt>Jobs used in last successful training</dt>
          <dd data-testid="last-training-jobs">{count(comparison.last_training_jobs)}</dd>
        </div>
      </dl>

      <details className="matching-dataset-disclosure">
        <summary>Current dataset inventory</summary>
        <dl className="matching-dataset-stats">
          <div>
            <dt>Stored jobs</dt>
            <dd>{count(current.stored_jobs)}</dd>
          </div>
          <div>
            <dt>Stored pairs (incl. removed)</dt>
            <dd>{count(current.stored_pairs)}</dd>
          </div>
          <div>
            <dt>Reviewed active pairs</dt>
            <dd>{count(current.reviewed_active_pairs)}</dd>
          </div>
          <div>
            <dt>Ineligible active pairs</dt>
            <dd>{count(current.ineligible_active_pairs)}</dd>
          </div>
          <div>
            <dt>Removed assignments</dt>
            <dd>{count(current.removed_pairs)}</dd>
          </div>
          <div>
            <dt>Eligible pairs since last training</dt>
            <dd>{dataset.new_data_comparable ? count(pending) : 'Not comparable'}</dd>
          </div>
        </dl>
      </details>

      <details className="matching-dataset-disclosure">
        <summary>Training history</summary>
        {lastTraining ? (
          <div className="matching-training-history">
            <p>
              Version {lastTraining.version ?? '—'} · {count(lastTraining.rows_fitted)} pairs across{' '}
              {count(lastTraining.jobs_in_training)} job groups · {lastTraining.lifecycle_status ?? '—'}
              {lastTraining.is_active_inference_model ? ' · serving predictions' : ''}
            </p>
            <p className="break-all">Dataset fingerprint: {lastTraining.dataset_fingerprint ?? '—'}</p>
            <p className="break-all">
              Current dataset fingerprint: {current.dataset_fingerprint ?? '—'}
            </p>
            {lastTraining.metrics && (
              <p>
                Recorded metrics: macro-F1 {metric(lastTraining.metrics.macro_f1)} · balanced accuracy{' '}
                {metric(lastTraining.metrics.balanced_accuracy)}
              </p>
            )}
            {lastTraining.active_inference_model &&
              !lastTraining.is_active_inference_model && (
                <p>
                  Serving model {lastTraining.active_inference_model.version ?? '—'} was trained on{' '}
                  {count(lastTraining.active_inference_model.rows_fitted)} pairs across{' '}
                  {count(lastTraining.active_inference_model.jobs_in_training)} job groups.
                </p>
              )}
          </div>
        ) : (
          <p className="mt-2">No successful training run is recorded in the model registry.</p>
        )}

        {trainingJobs.length > 0 && (
          <div className="matching-training-history mt-3">
            <p className="matching-training-history-label">Durable training jobs</p>
            {trainingJobs.map((job) => (
              <div
                key={job.id}
                className="matching-training-job"
              >
                <span>{job.model_type}</span>
                <span
                  data-testid={`training-job-status-${job.id}`}
                  className={`status-pill ${statusTone(job.status)}`}
                >
                  {statusLabel(job.status)}
                </span>
                {job.status === 'failed' && job.error_details && (
                  <p className="matching-training-error">{job.error_details}</p>
                )}
                {job.status === 'succeeded' && job.metrics && Object.keys(job.metrics).length > 0 && (
                  <p className="matching-training-metrics">
                    metrics: {Object.entries(job.metrics)
                      .map(([k, v]) => `${k}: ${v}`)
                      .join(' · ')}
                  </p>
                )}
                <span className="matching-training-fingerprint">
                  {job.dataset_fingerprint}
                </span>
              </div>
            ))}
          </div>
        )}
      </details>

      <div className="matching-training-controls">
        {notifications.length > 0 && (
          <div aria-live="polite" className="matching-training-notifications">
            {notifications.map((notification) => (
              <div
                key={notification.id}
                className={`matching-training-notice ${notification.tone === 'error' ? 'is-warning' : notification.tone === 'success' ? 'is-ready' : ''}`}
                role={notification.tone === 'error' ? 'alert' : 'status'}
              >
                {notification.message}
              </div>
            ))}
          </div>
        )}
        {retraining.training_supported === true ? (
          <div className="matching-training-notice is-ready" role="status">
            <strong>Durable training is available</strong>
            <p>
              Training jobs are tracked durably and run in the background. Submit training and poll
              status below.
            </p>
          </div>
        ) : (
          <div className="matching-training-notice is-warning" role="status">
            <strong>Training unavailable</strong>
            <p title={retraining.note}>{retraining.note}</p>
            {trainingMessage && (
              <details>
                <summary>View blockers</summary>
                <p>{trainingMessage}</p>
              </details>
            )}
          </div>
        )}
        <div className="matching-training-action">
          <button
            type="button"
            className="button-primary"
            disabled={!canTrain || submitting}
            onClick={handleTrainAll}
          >
            {submitting ? 'Starting…' : 'Train all eligible models'}
          </button>
          {submitError && <p className="matching-training-error">{submitError}</p>}
          {!canTrain &&
            retraining.training_supported !== true && (
              <p>
                Minimums: {dataset.eligibility.minimums.pairs} pairs,{' '}
                {dataset.eligibility.minimums.job_groups} job groups,{' '}
                {dataset.eligibility.minimums.relevance_levels} relevance levels.
              </p>
            )}
        </div>
      </div>
    </section>
  )
}
