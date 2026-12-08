import type { DatasetAvailability } from './aiApi'
import {
  clearTrainingHistory,
  submitAllEligibleModels,
  fetchTrainingHealth,
  fetchTrainingHistory,
  fetchTrainingJob,
  fetchTrainingReadiness,
  type TrainingHealth,
  type TrainingJob,
  type TrainingJobStatus,
} from '../ml-models/api'
import { useCallback, useEffect, useRef, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { getApiErrorMessage } from '../../lib/apiErrors'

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

/** Human-readable queue-vs-execution phrasing for a job's lifecycle. */
function progressDetail(job: TrainingJobEntry): string | null {
  switch (job.status) {
    case 'queued':
      return 'Waiting for the training worker to claim this job (queued — not yet training).'
    case 'running':
      return 'The worker has claimed this job and is training now.'
    case 'cancelled':
      return 'This attempt was archived or cancelled before completion; no model was produced.'
    case 'failed':
      return job.error_details
        ? `Training failed: ${job.error_details}`
        : 'Training failed. Retries were exhausted without a readable error.'
    default:
      return null
  }
}

function formatAge(seconds: number | null | undefined): string {
  if (seconds == null) return 'unknown'
  if (seconds < 60) return `${seconds}s ago`
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`
  return `${Math.floor(seconds / 3600)}h ago`
}

export default function DatasetTrainingPanel({
  dataset,
  historyRefreshToken = 0,
}: {
  dataset: DatasetAvailability
  historyRefreshToken?: number
}) {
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
  const queryClient = useQueryClient()
  const readinessQuery = useQuery({
    queryKey: ['training-readiness', dataset.workspace_id],
    queryFn: () => fetchTrainingReadiness(dataset.workspace_id),
    enabled: !!dataset.workspace_id,
  })
  // Real backend operational health (never inferred from the UI).
  const healthQuery = useQuery({
    queryKey: ['training-health', dataset.workspace_id],
    queryFn: () => fetchTrainingHealth(dataset.workspace_id),
    enabled: !!dataset.workspace_id,
    refetchInterval: 30_000,
    retry: 1,
  })
  const health: TrainingHealth | null = healthQuery.data ?? null
  const backendCanTrain =
    readinessQuery.data?.models.some((model) => model.can_train_now) === true

  const [trainingJobs, setTrainingJobs] = useState<TrainingJobEntry[]>([])
  const [submitting, setSubmitting] = useState(false)
  const [clearing, setClearing] = useState(false)
  const [submitError, setSubmitError] = useState<string | null>(null)
  const [historyError, setHistoryError] = useState<string | null>(null)
  const [pollWarning, setPollWarning] = useState<string | null>(null)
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
      setHistoryError(null)
    } catch (error: unknown) {
      // History is best-effort; keep previously observed jobs but make the
      // failure visible so the user knows the list may be stale.
      if (activeWorkspaceRef.current === ws) {
        setHistoryError(getApiErrorMessage(error, 'Training history could not be loaded.'))
      }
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
  }, [workspaceId, historyRefreshToken, refreshJobs])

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
            setPollWarning(null)
            void refreshJobs()
            void queryClient.invalidateQueries({
              queryKey: ['training-readiness', workspaceId],
            })
            void queryClient.invalidateQueries({
              queryKey: ['ai-capabilities', workspaceId],
            })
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
          // Transient polling error: keep the previous status and retry, but
          // surface it so a silently failing poll is noticeable and recoverable.
          setPollWarning(
            getApiErrorMessage(error, 'Live status updates are temporarily unavailable; retrying.')
          )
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
  }, [workspaceId, inFlightKey, refreshJobs, queryClient])

  const handleTrainAll = async () => {
    if (!canTrain || !dataset.workspace_id) return
    setSubmitting(true)
    setSubmitError(null)
    try {
      const readiness = await fetchTrainingReadiness(dataset.workspace_id)
      queryClient.setQueryData(['training-readiness', dataset.workspace_id], readiness)
      if (!readiness.models.some((model) => model.can_train_now)) {
        await refreshJobs()
        setSubmitError(
          readiness.models.find((model) => model.model_type === 'suitability')?.reason ??
            'The backend does not currently report an eligible model.'
        )
        return
      }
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
      void queryClient.invalidateQueries({
        queryKey: ['training-readiness', dataset.workspace_id],
      })
    } catch (error: unknown) {
      setSubmitError(getApiErrorMessage(error, 'Training could not be started.'))
      await refreshJobs()
      void queryClient.invalidateQueries({
        queryKey: ['training-readiness', dataset.workspace_id],
      })
    } finally {
      if (mountedRef.current) setSubmitting(false)
    }
  }

  const handleClearHistory = async () => {
    if (!dataset.workspace_id || clearing) return
    const confirmed = window.confirm(
      'Clear failed training attempts and queued attempts that have not started for this workspace? ' +
        'Queued attempts will be cancelled and hidden from active history, and their pending outbox events will be cancelled. ' +
        'Running jobs, succeeded jobs, model artifacts, registered models, jobs, candidates, evaluations, labels, and datasets will not be changed.'
    )
    if (!confirmed) return

    setClearing(true)
    setSubmitError(null)
    try {
      const result = await clearTrainingHistory(dataset.workspace_id)
      notify({
        tone: 'info',
        message: `Archived ${result.archived_queued_jobs} queued and ${result.archived_failed_jobs} failed training attempt(s).`,
      })
      await refreshJobs()
      void queryClient.invalidateQueries({
        queryKey: ['training-readiness', dataset.workspace_id],
      })
      void queryClient.invalidateQueries({
        queryKey: ['ai-capabilities', dataset.workspace_id],
      })
    } catch (error: unknown) {
      setSubmitError(getApiErrorMessage(error, 'Training history could not be cleared.'))
    } finally {
      if (mountedRef.current) setClearing(false)
    }
  }

  const hasClearableJobs = trainingJobs.some(
    (job) => job.status === 'queued' || job.status === 'failed'
  )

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
        <summary>Worker health</summary>
        {healthQuery.isError ? (
          <p className="matching-training-error" role="status">
            Worker health could not be loaded. Training may still work; this panel only
            reports backend status.
          </p>
        ) : !health ? (
          <p className="mt-2">Checking worker health…</p>
        ) : (
          <div className="matching-training-history mt-2">
            <p>
              Pipeline status:{' '}
              <span
                data-testid="training-health-status"
                className={`status-pill ${health.status === 'healthy' ? 'success' : health.status === 'degraded' ? 'warning' : 'error'}`}
              >
                {health.status}
              </span>{' '}
              {health.any_worker_healthy
                ? `· a worker polled ${formatAge(
                    Math.min(
                      ...health.workers
                        .map(w => w.last_poll_success_age_seconds)
                        .filter((v): v is number => v != null)
                    )
                  )}`
                : '· no worker has polled successfully recently'}
            </p>
            {health.reasons.length > 0 && (
              <ul className="matching-training-error">
                {health.reasons.map(reason => (
                  <li key={reason}>{reason}</li>
                ))}
              </ul>
            )}
            <p>
              Queued beyond SLA: {health.queued_jobs.queued_over_sla} · Expired leases:{' '}
              {health.queued_jobs.running_lease_expired} · Pending outbox:{' '}
              {health.outbox.pending_count} · Registered models: {health.registry.registered_models}
            </p>
            <p>
              Queue: {health.queue_configuration.topic} /{' '}
              {health.queue_configuration.consumer_group} / {health.queue_configuration.region}
            </p>
          </div>
        )}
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
                <span className="matching-training-job-id">{job.id}</span>
                <span
                  data-testid={`training-job-status-${job.id}`}
                  className={`status-pill ${statusTone(job.status)}`}
                >
                  {statusLabel(job.status)}
                </span>
                {job.status === 'failed' && job.error_details && (
                  <p className="matching-training-error">{job.error_details}</p>
                )}
                {progressDetail(job) && job.status !== 'failed' && (
                  <p className="matching-training-progress">{progressDetail(job)}</p>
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
            disabled={!canTrain || !backendCanTrain || submitting || readinessQuery.isLoading}
            onClick={handleTrainAll}
          >
            {submitting ? 'Starting…' : 'Train all eligible models'}
          </button>
          {hasClearableJobs && (
            <button
              type="button"
              className="button-secondary"
              disabled={clearing}
              onClick={handleClearHistory}
            >
              {clearing ? 'Clearing…' : 'Clear Training History'}
            </button>
          )}
          {submitError && (
            <p role="alert" className="matching-training-error">
              {submitError}
            </p>
          )}
          {historyError && (
            <p role="status" className="matching-training-error">
              {historyError}{' '}
              <button type="button" className="link-button" onClick={() => void refreshJobs()}>
                Retry
              </button>
            </p>
          )}
          {pollWarning && (
            <p role="status" className="matching-training-error">
              {pollWarning}
            </p>
          )}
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
