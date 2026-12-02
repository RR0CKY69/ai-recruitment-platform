import type { DatasetAvailability } from './aiApi'
import {
  submitAllEligibleModels,
  fetchTrainingHistory,
  type TrainingJob,
  type TrainingJobStatus,
} from '../ml-models/api'
import { useCallback, useEffect, useRef, useState } from 'react'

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
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null)

  const toEntry = (job: TrainingJob): TrainingJobEntry => ({
    id: job.id,
    model_type: job.model_type,
    status: job.status,
    dataset_fingerprint: job.dataset_fingerprint,
    metrics: job.metrics,
    error_details: job.error_details,
  })

  const refreshJobs = useCallback(async () => {
    if (!dataset.workspace_id) return
    try {
      const jobs = await fetchTrainingHistory(dataset.workspace_id)
      setTrainingJobs(jobs.map(toEntry))
    } catch {
      // History is best-effort; keep previously observed jobs.
    }
  }, [dataset.workspace_id])

  // Poll status while at least one job is still in flight.
  useEffect(() => {
    const inFlight = trainingJobs.some(
      (job) => job.status === 'queued' || job.status === 'running'
    )
    if (inFlight && !pollRef.current) {
      pollRef.current = setInterval(refreshJobs, 3000)
    }
    if (!inFlight && pollRef.current) {
      clearInterval(pollRef.current)
      pollRef.current = null
    }
    return () => {
      if (pollRef.current) {
        clearInterval(pollRef.current)
        pollRef.current = null
      }
    }
  }, [trainingJobs, refreshJobs])

  const handleTrainAll = async () => {
    if (!canTrain || !dataset.workspace_id) return
    setSubmitting(true)
    setSubmitError(null)
    try {
      const submitted = await submitAllEligibleModels(dataset.workspace_id)
      const entries: TrainingJobEntry[] = submitted.map((item) => ({
        id: item.job_id,
        model_type: 'suitability',
        status: item.status,
      }))
      setTrainingJobs((prev) => [...prev, ...entries])
      await refreshJobs()
    } catch (error: any) {
      setSubmitError(
        error?.response?.data?.detail ||
          error?.message ||
          'Training could not be started.'
      )
    } finally {
      setSubmitting(false)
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
                <span className={`status-pill ${statusTone(job.status)}`}>{job.status}</span>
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
