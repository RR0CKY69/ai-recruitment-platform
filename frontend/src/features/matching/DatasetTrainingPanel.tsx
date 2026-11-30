import type { DatasetAvailability } from './aiApi'

function count(value: number | null | undefined) {
  return value == null ? '—' : String(value)
}

export default function DatasetTrainingPanel({ dataset }: { dataset: DatasetAvailability }) {
  const { current, comparison, last_successful_training: lastTraining, retraining } = dataset
  const pending = dataset.pairs_pending_next_training
  return (
    <section
      className="mt-4 rounded-xl border border-slate-800 p-3"
      aria-label="Training dataset availability"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-100">Training dataset availability</h3>
        <span className={`status-pill ${dataset.dataset_changed_since_last_training ? 'info' : 'neutral'}`}>
          {!dataset.has_successful_training
            ? 'No training run recorded'
            : dataset.dataset_changed_since_last_training
              ? 'New eligible data since last training'
              : 'Dataset matches last training'}
        </span>
      </div>
      <p className="mt-1 text-xs text-slate-400">
        Current availability is measured now. Last-training values are the frozen snapshot of the
        last successful run — training is explicit and never runs automatically.
      </p>

      <dl className="mt-3 grid gap-3 text-xs text-slate-300 sm:grid-cols-2 lg:grid-cols-3">
        <div>
          <dt className="text-slate-500">Available jobs</dt>
          <dd data-testid="available-jobs">{count(comparison.available_jobs)}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Eligible training jobs</dt>
          <dd data-testid="eligible-jobs">{count(comparison.eligible_training_jobs)}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Available candidate-job pairs</dt>
          <dd data-testid="available-pairs">{count(comparison.available_pairs)}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Eligible training pairs</dt>
          <dd data-testid="eligible-pairs">{count(comparison.eligible_training_pairs)}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Pairs used in last successful training</dt>
          <dd data-testid="last-training-pairs">{count(comparison.last_training_pairs)}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Jobs used in last successful training</dt>
          <dd data-testid="last-training-jobs">{count(comparison.last_training_jobs)}</dd>
        </div>
      </dl>

      <dl className="mt-3 grid gap-3 text-xs text-slate-300 sm:grid-cols-2 lg:grid-cols-3">
        <div>
          <dt className="text-slate-500">Stored jobs</dt>
          <dd>{count(current.stored_jobs)}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Stored pairs (incl. removed)</dt>
          <dd>{count(current.stored_pairs)}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Reviewed active pairs</dt>
          <dd>{count(current.reviewed_active_pairs)}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Ineligible active pairs</dt>
          <dd>{count(current.ineligible_active_pairs)}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Removed assignments</dt>
          <dd>{count(current.removed_pairs)}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Eligible pairs since last training</dt>
          <dd>{count(pending)}</dd>
        </div>
      </dl>

      <details className="mt-3 text-xs text-slate-400">
        <summary className="cursor-pointer text-indigo-200">Last successful training run</summary>
        {lastTraining ? (
          <div className="mt-2 space-y-1">
            <p>
              Version {lastTraining.version ?? '—'} · {count(lastTraining.rows_fitted)} pairs across{' '}
              {count(lastTraining.jobs_in_training)} job groups · {lastTraining.lifecycle_status ?? '—'}
              {lastTraining.is_active_inference_model ? ' · serving predictions' : ''}
            </p>
            <p className="break-all">Dataset fingerprint: {lastTraining.dataset_fingerprint ?? '—'}</p>
            <p className="break-all">
              Current dataset fingerprint: {current.dataset_fingerprint ?? '—'}
            </p>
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
      </details>

      <div className="mt-3 text-xs">
        {retraining.available ? (
          <p className="text-emerald-200">
            The dataset meets the eligibility gates. Operator command: <code>{retraining.command}</code>
          </p>
        ) : (
          <p className="text-amber-200">
            Retraining is not available yet:{' '}
            {dataset.eligibility.blockers.join('; ') || 'dataset gates are not met'}
          </p>
        )}
        <p className="mt-1 text-slate-400">
          Minimums: {dataset.eligibility.minimums.pairs} pairs,{' '}
          {dataset.eligibility.minimums.job_groups} job groups,{' '}
          {dataset.eligibility.minimums.relevance_levels} relevance levels. Quality gates are
          unchanged.
        </p>
      </div>
    </section>
  )
}
