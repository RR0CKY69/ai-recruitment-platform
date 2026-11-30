import type { TimeToHireAnalytics } from './aiApi'

export default function TimeToHirePanel({ data }: { data: TimeToHireAnalytics }) {
  const metrics = data.metrics
  return (
    <section className="mt-4 rounded-xl border border-slate-800 p-3" aria-label="Time-to-hire analytics">
      <h3 className="text-sm font-semibold text-slate-100">Hiring velocity analytics</h3>
      <p className="mt-1 text-xs text-slate-400">
        Descriptive lifecycle analytics only. No days-to-fill prediction is available.
      </p>
      {data.state === 'insufficient_history' ? (
        <p className="mt-3 text-sm text-slate-400">Insufficient recorded lifecycle history for time-to-fill statistics.</p>
      ) : (
        <div className="mt-3 grid gap-2 sm:grid-cols-3">
          <Metric label="Median days to fill" value={metrics.median_time_to_fill_days == null ? '—' : `${metrics.median_time_to_fill_days}`} />
          <Metric label="Mean days to fill" value={metrics.mean_time_to_fill_days == null ? '—' : `${metrics.mean_time_to_fill_days}`} />
          <Metric label="Filled jobs included" value={String(metrics.filled_jobs_included)} />
        </div>
      )}
      <div className="mt-3 text-xs text-slate-300">
        Coverage: {data.coverage.complete_records}/{data.coverage.jobs_total} complete records ({data.coverage.coverage_percentage}%).
        {' '}Missing opening events: {data.coverage.jobs_missing_open_event}; missing fill events: {data.coverage.jobs_missing_fill_event}.
      </div>
      {!!metrics.open_job_ages.length && (
        <details className="mt-3 text-xs text-slate-400">
          <summary className="cursor-pointer text-indigo-200">Open-job age</summary>
          <ul className="mt-2 space-y-1">
            {metrics.open_job_ages.map(job => <li key={job.job_id}>{job.title}: {job.age_days} days since recorded opening</li>)}
          </ul>
        </details>
      )}
      {!!metrics.stage_duration_distributions.length && (
        <details className="mt-3 text-xs text-slate-400">
          <summary className="cursor-pointer text-indigo-200">Stage-duration distributions</summary>
          <ul className="mt-2 space-y-1">
            {metrics.stage_duration_distributions.map(item => (
              <li key={item.transition}>{item.transition}: median {item.median_days} days, mean {item.mean_days} days ({item.count})</li>
            ))}
          </ul>
        </details>
      )}
      <ul className="mt-3 space-y-1 text-xs text-amber-200/80">
        {data.blockers.map(blocker => <li key={blocker}>{blocker}</li>)}
      </ul>
    </section>
  )
}

function Metric({ label, value }: { label: string; value: string }) {
  return <div className="rounded-lg border border-slate-800 p-2"><div className="text-xs text-slate-400">{label}</div><strong className="text-lg text-slate-100">{value}</strong></div>
}
