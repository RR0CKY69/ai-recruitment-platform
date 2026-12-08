import type { RankingReadiness, RankingResponse } from './aiApi'

function componentValue(entry: RankingResponse['entries'][number], key: string) {
  const value = entry.explanation_components[key]
  return typeof value === 'number' ? value : null
}

export default function RankingPanel({
  data,
  readiness,
  jobTitle,
}: {
  data: RankingResponse | null
  readiness: RankingReadiness | null
  jobTitle?: string | null
}) {
  const currentReadiness = data?.readiness ?? readiness
  const jobs = currentReadiness?.jobs ?? {}
  const jobEntries = Object.entries(jobs)

  return (
    <section className="mt-4 rounded-xl border border-slate-800 p-3" aria-label="Candidate ranking">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">
             {data?.model_kind === 'trained'
               ? 'Registered RandomForestRegressor ranking model'
               : 'Suitability fallback ordering — registered ranker unavailable'}
          </h3>
          {jobTitle && <p className="mt-1 text-xs text-slate-400">Job being evaluated: {jobTitle}</p>}
        </div>
        <span className="text-xs text-slate-400">
           {data?.model_version ? `Version ${data.model_version} · ` : ''}Experimental · human review required
        </span>
      </div>
      <p className="mt-1 text-xs text-slate-400">
         Candidates are ordered by continuous predicted ordinal relevance from the registered ranking model.
        This display does not change pipeline stages or shortlist decisions.
      </p>

      {currentReadiness && (
        <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950/30 p-3 text-xs text-slate-300">
          <div className="flex flex-wrap gap-x-5 gap-y-2">
            <span>
              Training-data readiness:{' '}
              <strong>{currentReadiness.state === 'trainable' ? 'gate met' : 'not met'}</strong>
            </span>
            <span>
              Jobs needed: <strong>{currentReadiness.jobs_needed ?? '—'}</strong>
            </span>
            <span>
              Folds passing:{' '}
              <strong>
                {currentReadiness.folds_passing ?? '—'} / {currentReadiness.folds_required ?? '—'}
              </strong>
            </span>
          </div>
          <p className="mt-2 text-amber-200/90">{currentReadiness.reason}</p>
          {jobEntries.length > 0 && (
            <details className="mt-2">
              <summary className="cursor-pointer text-indigo-200">Per-job readiness gaps</summary>
              <ul className="mt-2 space-y-1 text-slate-400">
                {jobEntries.map(([jobId, job]) => (
                  <li key={jobId}>
                    <span className="font-mono text-slate-500">{jobId}</span>:{' '}
                    {job.ready ? 'ready' : job.gaps.join('; ')}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}

      {!data || data.entries.length === 0 ? (
        <p className="mt-3 text-sm text-slate-400">
           {data ? 'No ranked candidates were returned for this job.' : 'Run the ranking model to view assigned candidates.'}
        </p>
      ) : (
        <div className="mt-3 overflow-x-auto">
          <table className="table-shell min-w-full">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Candidate</th>
                <th>Suitability</th>
                <th>Expected relevance</th>
                <th>TF-IDF</th>
                <th>Skill coverage</th>
                <th>Experience</th>
              </tr>
            </thead>
            <tbody>
              {data.entries.map(entry => {
                const tfidf = componentValue(entry, 'tfidf_similarity')
                const coverage = componentValue(entry, 'skill_coverage_percent')
                const gap = componentValue(entry, 'experience_gap')
                const unknown = componentValue(entry, 'experience_unknown')
                return (
                  <tr key={entry.candidate_id}>
                    <td className="align-top font-semibold">{entry.rank}</td>
                    <td className="align-top">
                      <strong>{entry.candidate_name ?? entry.candidate_id}</strong>
                      <details className="mt-2">
                        <summary className="cursor-pointer text-xs text-indigo-200">Explain</summary>
                        <ul className="mt-2 space-y-1 text-xs text-slate-400">
                          {entry.rationale.map(item => <li key={item}>{item}</li>)}
                          <li>{entry.tie_break_explanation}</li>
                        </ul>
                      </details>
                    </td>
                    <td className="align-top">{entry.predicted_class ?? '—'}</td>
                    <td className="align-top">{entry.expected_relevance.toFixed(2)} / 2</td>
                    <td className="align-top">{tfidf == null ? '—' : tfidf.toFixed(3)}</td>
                    <td className="align-top">{coverage == null ? '—' : `${coverage.toFixed(1)}%`}</td>
                    <td className="align-top">
                      {unknown === 1 ? 'Unknown' : gap == null ? '—' : `${gap >= 0 ? '+' : ''}${gap} years`}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
