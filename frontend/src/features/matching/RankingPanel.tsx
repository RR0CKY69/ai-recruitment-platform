import type { RankingReadiness, RankingResponse, SuitabilityResponse } from './aiApi'
import type { MatchResult } from './api'

export default function RankingPanel({
  data,
  suitability,
  matching,
  suitabilityUnavailable = false,
  matchingUnavailable = false,
  readiness,
  jobTitle,
}: {
  data: RankingResponse | null
  suitability: SuitabilityResponse | null
  matching: MatchResult[] | null
  suitabilityUnavailable?: boolean
  matchingUnavailable?: boolean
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
      {(suitabilityUnavailable || matchingUnavailable) && (
        <p className="mt-2 text-xs text-amber-200/90" role="status">
          Some supporting metrics could not be loaded. Missing values are shown as “Not calculated”.
        </p>
      )}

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
          <table className="table-shell w-full table-fixed text-xs">
            <thead>
              <tr>
                <th className="w-[6%]" title="Order produced by the ranking regressor">Rank</th>
                <th className="w-[25%]" title="Joined by candidate UUID">Candidate</th>
                <th className="w-[16%]" title="RandomForestClassifier suitability class, not ranking relevance">Suitability</th>
                <th className="w-[14%]" title="RandomForestRegressor continuous ordinal relevance on a 0–2 scale">Expected relevance</th>
                <th className="w-[13%]" title="Existing TF-IDF cosine similarity on a 0–1 scale">TF-IDF</th>
                <th className="w-[13%]" title="Existing matching signal normalized to a percentage">Skill coverage</th>
                <th className="w-[13%]" title="Existing experience compatibility signal">Experience</th>
              </tr>
            </thead>
            <tbody>
              {data.entries.map(entry => {
                const suitabilityPrediction = suitability?.predictions.find(
                  prediction => prediction.candidate_id === entry.candidate_id,
                )
                const matchingResult = matching?.find(result => result.candidate_id === entry.candidate_id)
                const tfidf = matchingResult?.tfidf_similarity
                  ?? suitabilityPrediction?.signals.tfidf_similarity
                  ?? null
                const coverage = matchingResult?.skill_coverage == null
                  ? suitabilityPrediction?.signals.skill_coverage_percent ?? null
                  : matchingResult.skill_coverage * 100
                const unknown = suitabilityPrediction?.signals.experience_unknown
                const experience = matchingResult?.experience_compatibility
                  ?? (unknown === true
                    ? 'Unknown'
                    : suitabilityPrediction?.signals.experience_gap == null
                      ? null
                      : `${suitabilityPrediction.signals.experience_gap >= 0 ? '+' : ''}${suitabilityPrediction.signals.experience_gap} years`)
                const notCalculated = <span title="This metric was not returned by the supporting endpoint">Not calculated</span>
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
                    <td className="align-top">{suitabilityPrediction?.predicted_class ?? notCalculated}</td>
                    <td className="align-top">{entry.expected_relevance.toFixed(2)} / 2</td>
                    <td className="align-top">{tfidf == null ? notCalculated : tfidf.toFixed(3)}</td>
                    <td className="align-top">{coverage == null ? notCalculated : `${coverage.toFixed(1)}%`}</td>
                    <td className="align-top">{experience ?? notCalculated}</td>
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
