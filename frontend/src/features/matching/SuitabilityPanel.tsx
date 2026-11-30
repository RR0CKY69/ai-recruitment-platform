import type { SuitabilityResponse } from './aiApi'

function percent(value: number) {
  return `${Math.round(value)}%`
}

export default function SuitabilityPanel({ data }: { data: SuitabilityResponse }) {
  return (
    <section className="mt-4 rounded-xl border border-slate-800 p-3" aria-label="Suitability predictions">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-100">Experimental suitability predictions</h3>
        <span className="text-xs text-slate-400">
          {data.model_version_id} · lifecycle: {data.lifecycle_status}
        </span>
      </div>
      <p className="mt-1 text-xs text-amber-200/90">
        Uncalibrated class probabilities. Decision support only — a human reviewer remains responsible.
      </p>
      {data.predictions.length === 0 ? (
        <p className="mt-3 text-sm text-slate-400">No predictions were returned for the assigned candidates.</p>
      ) : (
        <div className="mt-2 overflow-x-auto">
          <table className="table-shell min-w-full">
            <thead>
              <tr>
                <th>Candidate</th>
                <th>Suitability</th>
                <th>Expected relevance</th>
                <th>Evidence</th>
              </tr>
            </thead>
            <tbody>
              {data.predictions.map(prediction => {
                const signals = prediction.signals ?? {
                  matched_skills: [],
                  missing_skills: [],
                  skill_coverage_percent: 0,
                  experience_gap: null,
                  experience_unknown: true,
                  tfidf_similarity: 0,
                  location_compatibility: 'Unknown',
                }
                return (
                  <tr key={prediction.candidate_id}>
                    <td className="min-w-0 align-top">
                      <strong>{prediction.candidate_name}</strong>
                      <details className="mt-2">
                        <summary className="cursor-pointer text-xs text-indigo-200">Explain</summary>
                        <ul className="mt-2 space-y-1 text-xs text-slate-400">
                          {(prediction.rationale ?? []).map(item => <li key={item}>{item}</li>)}
                        </ul>
                      </details>
                    </td>
                    <td className="align-top">
                      <div className="font-medium">{prediction.predicted_class}</div>
                      <div className="mt-1 space-y-1">
                        {Object.entries(prediction.class_probabilities).map(([label, value]) => (
                          <div key={label} className="min-w-32 text-xs text-slate-400">
                            <div className="flex justify-between gap-2">
                              <span>{label}</span><span>{percent(value * 100)}</span>
                            </div>
                            <div className="mt-1 h-1.5 rounded bg-slate-800">
                              <div className="h-1.5 rounded bg-indigo-400" style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} />
                            </div>
                          </div>
                        ))}
                      </div>
                    </td>
                    <td className="align-top">{prediction.expected_relevance.toFixed(2)} / 2</td>
                    <td className="align-top text-xs text-slate-400">
                      <div>Coverage: {percent(signals.skill_coverage_percent)}</div>
                      <div>TF-IDF: {signals.tfidf_similarity.toFixed(3)}</div>
                      <div>{signals.experience_unknown ? 'Experience: unknown' : `Experience gap: ${signals.experience_gap ?? 0} years`}</div>
                      <div>Location: {signals.location_compatibility ?? 'Unknown'}</div>
                      <div className="mt-1">Matched: {signals.matched_skills.join(', ') || 'none'}</div>
                      <div>Missing: {signals.missing_skills.join(', ') || 'none'}</div>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
      <p className="mt-2 text-xs text-slate-400">
        Cross-validation: macro-F1 {data.cross_validation_metrics.macro_f1?.toFixed(3) ?? '—'}, balanced accuracy{' '}
        {data.cross_validation_metrics.balanced_accuracy?.toFixed(3) ?? '—'} over {data.fold_count} job-grouped folds.
      </p>
    </section>
  )
}
