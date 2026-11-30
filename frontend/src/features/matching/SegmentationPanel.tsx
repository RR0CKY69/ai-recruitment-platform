import type { SegmentationResult } from './aiApi'

export default function SegmentationPanel({ data }: { data: SegmentationResult }) {
  return (
    <section className="mt-4 rounded-xl border border-slate-800 p-3" aria-label="Candidate segmentation">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-100">Candidate segments (descriptive only)</h3>
        <span className="text-xs text-slate-400">
          {data.n_clusters} clusters · silhouette {data.silhouette_score != null ? data.silhouette_score.toFixed(3) : '—'}
        </span>
      </div>
      {data.segments.length === 0 ? (
        <p className="mt-2 text-sm text-slate-400">No segments were returned for this workspace.</p>
      ) : (
        <ul className="mt-2 grid gap-2 text-xs text-slate-300 md:grid-cols-2">
          {data.segments.map(segment => (
            <li key={segment.segment} className="rounded-lg border border-slate-800 p-2">
              <span className="font-semibold text-slate-100">{segment.label}</span> · {segment.size} candidates
              <div className="mt-1 text-slate-400">
                {Object.entries(segment.profiles)
                  .map(([feature, value]) => `${feature.replace(/_/g, ' ')}: ${value}`)
                  .join(' · ')}
              </div>
              {segment.candidate_names.length > 0 && (
                <p className="mt-2 text-slate-500">
                  Members: {segment.candidate_names.slice(0, 3).join(', ')}
                  {segment.candidate_names.length > 3 ? ` +${segment.candidate_names.length - 3} more` : ''}
                </p>
              )}
            </li>
          ))}
        </ul>
      )}
      <details className="mt-3 text-xs text-slate-400">
        <summary className="cursor-pointer text-indigo-200">Features used</summary>
        <ul className="mt-2 space-y-1">
          {data.features.map(feature => (
            <li key={feature.name}>{feature.description}</li>
          ))}
        </ul>
      </details>
      {data.warnings.length > 0 && (
        <ul className="mt-2 space-y-1 text-xs text-amber-200/80">
          {data.warnings.map(warning => <li key={warning}>{warning}</li>)}
        </ul>
      )}
      <p className="mt-2 text-xs text-slate-400">
        Segments describe profile structure, not suitability. Excluded: {data.excluded_attributes.slice(0, 4).join(', ')}.
      </p>
      <p className="mt-2 text-xs text-slate-500">{data.stability_note}</p>
    </section>
  )
}
