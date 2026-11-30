import type { CapabilityStatus } from './aiApi'

function text(value: unknown) {
  return value == null || value === '' ? '—' : String(value)
}

export default function ModelCardPanel({ capability }: { capability: CapabilityStatus }) {
  const registry = (capability.details.registry ?? {}) as Record<string, unknown>
  const metrics = (registry.metrics ?? {}) as Record<string, unknown>
  const featureColumns = Array.isArray(registry.feature_columns) ? registry.feature_columns : []
  return (
    <section className="mt-4 rounded-xl border border-slate-800 p-3" aria-label="Suitability model card">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-100">Suitability model card</h3>
        <span className="text-xs text-slate-400">
          {text(registry.model_name)} · {text(registry.version)} ({text(registry.model_version_id)})
        </span>
      </div>
      <dl className="mt-3 grid gap-3 text-xs text-slate-300 sm:grid-cols-2 lg:grid-cols-3">
        <div><dt className="text-slate-500">Algorithm</dt><dd>{text(registry.algorithm)}</dd></div>
        <div><dt className="text-slate-500">Lifecycle</dt><dd>{text(registry.lifecycle_status)}</dd></div>
        <div><dt className="text-slate-500">Training pairs (model run)</dt><dd>{text(registry.rows_fitted)}</dd></div>
        <div><dt className="text-slate-500">Job groups (model run)</dt><dd>{text(registry.jobs_in_training)}</dd></div>
        <div><dt className="text-slate-500">Dataset fingerprint</dt><dd className="break-all">{text(registry.dataset_fingerprint)}</dd></div>
        <div><dt className="text-slate-500">Validation</dt><dd>{text(registry.validation_strategy)} · {text(registry.fold_count)} folds</dd></div>
        <div><dt className="text-slate-500">Macro-F1</dt><dd>{text(metrics.macro_f1)}</dd></div>
        <div><dt className="text-slate-500">Balanced accuracy</dt><dd>{text(metrics.balanced_accuracy)}</dd></div>
      </dl>
      <details className="mt-3 text-xs text-slate-400">
        <summary className="cursor-pointer text-indigo-200">Feature schema and limitations</summary>
        <p className="mt-2">Schema: {featureColumns.length ? featureColumns.join(', ') : '—'}</p>
        <ul className="mt-2 list-disc space-y-1 pl-4">
          {capability.limitations.map(limitation => <li key={limitation}>{limitation}</li>)}
        </ul>
      </details>
    </section>
  )
}
