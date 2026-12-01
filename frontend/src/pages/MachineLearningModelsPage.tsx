import { useQuery } from '@tanstack/react-query'
import {
  Activity, ArrowRight, BarChart3, CheckCircle2, Clock, Cpu, Layers, List,
  LoaderCircle, MapPin, ShieldAlert, Sparkles, Users, X,
} from 'lucide-react'
import { useAuth } from '../features/auth/AuthContext'
import { fetchModelExperiments } from '../features/dashboard/api'
import { ErrorState, LoadingState } from '../components/shared/Primitives'
import ApplicationShell from '../components/layout/ApplicationShell'

interface ExperimentCapability {
  capability: string
  name: string
  status: string
  lifecycle: string
  deployed: boolean
  algorithm: string
  model_version: string | null
  dataset: {
    reviewed_pairs: number
    job_groups: number
    relevance_levels: number
    fingerprint: string
  }
  metrics: Record<string, number>
  notes: string[]
}

interface ModelExperimentsResponse {
  available: boolean
  experiment_id: string | null
  workspace_id: string
  workspace_name: string
  artifact_availability: string
  experiments: ExperimentCapability[]
}

function formatPercent(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—'
  return `${Math.round(value * 100)}%`
}

function statusBadge(state: string): { label: string; tone: string } {
  const map: Record<string, { label: string; tone: string }> = {
    experimental: { label: 'Experimental', tone: 'info' },
    trained: { label: 'Trained', tone: 'success' },
    blocked_insufficient_data: { label: 'Blocked: insufficient data', tone: 'warning' },
    unavailable_dependency: { label: 'Unavailable: dependency missing', tone: 'neutral' },
    unavailable_model: { label: 'Unavailable: model not provisioned', tone: 'neutral' },
    unavailable_integrity: { label: 'Unavailable: artifact integrity', tone: 'neutral' },
    not_trained: { label: 'Not trained', tone: 'warning' },
  }
  return map[state] ?? { label: state, tone: 'neutral' }
}

export default function MachineLearningModelsPage() {
  const { selectedWorkspace } = useAuth()
  const wsId = selectedWorkspace?.workspace_id

  const {
    data: experiments,
    isLoading,
    isError,
  } = useQuery<ModelExperimentsResponse>({
    queryKey: ['ml-model-experiments', wsId],
    queryFn: () => fetchModelExperiments(wsId!),
    enabled: !!wsId,
  })

  if (!wsId) {
    return (
      <ApplicationShell>
        <main className="min-w-0 flex-1 p-4 md:p-6">
          <div className="page-shell">
            <div className="page-header">
              <h1 className="page-title">ML Models</h1>
              <p className="text-slate-300">Select a workspace to view model experiment metadata.</p>
            </div>
          </div>
        </main>
      </ApplicationShell>
    )
  }

  if (isLoading) {
    return (
      <ApplicationShell>
        <main className="min-w-0 flex-1 p-4 md:p-6">
          <div className="page-shell">
            <div className="page-header">
              <h1 className="page-title">ML Models</h1>
            </div>
            <LoadingState label="Loading experiment metadata…" />
          </div>
        </main>
      </ApplicationShell>
    )
  }

  if (isError || !experiments) {
    return (
      <ApplicationShell>
        <main className="min-w-0 flex-1 p-4 md:p-6">
          <div className="page-shell">
            <div className="page-header">
              <h1 className="page-title">ML Models</h1>
            </div>
            <div role="alert" className="mt-4 rounded-xl border border-slate-800 bg-slate-900/50 p-4">
              <p className="text-sm text-slate-300">
                Unable to load ML experiment metadata. Please refresh and try again.
              </p>
            </div>
          </div>
        </main>
      </ApplicationShell>
    )
  }

  if (!experiments.available) {
    return (
      <ApplicationShell>
        <main className="min-w-0 flex-1 p-4 md:p-6">
          <div className="page-shell">
            <div className="page-header">
              <h1 className="page-title">ML Models</h1>
              <p className="text-slate-300">Model experiment metadata for this workspace.</p>
            </div>
            <section className="mt-6 rounded-xl border border-slate-800 bg-slate-900/50 p-4" aria-label="ML model experiments">
              <div className="flex items-center gap-2">
                <ShieldAlert size={16} aria-hidden="true" />
                <h2 className="text-sm font-semibold text-slate-100">No experiment metadata available</h2>
              </div>
              <p className="mt-2 text-sm text-slate-400">
                No trained model experiments are available for this workspace yet. Train a model
                through the Matching page or API to populate experiment metadata here.
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Workspace: <strong>{experiments.workspace_name}</strong>
                ({experiments.workspace_id})
              </p>
            </section>
          </div>
        </main>
      </ApplicationShell>
    )
  }

  return (
    <ApplicationShell>
      <main className="min-w-0 flex-1 p-4 md:p-6">
        <div className="page-shell">
          <div className="page-header">
            <h1 className="page-title">ML Models</h1>
            <p className="text-slate-300">
              Trained model experiments and readiness for workspace
              <strong>{experiments.workspace_name}</strong>.
            </p>
          </div>

          <section className="mt-6">
            <h2 className="text-sm font-semibold text-slate-400 uppercase tracking-wider ml-2 mb-3">
              Experiment Summary
            </h2>
            <div className="grid gap-4 md:grid-cols-3">
              <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                <div className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Experiment ID</div>
                <div className="mt-1 break-all text-sm text-slate-200 font-mono">
                  {experiments.experiment_id ?? '—'}
                </div>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                <div className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Artifact Storage</div>
                <div className="mt-1 text-sm text-slate-200 font-mono">
                  {experiments.artifact_availability}
                </div>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                <div className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Datasets</div>
                <div className="mt-1 text-sm text-slate-200 font-mono">
                  {experiments.experiments.length > 0 ? experiments.experiments[0].dataset.reviewed_pairs + ' reviewed pairs' : '—'}
                </div>
              </div>
            </div>
          </section>

          <section className="mt-6">
            <h2 className="text-sm font-semibold text-slate-400 uppercase tracking-wider ml-2 mb-3">
              Model Experiments
            </h2>
            {experiments.experiments.length === 0 ? (
              <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 text-center">
                <p className="text-sm text-slate-400">No trained model experiments available for this workspace.</p>
              </div>
            ) : (
              <div className="grid gap-4 md:grid-cols-3">
                {experiments.experiments.map((capability) => {
                  const status = statusBadge(capability.status)
                  const metricKeys = Object.keys(capability.metrics).filter(k => k !== 'artifact_provisioned' && k !== 'artifact_loadable')
                  return (
                    <div key={capability.capability} className="rounded-xl border border-slate-800 bg-slate-900/50 p-5 flex flex-col">
                      <div className="flex items-start gap-2 mb-4">
                        <div className={`flex h-8 w-8 items-center justify-center rounded-lg text-slate-900 ${capability.status === 'trained' ? 'bg-emerald-500' : 'bg-slate-800'}`}>
                          {capability.capability === 'suitability' ? (
                            <Cpu size={16} />
                          ) : capability.capability === 'ranking' ? (
                            <BarChart3 size={16} />
                          ) : (
                            <Layers size={16} />
                          )}
                        </div>
                        <span className={`text-xs font-semibold text-slate-200 ${status.tone === 'success' ? 'text-emerald-400' : 'text-slate-400'}`}>
                          {status.label}
                        </span>
                        {capability.deployed ? (
                          <span className="text-xs text-slate-500">Deployed</span>
                        ) : (
                          <span className="text-xs text-slate-500">Not deployed</span>
                        )}
                      </div>
                      <h3 className="mt-2 text-sm font-semibold text-slate-100">{capability.name}</h3>
                      <p className="mt-1 text-xs text-slate-400 leading-tight">{capability.algorithm}</p>

                      <div className="mt-4">
                        <div className="text-[10px] font-semibold text-slate-400 uppercase mb-1">Dataset</div>
                        <div className="text-sm text-slate-200 space-y-1">
                          <div className="flex justify-between">
                            <span className="text-slate-500">Reviewed pairs</span>
                            <span>{capability.dataset.reviewed_pairs}</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-500">Job groups</span>
                            <span>{capability.dataset.job_groups}</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-500">Relevance levels</span>
                            <span>{capability.dataset.relevance_levels}</span>
                          </div>
                        </div>
                      </div>

                      <div className="mt-4 flex-1">
                        <div className="text-[10px] font-semibold text-slate-400 uppercase mb-1">Metrics</div>
                        <div className="space-y-1 text-sm text-slate-200">
                          {metricKeys.map((key) => {
                            const label = key
                              .split('_')
                              .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
                              .join(' ')
                            return (
                              <div key={key} className="flex justify-between text-xs text-slate-300">
                                <span>{label}</span>
                                <span>{formatPercent(capability.metrics[key as keyof typeof capability.metrics])}</span>
                              </div>
                            )
                          })}
                        </div>
                      </div>

                      <div className="mt-4">
                        <div className="text-[10px] font-semibold text-slate-400 uppercase mb-1">Notes</div>
                        <ul className="text-xs text-slate-400 space-y-1">
                          {capability.notes.map((note, idx) => (
                            <li key={idx}>{note}</li>
                          ))}
                        </ul>
                      </div>
                    </div>
                  )
                )}
              </div>
            )}
          </section>
        </div>
      </main>
    </ApplicationShell>
  )
}