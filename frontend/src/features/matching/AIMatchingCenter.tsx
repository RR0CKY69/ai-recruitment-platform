import axios from 'axios'
import { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Brain, BarChart3, Clock, Layers, ListOrdered, Scale, ShieldAlert, Users } from 'lucide-react'
import {
  fetchCapabilities,
  fetchRankingReadiness,
  fetchSemanticStatus,
  compareSemantic,
  fetchSegmentation,
  fetchTimeToHireAnalytics,
  predictSuitability,
  rankCandidates,
} from './aiApi'
import SuitabilityPanel from './SuitabilityPanel'
import ModelCardPanel from './ModelCardPanel'
import DatasetTrainingPanel from './DatasetTrainingPanel'
import RankingPanel from './RankingPanel'
import SegmentationPanel from './SegmentationPanel'
import SemanticPanel from './SemanticPanel'
import TimeToHirePanel from './TimeToHirePanel'
import type {
  CapabilityState,
  RankingReadiness,
} from './aiApi'

const STATE_LABELS: Record<CapabilityState, { label: string; tone: string }> = {
  available: { label: 'Available', tone: 'success' },
  experimental: { label: 'Experimental', tone: 'info' },
  not_trained: { label: 'Not trained', tone: 'warning' },
  blocked_insufficient_data: { label: 'Blocked: insufficient data', tone: 'warning' },
  unavailable_dependency: { label: 'Unavailable: dependency missing', tone: 'neutral' },
  unavailable_model: { label: 'Unavailable: model not provisioned', tone: 'neutral' },
  unavailable_integrity: { label: 'Unavailable: artifact integrity', tone: 'neutral' },
  trainable: { label: 'Trainable', tone: 'info' },
}

const ICONS: Record<string, typeof Brain> = {
  suitability: Scale,
  ranking: ListOrdered,
  segmentation: Layers,
  semantic_matching: Brain,
  time_to_hire: Clock,
}

function detailMessage(error: unknown, fallback: string) {
  if (axios.isAxiosError(error)) {
    const detail: unknown = error.response?.data?.detail
    if (typeof detail === 'string') return detail
    if (detail && typeof detail === 'object' && 'reason' in detail) {
      const reason = (detail as { reason?: unknown }).reason
      if (typeof reason === 'string') return reason
    }
  }
  return fallback
}

export default function AIMatchingCenter({ wsId, jobId }: { wsId: string; jobId: string }) {
  const queryClient = useQueryClient()
  const catalogQuery = useQuery({
    queryKey: ['ai-capabilities', wsId],
    queryFn: () => fetchCapabilities(wsId),
    enabled: !!wsId,
  })
  const rankingReadinessQuery = useQuery({
    queryKey: ['ai-ranking-readiness', wsId],
    queryFn: () => fetchRankingReadiness(wsId),
    enabled: !!wsId,
  })
  const semanticStatusQuery = useQuery({
    queryKey: ['ai-semantic-status', wsId],
    queryFn: () => fetchSemanticStatus(wsId),
    enabled: !!wsId,
  })
  const timeToHireQuery = useQuery({
    queryKey: ['ai-time-to-hire-analytics', wsId],
    queryFn: () => fetchTimeToHireAnalytics(wsId),
    enabled: !!wsId,
  })

  const suitability = useMutation({
    mutationFn: () => predictSuitability(wsId, jobId),
    onSuccess: () => ranking.reset(),
  })
  const ranking = useMutation({
    mutationFn: () => rankCandidates(wsId, jobId),
  })
  const segmentation = useMutation({
    mutationFn: () => fetchSegmentation(wsId),
  })
  const semanticComparison = useMutation({
    mutationFn: () => compareSemantic(wsId, jobId),
  })
  const [semanticRefreshError, setSemanticRefreshError] = useState<string | null>(null)
  const [rankingRefreshError, setRankingRefreshError] = useState<string | null>(null)
  useEffect(() => {
    segmentation.reset()
    semanticComparison.reset()
  }, [wsId, jobId])

  const handleSemanticRefresh = () => {
    setSemanticRefreshError(null)
    void fetchSemanticStatus(wsId, true)
      .then(data => {
        queryClient.setQueryData(['ai-semantic-status', wsId], data)
      })
      .catch(error => {
        setSemanticRefreshError(
          detailMessage(error, 'Could not refresh semantic matching readiness.'),
        )
      })
  }

  const handleRankingRetry = () => {
    setRankingRefreshError(null)
    void rankingReadinessQuery.refetch({ throwOnError: true }).catch(error => {
      setRankingRefreshError(
        detailMessage(error, 'Could not refresh ranking readiness.'),
      )
    })
  }

  const capabilities = catalogQuery.data?.capabilities ?? []
  const suitabilityCapability = capabilities.find(capability => capability.key === 'suitability')
  const suitabilityAvailable = suitabilityCapability?.state === 'experimental'
    || suitabilityCapability?.state === 'available'
  const rankingReadiness = rankingReadinessQuery.data

  return (
    <section className="matching-ai-capabilities" aria-label="AI Matching Capabilities">
      <div className="matching-ai-capabilities-heading">
        <div>
          <p className="matching-ai-eyebrow">AI matching capabilities</p>
          <h2>Additional ML capabilities</h2>
          <p>Decision support for deeper candidate analysis. Human review remains required.</p>
        </div>
        {catalogQuery.data && (
          <span className="matching-ai-baseline">Operational baseline: {catalogQuery.data.baseline.name}</span>
        )}
      </div>
      {!jobId && (
        <p role="status" className="mt-3 text-sm text-amber-200">
          Select a job above to run suitability analysis or heuristic ordering.
        </p>
      )}

      {catalogQuery.isLoading && <p role="status" className="mt-3 text-sm text-slate-300">Loading capability status…</p>}
      {catalogQuery.isError && (
        <p role="alert" className="mt-3 text-sm text-red-300">
          {detailMessage(catalogQuery.error, 'Could not load ML capability status.')}
        </p>
      )}

      {/* Training dataset availability card */}
      {catalogQuery.data?.dataset && (
        <section className="mt-6 rounded-xl border border-slate-800 bg-slate-900/50 p-4" aria-label="Training dataset availability">
          <h2 className="text-sm font-semibold text-slate-100 mb-3">Training Dataset Availability</h2>
          <div className="grid gap-4 md:grid-cols-4">
            <div className="flex items-center gap-2">
              <Users size={16} className="text-slate-400" />
              <span className="text-sm text-slate-200" data-testid="eligible-jobs">{catalogQuery.data.dataset.current.eligible_jobs}</span>
              <span className="text-sm text-slate-400">jobs</span>
            </div>
            <div className="flex items-center gap-2">
              <Layers size={16} className="text-slate-400" />
              <span className="text-sm text-slate-200" data-testid="eligible-pairs">{catalogQuery.data.dataset.current.eligible_pairs}</span>
              <span className="text-sm text-slate-400">reviewed pairs</span>
            </div>
            <div className="flex items-center gap-2">
              <BarChart3 size={16} className="text-slate-400" />
              <span className="text-sm text-slate-200" data-testid="last-training-jobs">{catalogQuery.data.dataset.last_successful_training.jobs_in_training}</span>
              <span className="text-sm text-slate-400">jobs</span>
            </div>
            <div className="flex items-center gap-2">
              <BarChart3 size={16} className="text-slate-400" />
              <span className="text-sm text-slate-200" data-testid="last-training-pairs">{catalogQuery.data.dataset.last_successful_training.rows_fitted}</span>
              <span className="text-sm text-slate-400">pairs</span>
            </div>
          </div>
          <div className="mt-3">
            <button
              type="button"
              className="button-secondary matching-capability-action"
              disabled={catalogQuery.data.dataset.retraining.available === false || ranking.isPending}
              onClick={() => ranking.mutate()}
            >
              {ranking.isPending ? 'Training…' : 'Train model'}
            </button>
            {catalogQuery.data.dataset.retraining.blockers.length > 0 && (
              <p className="mt-1 text-xs text-amber-200">
                {catalogQuery.data.dataset.retraining.blockers.join(', ')}
              </p>
            )}
            {catalogQuery.data.dataset.dataset_changed_since_last_training && (
              <p className="mt-1 text-xs text-indigo-200">
                New eligible data since last training
              </p>
            )}
          </div>
        </section>
      )}

      {capabilities.length > 0 && (
        <div className="matching-capabilities-grid">
          {capabilities.map(capability => {
            const Icon = ICONS[capability.key] ?? Brain
            const state = STATE_LABELS[capability.state] ?? STATE_LABELS.not_trained
            return (
              <article key={capability.key} className="matching-capability-card">
                <div className="matching-capability-heading">
                  <div className="flex items-center gap-2">
                    <Icon size={16} className="text-slate-400" />
                    <h3 className="text-sm font-semibold text-slate-100">{capability.name}</h3>
                  </div>
                  <span className={`status-pill ${state.tone}`}>{state.label}</span>
                </div>
                <p className="matching-capability-purpose">{capability.purpose}</p>
                {capability.key === 'semantic_matching' && semanticStatusQuery.data && (
                  <p className="matching-capability-readiness">
                    {semanticStatusQuery.data.model_weights_available
                      ? semanticStatusQuery.data.evaluated
                        ? 'Model provisioned and evaluated.'
                        : 'Model provisioned; evaluation against human labels is still pending.'
                      : 'Model weights are not provisioned locally; no request will download them.'}
                  </p>
                )}
                {capability.key === 'suitability' && (
                  <>
                    <button
                      className="button-secondary matching-capability-action"
                      disabled={!jobId || suitability.isPending || !suitabilityAvailable}
                      onClick={() => suitability.mutate()}
                      title={!suitabilityAvailable ? 'The registered suitability model is unavailable.' : undefined}
                    >
                      {suitability.isPending ? 'Predicting…' : 'Run suitability check'}
                    </button>
                    {!suitabilityAvailable && (
                      <p className="matching-capability-readiness">
                        Suitability predictions are disabled until a verified experimental model artifact is available.
                      </p>
                    )}
                  </>
                )}
                {capability.key === 'ranking' && (
                  <>
                    <button
                      className="button-secondary matching-capability-action"
                      disabled={!jobId || ranking.isPending || !suitabilityAvailable}
                      onClick={() => ranking.mutate()}
                      title={!suitabilityAvailable ? 'Suitability model is not available for heuristic ordering.' : undefined}
                    >
                      {ranking.isPending ? 'Ranking…' : 'Order by score'}
                    </button>
                    {!suitabilityAvailable && (
                      <p className="matching-capability-readiness">
                        Heuristic ordering is unavailable until the experimental suitability model is available.
                      </p>
                    )}
                  </>
                )}
                {capability.key === 'segmentation' && (
                  <>
                    <button
                      className="button-secondary matching-capability-action"
                      disabled={segmentation.isPending}
                      onClick={() => segmentation.mutate()}
                    >
                      {segmentation.isPending ? 'Clustering…' : 'Cluster workspace'}
                    </button>
                  </>
                )}
                {capability.key === 'semantic_matching' && (
                  <>
                    <button
                      className="button-secondary matching-capability-action"
                      disabled={semanticComparison.isPending}
                      onClick={() => semanticComparison.mutate()}
                    >
                      {semanticComparison.isPending ? 'Comparing…' : 'Compare semantic'}
                    </button>
                  </>
                )}
              </article>
            )
          })}
        </div>
      )}
      {capabilities.length > 0 && !catalogQuery.isLoading && !catalogQuery.isError && (
        <div className="mt-4 text-center">
          <p className="text-sm text-slate-400">
            Select a job to view ML capability results.
          </p>
        </div>
      )}
      {suitabilityCapability && <ModelCardPanel capability={suitabilityCapability} />}
      {suitability.isError && (
        <p role="alert" className="mt-3 text-sm text-red-300">
          {detailMessage(suitability.error, 'Suitability predictions are unavailable.')}
        </p>
      )}
      {suitability.data && <SuitabilityPanel data={suitability.data} />}

      {ranking.isError && (
        <p role="alert" className="mt-3 text-sm text-red-300">
          {detailMessage(ranking.error, 'Ranking is unavailable.')}
        </p>
      )}
      {rankingReadinessQuery.isLoading && (
        <p role="status" className="mt-3 text-sm text-slate-300">Loading ranking readiness…</p>
      )}
      {(ranking.data || rankingReadiness) && (
        <RankingPanel
          data={ranking.data ?? null}
          readiness={rankingReadiness as RankingReadiness | null}
        />
      )}
      {rankingReadinessQuery.isError && !ranking.data && (
        <section className="mt-4 rounded-xl border border-slate-800 p-3" aria-label="Candidate ranking readiness">
          {!rankingReadiness && (
            <h3 className="text-sm font-semibold text-slate-100">
              Heuristic ordering of experimental suitability scores — not a trained ranker
            </h3>
          )}
          <p role="alert" className="mt-2 text-sm text-amber-200">
            Ranking readiness could not be loaded:{' '}
            {detailMessage(rankingReadinessQuery.error, 'the readiness service did not respond')}.
            {' '}Heuristic ordering is not assumed available.
            {rankingReadiness ? ' The readiness details shown above are the last known values and may be out of date.' : ''}
          </p>
          <button
            className="button-secondary mt-3"
            type="button"
            disabled={rankingReadinessQuery.isFetching}
            onClick={handleRankingRetry}
          >
            {rankingReadinessQuery.isFetching ? 'Retrying…' : 'Retry readiness'}
          </button>
          {rankingRefreshError && (
            <p role="alert" className="mt-2 text-sm text-amber-200">
              Ranking readiness refresh failed: {rankingRefreshError}
            </p>
          )}
        </section>
      )}
      {segmentation.isError && (
        <p role="alert" className="mt-3 text-sm text-amber-200">
          {detailMessage(segmentation.error, 'Candidate segmentation is unavailable.')}
        </p>
      )}
      {segmentation.data && <SegmentationPanel data={segmentation.data} />}
      {semanticStatusQuery.isLoading && (
        <p role="status" className="mt-3 text-sm text-slate-300">Loading semantic matching readiness…</p>
      )}
      {semanticStatusQuery.data && (
        <SemanticPanel
          status={semanticStatusQuery.data}
          comparison={semanticComparison.data ?? null}
          pending={semanticComparison.isPending}
          onCompare={() => semanticComparison.mutate()}
          onRefresh={handleSemanticRefresh}
        />
      )}
      {semanticStatusQuery.isError && (
        <section className="mt-4 rounded-xl border border-slate-800 p-3" aria-label="Semantic matching">
          <h3 className="text-sm font-semibold text-slate-100">Semantic matching research signal</h3>
          <p role="alert" className="mt-2 text-sm text-amber-200">
            Semantic matching readiness could not be loaded:{' '}
            {detailMessage(semanticStatusQuery.error, 'the status service did not respond')}.
            {' '}Semantic matching is not assumed available; TF-IDF remains the production matching baseline.
            {semanticStatusQuery.data ? ' The readiness details shown above are the last known values and may be out of date.' : ''}
          </p>
          <button className="button-secondary mt-3" type="button" onClick={handleSemanticRefresh}>
            Retry readiness
          </button>
        </section>
      )}
      {semanticRefreshError && (
        <p role="alert" className="mt-3 text-sm text-amber-200">
          Semantic matching readiness refresh failed: {semanticRefreshError}
        </p>
      )}
      {semanticComparison.isError && (
        <p role="alert" className="mt-3 text-sm text-amber-200">
          Semantic comparison unavailable. {detailMessage(semanticComparison.error, 'Provision the local model and try again.')}
        </p>
      )}
      {timeToHireQuery.isLoading && <p role="status" className="mt-3 text-sm text-slate-300">Loading hiring velocity analytics…</p>}
      {timeToHireQuery.isError && (
        <p role="alert" className="mt-3 text-sm text-amber-200">
          Hiring velocity analytics unavailable. {detailMessage(timeToHireQuery.error, 'No lifecycle history is available.')}
        </p>
      )}
      {timeToHireQuery.data && <TimeToHirePanel data={timeToHireQuery.data} />}
    </section>
  )
}