import { apiClient } from '../../services/apiClient'

export interface ModelExperimentMetric {
  label: string
  value: number | string
  note?: string
}

export interface ModelExperimentAlgorithm {
  name: string
  ndcg_at_5?: number
  precision_at_5?: number
  recall_at_10?: number
  macro_f1?: number
  balanced_accuracy?: number
  evaluation_coverage?: number
  non_discriminative_note?: string
}

export interface ModelExperimentDataset {
  reviewed_pairs?: number
  job_groups?: number
  validation_folds?: number
  evaluation_coverage?: number
  n_clusters?: number
  candidates_analyzed?: number
  silhouette_score?: number
  cluster_distribution?: number[]
  relevance_levels?: number
  fingerprint?: string
}

export interface ModelExperiment {
  capability: 'suitability' | 'ranking' | 'segmentation'
  name: string
  status: string
  lifecycle: string
  deployed: boolean
  algorithm?: string
  model_version?: string | null
  dataset?: ModelExperimentDataset
  metrics?: { macro_f1?: number; balanced_accuracy?: number }
  algorithms?: ModelExperimentAlgorithm[]
  notes?: string[]
  experiment_leader?: string
  leader_is_production_approved?: boolean
}

export interface ModelExperimentsResponse {
  available: boolean
  experiment_id: string | null
  workspace_slug: string
  workspace_name: string
  artifact_availability: string
  experiments: ModelExperiment[]
}

export async function fetchModelExperiments(workspaceId: string): Promise<ModelExperimentsResponse> {
  const { data } = await apiClient.get<ModelExperimentsResponse>('/model-experiments', {
    params: { workspace_id: workspaceId },
  })
  return data
}