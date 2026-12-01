import { beforeEach, expect, test, vi } from 'vitest'
import { render, screen, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router-dom'

vi.mock('../features/auth/AuthContext', () => ({
  useAuth: () => ({
    selectedWorkspace: { workspace_id: 'e0700d5f-6fba-4da1-8e22-be9e47a2d371', name: 'Kinetic Hire', slug: 'kinetic-hire' },
  }),
}))
vi.mock('../components/layout/Sidebar', () => ({ default: () => <aside>Navigation</aside> }))
vi.mock('../features/ml-models/api', () => ({
  fetchModelExperiments: vi.fn(),
}))
vi.mock('recharts', () => ({
  Area: () => null, AreaChart: ({ children }: { children: React.ReactNode }) => children,
  Bar: () => null, BarChart: ({ children }: { children: React.ReactNode }) => children,
  Cell: () => null, Pie: () => null, PieChart: ({ children }: { children: React.ReactNode }) => children,
  ResponsiveContainer: ({ children }: { children: React.ReactNode }) => children,
  Tooltip: () => null, XAxis: () => null, YAxis: () => null,
}))

import { fetchModelExperiments } from '../features/ml-models/api'
import type { ModelExperimentsResponse } from '../features/ml-models/api'
import MLModelsPage from './MLModelsPage'

const experiments: ModelExperimentsResponse = {
  available: true,
  experiment_id: 'kinetic_hire_submission_2026',
  workspace_slug: 'kinetic-hire',
  workspace_name: 'Kinetic Hire',
  artifact_availability: 'metadata-only (binary artifacts remain local)',
  experiments: [
    {
      capability: 'suitability',
      name: 'Suitability Prediction',
      status: 'trained',
      lifecycle: 'experimental',
      deployed: false,
      algorithm: 'RandomForestClassifier',
      model_version: 'suitability-rf__0.1.2-submission-20261130_221914',
      dataset: {
        reviewed_pairs: 70,
        job_groups: 18,
        relevance_levels: 3,
        fingerprint: 'efbc335dd3d7e33a481f4dc624384249d72da059e7c5e77f714f597729b7f430',
      },
      metrics: { macro_f1: 0.8246, balanced_accuracy: 0.8303 },
      notes: [
        'Experimental snapshot; saved to an isolated experimental registry, not the production serving registry.',
        'Not deployed. The production serving model is unchanged.',
      ],
    },
    {
      capability: 'ranking',
      name: 'Candidate Ranking',
      status: 'trained',
      lifecycle: 'experimental',
      deployed: false,
      experiment_leader: 'RandomForestClassifier',
      leader_is_production_approved: false,
      dataset: {
        reviewed_pairs: 70,
        job_groups: 18,
        validation_folds: 5,
        evaluation_coverage: 1.0,
        fingerprint: 'efbc335dd3d7e33a481f4dc624384249d72da059e7c5e77f714f597729b7f430',
      },
      algorithms: [
        {
          name: 'RandomForestClassifier',
          ndcg_at_5: 0.9850,
          precision_at_5: 0.3500,
          recall_at_10: 1.0000,
          macro_f1: 0.8246,
          balanced_accuracy: 0.8303,
          evaluation_coverage: 1.0,
        },
        {
          name: 'HistGradientBoostingClassifier',
          ndcg_at_5: 0.9596,
          precision_at_5: 0.3500,
          recall_at_10: 1.0000,
          macro_f1: 0.7018,
          balanced_accuracy: 0.7059,
          evaluation_coverage: 1.0,
        },
      ],
      notes: [
        'Recall@10 = 1.0 is non-discriminative: every job has at most five candidates, so the top-10 ranking contains the entire candidate pool.',
        'Random Forest is the current experimental leader, not production-approved.',
      ],
    },
    {
      capability: 'segmentation',
      name: 'Candidate Segmentation',
      status: 'fitted',
      lifecycle: 'experimental',
      deployed: false,
      algorithm: 'KMeans',
      model_version: null,
      dataset: {
        n_clusters: 2,
        candidates_analyzed: 69,
        silhouette_score: 0.4834,
        cluster_distribution: [5, 64],
      },
      notes: [
        'KMeans is fitted on demand; there is no persisted production segmentation model (demonstration result only).',
        'Clusters describe profile structure only and must not be used as hiring decisions.',
      ],
    },
  ],
}

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<MemoryRouter><QueryClientProvider client={client}><MLModelsPage /></QueryClientProvider></MemoryRouter>)
}

beforeEach(() => {
  vi.clearAllMocks()
  vi.mocked(fetchModelExperiments).mockResolvedValue(experiments)
})

test('renders all three ML model cards for Kinetic Hire workspace', async () => {
  renderPage()
  expect(await screen.findAllByText('Suitability Prediction')).toHaveLength(1)
  expect(await screen.findAllByText('Candidate Ranking')).toHaveLength(3)
  expect(await screen.findAllByText('Candidate Segmentation')).toHaveLength(1)
})

test('displays suitability model metrics', async () => {
  renderPage()
  expect(await screen.findAllByText(/RandomForestClassifier/)).toHaveLength(2)
  expect(screen.getByText('suitability-rf__0.1.2-submission-20261130_221914')).toBeInTheDocument()
  expect(screen.getAllByText('0.8246').length).toBeGreaterThanOrEqual(1)
  expect(screen.getAllByText('0.8303').length).toBeGreaterThanOrEqual(1)
  expect(screen.getAllByText('70').length).toBeGreaterThanOrEqual(1)
  expect(screen.getAllByText('18').length).toBeGreaterThanOrEqual(1)
})

test('does not display absent suitability metrics as zero', async () => {
  const withoutSuitabilityMetrics = {
    ...experiments,
    experiments: experiments.experiments.map(experiment =>
      experiment.capability === 'suitability' ? { ...experiment, metrics: {} } : experiment,
    ),
  }
  vi.mocked(fetchModelExperiments).mockResolvedValue(withoutSuitabilityMetrics)
  renderPage()

  const modelVersion = await screen.findByText('suitability-rf__0.1.2-submission-20261130_221914')
  const modelCard = modelVersion.closest('article')
  expect(modelCard).not.toBeNull()
  if (!modelCard) throw new Error('Suitability model card was not rendered.')
  expect(within(modelCard).queryByText('Macro F1')).toBeNull()
  expect(within(modelCard).queryByText('Balanced Accuracy')).toBeNull()
})

test('displays ranking model algorithms and metrics', async () => {
  renderPage()
  expect(await screen.findAllByText(/RandomForestClassifier/)).toHaveLength(2)
  expect(screen.getByText('0.9850')).toBeInTheDocument()
  expect(screen.getByText('0.9596')).toBeInTheDocument()
  expect(screen.getByText('0.7018')).toBeInTheDocument()
  expect(screen.getByText('0.7059')).toBeInTheDocument()
  expect(screen.getAllByText('5').length).toBeGreaterThanOrEqual(1)
  expect(screen.getByText('100%')).toBeInTheDocument()
})

test('displays segmentation model metrics', async () => {
  renderPage()
  expect(await screen.findAllByText(/KMeans/)).toHaveLength(3)
  expect(screen.getByText('2')).toBeInTheDocument()
  expect(screen.getByText('69')).toBeInTheDocument()
  expect(screen.getByText('0.4834')).toBeInTheDocument()
  expect(screen.getByText('5 and 64')).toBeInTheDocument()
})

test('shows experimental and not deployed labels', async () => {
  renderPage()
  expect(await screen.findAllByText(/EXPERIMENTAL/)).toHaveLength(3)
  expect(await screen.findAllByText('Not deployed')).toHaveLength(3)
})

test('calls the API with the workspace ID', async () => {
  renderPage()
  await screen.findByText('Suitability Prediction')
  expect(fetchModelExperiments).toHaveBeenCalledWith('e0700d5f-6fba-4da1-8e22-be9e47a2d371')
})