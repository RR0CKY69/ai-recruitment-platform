import { beforeEach, expect, test, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router-dom'

vi.mock('../features/auth/AuthContext', () => ({
  useAuth: () => ({
    selectedWorkspace: { workspace_id: 'workspace-1' },
    user: { full_name: 'Wajahat Ahmad' },
  }),
}))
vi.mock('../components/layout/Sidebar', () => ({ default: () => <aside>Navigation</aside> }))
vi.mock('../features/dashboard/api', () => ({
  fetchDashboardOverview: vi.fn(),
  fetchHealth: vi.fn(),
  fetchMatchScoreDistribution: vi.fn(),
}))
vi.mock('recharts', () => ({
  Area: () => null, AreaChart: ({ children }: { children: React.ReactNode }) => children,
  Bar: () => null, BarChart: ({ children }: { children: React.ReactNode }) => children,
  Cell: () => null, Pie: () => null, PieChart: ({ children }: { children: React.ReactNode }) => children,
  ResponsiveContainer: ({ children }: { children: React.ReactNode }) => children,
  Tooltip: () => null, XAxis: () => null, YAxis: () => null,
}))

import { fetchDashboardOverview, fetchHealth, fetchMatchScoreDistribution } from '../features/dashboard/api'
import type { DashboardOverview } from '../features/dashboard/api'
import DashboardPage from './DashboardPage'

const overview: DashboardOverview = {
  workspace_id: 'workspace-1',
  kpis: { active_jobs: 4, total_candidates: 22, matches: 70, reviewed: 60, pending_review: 10 },
  activity: Array.from({ length: 30 }, (_, index) => ({ date: `2026-11-${String(index + 1).padStart(2, '0')}`, matches: index === 28 ? 4 : 0, reviewed: index === 28 ? 2 : 0 })),
  candidates_per_job: [{ job_id: 'j1', title: 'Machine Learning Engineer', count: 12 }],
  pipeline: [{ stage: 'SOURCED', count: 22 }, { stage: 'REVIEWING', count: 8 }, { stage: 'SHORTLISTED', count: 4 }, { stage: 'REJECTED', count: 1 }, { stage: 'HIRED', count: 2 }],
  recent_jobs: [{ job_id: 'j1', title: 'Machine Learning Engineer', status: 'OPEN', candidate_count: 12, updated_at: '2026-11-26T12:00:00Z' }],
  recent_candidates: [{ candidate_id: 'c1', full_name: 'Amina Raza', current_title: 'Engineer', created_at: '2026-11-26T12:00:00Z' }],
  recent_activity: [{ id: 'a1', action: 'job.created', entity_type: 'job', created_at: '2026-11-26T12:00:00Z' }],
  ai_capabilities: [
    { key: 'suitability', name: 'Suitability Prediction', purpose: 'Estimate whether an assigned candidate suits a job.', method: 'RandomForestClassifier', state: 'experimental', trained: true, evaluated: true, integration: 'job-scoped on-demand predictions', limitations: ['Probabilities are uncalibrated.'] },
    { key: 'ranking', name: 'Candidate Ranking', purpose: 'Order candidates for a job by learned relevance.', method: 'Learning-to-rank contract', state: 'not_trained', trained: false, evaluated: false, integration: 'readiness + evaluation harness only', limitations: [] },
    {
      key: 'time_to_hire',
      name: 'Time-to-Hire Prediction',
      purpose: 'Estimate days from job opening to fill.',
      method: 'RandomForestRegressor (contract only, untrained)',
      state: 'blocked_insufficient_data',
      trained: false,
      evaluated: false,
      integration: 'data contract and readiness assessment only',
      limitations: ['Prediction remains unavailable until sufficient reliable history exists.'],
      details: {
        observed: { jobs_total: 4, jobs_with_open_event: 0, jobs_with_fill_event: 0 },
        blockers: ['no recorded OPENED events: opening timestamps are unavailable'],
        target_definition: 'days from job opening to fill',
        metrics_contract: ['mae', 'rmse', 'r2'],
        analytics_state: 'insufficient_history',
        analytics_metrics: { median_time_to_fill_days: null, filled_jobs_included: 0, open_job_ages: [], stage_duration_distributions: [] },
        analytics_coverage: { jobs_total: 4, coverage_percentage: 0 },
        analytics_blockers: ['No jobs have both recorded OPENED and FILLED events.'],
      },
    },
  ],
}

const scores = {
  experimental_combined_score: { score_scale: '0–100', total_scored_matches: 15, buckets: [{ range: '0–20', count: 2 }, { range: '21–40', count: 4 }] },
  tfidf_similarity: { score_scale: '0–100', total_scored_matches: 0, buckets: [] },
}

function renderDashboard() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<MemoryRouter><QueryClientProvider client={client}><DashboardPage /></QueryClientProvider></MemoryRouter>)
}

beforeEach(() => {
  vi.clearAllMocks()
  vi.mocked(fetchDashboardOverview).mockResolvedValue(overview)
  vi.mocked(fetchMatchScoreDistribution).mockResolvedValue(scores)
  vi.mocked(fetchHealth).mockResolvedValue({ status: 'ok' })
})

test('renders the reference-aligned live dashboard from one overview request', async () => {
  renderDashboard()
  expect(await screen.findByText('Hiring Activity')).toBeInTheDocument()
  expect(screen.getByText('Evaluation Status')).toBeInTheDocument()
  expect(screen.getByText('Candidates per Job')).toBeInTheDocument()
  expect(screen.getByText('Recruitment Pipeline')).toBeInTheDocument()
  expect(screen.getByText('AI Matching Suite')).toBeInTheDocument()
  expect(screen.getByText('Recent Recruitment Activity')).toBeInTheDocument()
  expect(screen.getByText('Machine Learning Engineer')).toBeInTheDocument()
  expect(screen.getByText('Amina Raza')).toBeInTheDocument()
  expect(screen.getByText('API online')).toBeInTheDocument()
  expect(fetchDashboardOverview).toHaveBeenCalledWith('workspace-1')
  expect(fetchMatchScoreDistribution).toHaveBeenCalledWith('workspace-1')
})

test('shows designed empty score and dashboard error states', async () => {
  vi.mocked(fetchDashboardOverview).mockResolvedValueOnce({
    ...overview,
    activity: overview.activity.map(item => ({ ...item, matches: 0, reviewed: 0 })),
    candidates_per_job: [],
    recent_jobs: [],
    recent_candidates: [],
    recent_activity: [],
  })
  vi.mocked(fetchMatchScoreDistribution).mockResolvedValueOnce({
    ...scores,
    experimental_combined_score: { ...scores.experimental_combined_score, total_scored_matches: 0 },
  })
  const view = renderDashboard()
  expect(await screen.findByText('No persisted match scores are available yet.')).toBeInTheDocument()
  expect(screen.getByText('No match or reviewed activity in the last 30 days.')).toBeInTheDocument()

  view.unmount()
  vi.mocked(fetchDashboardOverview).mockRejectedValueOnce(new Error('offline'))
  renderDashboard()
  await waitFor(() => expect(screen.getByText('Unable to load dashboard data')).toBeInTheDocument())
})

test('summarizes the real capability states instead of presenting planned models as available', async () => {
  renderDashboard()
  expect(await screen.findByText('Experimental')).toBeInTheDocument()
  expect(screen.getByText('Not Trained')).toBeInTheDocument()
  expect(screen.getByRole('heading', { name: 'Recruitment Overview' })).toBeInTheDocument()
})

test('does not issue per-job or candidate list requests for the dashboard', async () => {
  renderDashboard()
  await screen.findByText('Hiring Activity')
  expect(fetchDashboardOverview).toHaveBeenCalledTimes(1)
  expect(fetchMatchScoreDistribution).toHaveBeenCalledTimes(1)
})
