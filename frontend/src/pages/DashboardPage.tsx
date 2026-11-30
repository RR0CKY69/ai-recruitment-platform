import { useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Activity, ArrowUpRight, BrainCircuit, BriefcaseBusiness, CalendarDays,
  CircleDashed, ClipboardCheck, Cpu, Layers3, ListFilter,
  Sparkles, Users,
} from 'lucide-react'
import {
  Area, AreaChart, Bar, BarChart, Cell, Pie, PieChart, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from 'recharts'
import { Link } from 'react-router-dom'
import { useAuth } from '../features/auth/AuthContext'
import { ErrorState, LoadingState } from '../components/shared/Primitives'
import ApplicationShell from '../components/layout/ApplicationShell'
import {
  fetchDashboardOverview, fetchHealth, fetchMatchScoreDistribution,
  type DashboardOverview, type MatchScoreMetricDistribution,
} from '../features/dashboard/api'

const tooltipStyle = {
  background: '#111a2b',
  border: '1px solid rgba(148, 163, 184, .22)',
  borderRadius: 10,
  color: '#e2e8f0',
  fontSize: 12,
}

const capabilityIcons = {
  suitability: BrainCircuit,
  ranking: ListFilter,
  segmentation: Layers3,
  semantic_matching: Sparkles,
  time_to_hire: CalendarDays,
} as const

export default function DashboardPage() {
  const { selectedWorkspace } = useAuth()
  const wsId = selectedWorkspace?.workspace_id
  const overviewQ = useQuery({
    queryKey: ['dashboard-overview', wsId],
    queryFn: () => fetchDashboardOverview(wsId!),
    enabled: !!wsId,
    staleTime: 30_000,
  })
  const scoresQ = useQuery({
    queryKey: ['match-score-distribution', wsId],
    queryFn: () => fetchMatchScoreDistribution(wsId!),
    enabled: !!wsId,
    staleTime: 30_000,
  })
  const healthQ = useQuery({ queryKey: ['health'], queryFn: fetchHealth, staleTime: 30_000 })

  if (!wsId) return <div className="p-6 text-slate-200">Select a workspace.</div>
  if (overviewQ.isLoading || scoresQ.isLoading) return <DashboardFrame><LoadingState label="Loading workspace intelligence..." /></DashboardFrame>
  if (overviewQ.isError || scoresQ.isError || !overviewQ.data || !scoresQ.data) {
    return <DashboardFrame><ErrorState title="Unable to load dashboard data" description="Please refresh the page and try again." /></DashboardFrame>
  }

  const overview = overviewQ.data
  const apiOnline = !healthQ.isError && healthQ.data?.status === 'ok'

  return (
    <DashboardFrame>
      <header className="dashboard-topbar">
        <div>
          <p className="dashboard-kicker">Workspace</p>
          <h1 className="dashboard-greeting">Recruitment Overview</h1>
          <p className="dashboard-subtitle">A current view of jobs, candidates, matching, and review activity</p>
        </div>
        <div className="flex items-center gap-2">
          <span className={`dashboard-api-state ${apiOnline ? 'is-online' : 'is-offline'}`}>
            <span className="dashboard-status-dot" />{healthQ.isLoading ? 'Checking API' : apiOnline ? 'API online' : 'API unavailable'}
          </span>
          <span className="dashboard-period"><CalendarDays size={15} /> Last 30 days</span>
        </div>
      </header>

      <section aria-label="Recruitment key performance indicators" className="dashboard-kpi-grid">
        <Kpi label="Active Jobs" detail="Open roles" value={overview.kpis.active_jobs} icon={BriefcaseBusiness} tone="violet" to="/jobs" />
        <Kpi label="Total Candidates" detail="Workspace profiles" value={overview.kpis.total_candidates} icon={Users} tone="blue" to="/candidates" />
        <Kpi label="Matches" detail="Job-candidate pairs" value={overview.kpis.matches} icon={Layers3} tone="green" to="/matching" />
        <Kpi label="Reviewed" detail="Evaluation labels" value={overview.kpis.reviewed} icon={ClipboardCheck} tone="pink" to="/evaluations" />
        <Kpi label="Pending Review" detail="Needs human review" value={overview.kpis.pending_review} icon={CircleDashed} tone="amber" to="/evaluations" />
      </section>

      <section className="dashboard-row dashboard-primary-row">
        <DashboardCard className="dashboard-activity-card" eyebrow="Last 30 days" title="Hiring Activity">
          <ActivityChart activity={overview.activity} />
        </DashboardCard>
        <DashboardCard title="Evaluation Status">
          <EvaluationStatus reviewed={overview.kpis.reviewed} pending={overview.kpis.pending_review} />
        </DashboardCard>
        <DashboardCard title="Candidates per Job" action={{ label: 'View jobs', to: '/jobs' }}>
          <CandidateCoverage jobs={overview.candidates_per_job} />
        </DashboardCard>
      </section>

      <section className="dashboard-row dashboard-secondary-row">
        <DashboardCard title="Match Score Distribution">
          <ScoreDistribution distribution={scoresQ.data.experimental_combined_score} />
        </DashboardCard>
        <DashboardCard title="Recruitment Pipeline" action={{ label: 'View pipeline', to: '/pipeline' }}>
          <PipelineFunnel pipeline={overview.pipeline} />
        </DashboardCard>
        <DashboardCard title="AI Matching Suite" action={{ label: 'View models', to: '/matching' }}>
          <CapabilitySummary capabilities={overview.ai_capabilities} />
        </DashboardCard>
      </section>

      <section className="dashboard-row dashboard-bottom-row">
        <DashboardCard title="Recent Jobs" action={{ label: 'View all', to: '/jobs' }}>
          <RecentJobs jobs={overview.recent_jobs} />
        </DashboardCard>
        <DashboardCard title="Recent Candidates" action={{ label: 'View all', to: '/candidates' }}>
          <RecentCandidates candidates={overview.recent_candidates} />
        </DashboardCard>
        <DashboardCard title="Recent Recruitment Activity">
          <RecentActivity items={overview.recent_activity} />
        </DashboardCard>
      </section>
    </DashboardFrame>
  )
}

function DashboardFrame({ children }: { children: React.ReactNode }) {
  return <ApplicationShell><main className="min-w-0 flex-1 p-4 md:p-6"><div className="page-shell dashboard-canvas">{children}</div></main></ApplicationShell>
}

function DashboardCard({
  title, eyebrow, action, className = '', children,
}: {
  title: string
  eyebrow?: string
  action?: { label: string; to: string }
  className?: string
  children: React.ReactNode
}) {
  return <section className={`dashboard-card ${className}`}>
    <header className="dashboard-card-head">
      <div>
        {eyebrow && <p className="dashboard-card-eyebrow">{eyebrow}</p>}
        <h2>{title}</h2>
      </div>
      {action ? <Link to={action.to} className="dashboard-card-link">{action.label}<ArrowUpRight size={14} /></Link> : <span className="dashboard-card-info" aria-label={`${title} information`}>i</span>}
    </header>
    {children}
  </section>
}

function Kpi({ label, detail, value, icon: Icon, tone, to }: { label: string; detail?: string; value: number; icon: typeof Users; tone: string; to: string }) {
  return <Link to={to} className="dashboard-kpi-card">
    <span className={`dashboard-kpi-icon is-${tone}`}><Icon size={21} /></span>
    <div><p>{label}</p><strong>{value}</strong>{detail && <small>{detail}</small>}</div>
  </Link>
}

function ActivityChart({ activity }: { activity: DashboardOverview['activity'] }) {
  const points = useMemo(() => activity, [activity])
  if (!activity.some(point => point.matches || point.reviewed)) return <Empty label="No match or reviewed activity in the last 30 days." />
  return <div className="dashboard-line-chart">
    <div className="dashboard-chart-legend"><span><i className="legend-violet" />Matches</span><span><i className="legend-blue" />Reviewed</span></div>
    <ResponsiveContainer width="100%" height="100%">
      <AreaChart data={points} margin={{ top: 16, right: 8, left: -22, bottom: 0 }}>
        <defs>
          <linearGradient id="matchFill" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stopColor="#8b5cf6" stopOpacity=".42" /><stop offset="100%" stopColor="#8b5cf6" stopOpacity="0" /></linearGradient>
          <linearGradient id="reviewFill" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stopColor="#38bdf8" stopOpacity=".25" /><stop offset="100%" stopColor="#38bdf8" stopOpacity="0" /></linearGradient>
        </defs>
        <XAxis dataKey="date" tickFormatter={value => formatShortDate(String(value))} interval={4} tickLine={false} axisLine={false} tick={{ fill: '#718096', fontSize: 10 }} />
        <YAxis allowDecimals={false} tickLine={false} axisLine={false} tick={{ fill: '#718096', fontSize: 10 }} />
        <Tooltip contentStyle={tooltipStyle} labelFormatter={value => formatLongDate(String(value))} />
        <Area type="monotone" dataKey="matches" stroke="#9b67ff" fill="url(#matchFill)" strokeWidth={2} />
        <Area type="monotone" dataKey="reviewed" stroke="#35a7ff" fill="url(#reviewFill)" strokeWidth={2} />
      </AreaChart>
    </ResponsiveContainer>
  </div>
}

function EvaluationStatus({ reviewed, pending }: { reviewed: number; pending: number }) {
  const total = reviewed + pending
  if (!total) return <Empty label="No evaluations have been recorded yet." action={<Link className="dashboard-empty-link" to="/evaluations">Open Evaluations <ArrowUpRight size={13} /></Link>} />
  const items = [{ name: 'Reviewed', value: reviewed, color: '#8b5cf6' }, { name: 'Pending', value: pending, color: '#38bdf8' }]
  return <div className="dashboard-donut-layout">
       <div className="dashboard-donut">
       <ResponsiveContainer width="100%" height="100%"><PieChart><Tooltip contentStyle={tooltipStyle} /><Pie data={items} dataKey="value" innerRadius={48} outerRadius={70} startAngle={90} endAngle={-270} paddingAngle={2}>{items.map(item => <Cell key={item.name} fill={item.color} />)}</Pie></PieChart></ResponsiveContainer>
      <div><strong>{total}</strong><span>Total</span></div>
    </div>
    <div className="dashboard-eval-legend">{items.map(item => <p key={item.name}><i style={{ background: item.color }} />{item.name}<strong>{item.value}</strong><span>{Math.round((item.value / total) * 100)}%</span></p>)}</div>
  </div>
}

function CandidateCoverage({ jobs }: { jobs: DashboardOverview['candidates_per_job'] }) {
  if (!jobs.length) return <Empty label="No jobs in this workspace yet." />
  return <div className="dashboard-bar-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={jobs} layout="vertical" margin={{ top: 5, right: 15, left: 10, bottom: 0 }} barCategoryGap={13}><XAxis type="number" allowDecimals={false} tickLine={false} axisLine={false} tick={{ fill: '#718096', fontSize: 10 }} /><YAxis dataKey="title" type="category" width={142} tickLine={false} axisLine={false} tick={{ fill: '#cbd5e1', fontSize: 11 }} /><Tooltip cursor={false} contentStyle={tooltipStyle} /><Bar dataKey="count" fill="#6686ff" radius={[0, 5, 5, 0]} barSize={14} /></BarChart></ResponsiveContainer></div>
}

function ScoreDistribution({ distribution }: { distribution: MatchScoreMetricDistribution }) {
  if (!distribution.total_scored_matches) return <Empty label="No persisted match scores are available yet." />
  return <><p className="dashboard-chart-note">Total scored matches: {distribution.total_scored_matches}</p><div className="dashboard-score-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={distribution.buckets} margin={{ top: 22, right: 4, left: -20, bottom: 0 }}><XAxis dataKey="range" tickLine={false} axisLine={false} tick={{ fill: '#9aa8bd', fontSize: 10 }} /><YAxis allowDecimals={false} tickLine={false} axisLine={false} tick={{ fill: '#718096', fontSize: 10 }} /><Tooltip cursor={{ fill: 'rgba(148,163,184,.05)' }} contentStyle={tooltipStyle} /><Bar dataKey="count" fill="#4e7dff" radius={[5, 5, 0, 0]} barSize={32} /></BarChart></ResponsiveContainer></div></>
}

function PipelineFunnel({ pipeline }: { pipeline: DashboardOverview['pipeline'] }) {
  if (!pipeline.some(item => item.count)) return <Empty label="No assigned candidates are in the pipeline yet." action={<Link className="dashboard-empty-link" to="/pipeline">Open Pipeline <ArrowUpRight size={13} /></Link>} />
  return <div className="dashboard-funnel" aria-label="Recruitment pipeline stages">{pipeline.map((item, index) => <div key={item.stage} className={`dashboard-funnel-row stage-${index}`} title={`${friendlyStage(item.stage)}: ${item.count} candidates`}><span>{friendlyStage(item.stage)}</span><strong>{item.count}</strong></div>)}</div>
}

function CapabilitySummary({ capabilities }: { capabilities: DashboardOverview['ai_capabilities'] }) {
  if (!capabilities.length) return <Empty label="No capability status is available." />
  return <div className="dashboard-capabilities">{capabilities.map(capability => {
    const Icon = capabilityIcons[capability.key as keyof typeof capabilityIcons] ?? Cpu
    const analytics = capability.details?.analytics_metrics
    const coverage = capability.details?.analytics_coverage?.coverage_percentage
    return <Link to="/matching" key={capability.key} className={`dashboard-capability is-${capability.state}`}><Icon size={18} /><span>{capability.name.replace(' Prediction', '').replace(' Candidate', '')}</span><small>{capability.key === 'time_to_hire' && analytics ? `${analytics.median_time_to_fill_days == null ? 'No fill history' : `Median ${analytics.median_time_to_fill_days}d`} · ${coverage ?? 0}% coverage` : statusLabel(capability.state)}</small></Link>
  })}</div>
}

function RecentJobs({ jobs }: { jobs: DashboardOverview['recent_jobs'] }) {
  if (!jobs.length) return <Empty label="No jobs yet." />
  return <div className="dashboard-table">{jobs.map(job => <Link key={job.job_id} to={`/jobs/${job.job_id}`}><span><strong>{job.title}</strong><small>{job.candidate_count} candidates</small></span><b className={`dashboard-job-status is-${job.status.toLowerCase()}`}>{friendlyStage(job.status)}</b></Link>)}</div>
}

function RecentCandidates({ candidates }: { candidates: DashboardOverview['recent_candidates'] }) {
  if (!candidates.length) return <Empty label="No candidates yet." />
  return <div className="dashboard-table">{candidates.map(candidate => <Link key={candidate.candidate_id} to={`/candidates/${candidate.candidate_id}`}><span><strong>{candidate.full_name}</strong><small>{candidate.current_title || 'Title unavailable'}</small></span><time>{formatShortDate(candidate.created_at)}</time></Link>)}</div>
}

function RecentActivity({ items }: { items: DashboardOverview['recent_activity'] }) {
  if (!items.length) return <Empty label="No recorded recruitment activity yet." />
  return <div className="dashboard-activity-list">{items.map(item => <div key={item.id}><span><Activity size={13} /></span><p><strong>{humanAction(item.action)}</strong><small>{formatShortDate(item.created_at)} · {item.entity_type}</small></p></div>)}</div>
}

function Empty({ label, action }: { label: string; action?: React.ReactNode }) { return <div className="dashboard-empty"><p>{label}</p>{action}</div> }
function formatShortDate(value: string) { const date = new Date(value); return Number.isNaN(date.getTime()) ? '—' : new Intl.DateTimeFormat(undefined, { month: 'short', day: 'numeric', timeZone: 'UTC' }).format(date) }
function formatLongDate(value: string) { const date = new Date(value); return Number.isNaN(date.getTime()) ? 'Activity' : new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeZone: 'UTC' }).format(date) }
function friendlyStage(value: string) { return value.toLowerCase().replace(/_/g, ' ').replace(/\b\w/g, letter => letter.toUpperCase()) }
function humanAction(action: string) { return action.replace(/[._]/g, ' ').replace(/\b\w/g, letter => letter.toUpperCase()) }
function statusLabel(state: string) { return friendlyStage(state) }
