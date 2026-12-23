import axios from 'axios'
import { useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useAuth } from '../features/auth/AuthContext'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ArrowDown, ArrowUp, BarChart3, Bookmark, Check, ChevronRight, CircleHelp,
  Clock3, LoaderCircle, MapPin, Plus, Search, Target, Users, X,
} from 'lucide-react'
import { fetchCandidate, fetchJobs } from '../features/dashboard/api'
import type { CandidateDetail } from '../features/dashboard/api'
import { fetchMatching, runMatching } from '../features/matching/api'
import type { MatchResult } from '../features/matching/api'
import AIMatchingCenter from '../features/matching/AIMatchingCenter'
import { apiClient } from '../services/apiClient'
import ApplicationShell from '../components/layout/ApplicationShell'
import StyledSelect from '../components/shared/StyledSelect'
import { StatusBadge, EmptyState, ErrorState, SkillChips } from '../components/shared/Primitives'

interface ShortlistRecord {
  candidate_id: string
}

const EMPTY_MATCH_RESULTS: MatchResult[] = []

function getErrorMessage(error: unknown, fallback: string) {
  if (axios.isAxiosError(error)) {
    const detail: unknown = error.response?.data?.detail
    if (typeof detail === 'string') return detail
    if (error.response) return `${fallback} (HTTP ${error.response.status}).`
  }
  return fallback
}

function formatScore(value: number | null) {
  return value == null || !Number.isFinite(value) ? '—' : `${Math.round(value * 100)}%`
}

function initials(name: string) {
  return name
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map(part => part[0]?.toUpperCase() ?? '')
    .join('')
}

function compatibilityTone(value: string | null) {
  const normalized = value?.toLowerCase() ?? ''
  if (normalized.includes('below') || normalized.includes('mismatch') || normalized.includes('not')) return 'warning'
  if (normalized.includes('exact') || normalized.includes('meets') || normalized.includes('compatible')) return 'success'
  return 'neutral'
}

export default function MatchingPage() {
  const { selectedWorkspace } = useAuth()
  const wsId = selectedWorkspace?.workspace_id
  return <MatchingWorkspace key={wsId ?? 'no-workspace'} wsId={wsId} />
}

function MatchingWorkspace({ wsId }: { wsId: string | undefined }) {
  const qc = useQueryClient()
  const [searchParams, setSearchParams] = useSearchParams()
  const jobId = searchParams.get('job') ?? ''
  const [selectedCandidateId, setSelectedCandidateId] = useState<string | null>(null)
  const [detailsClosed, setDetailsClosed] = useState(false)
  const [sortDescending, setSortDescending] = useState(true)
  const [feedback, setFeedback] = useState<{ candidateId: string; message: string; error: boolean } | null>(null)
  const [runError, setRunError] = useState<string | null>(null)
  const [prevJobId, setPrevJobId] = useState(jobId)

  // URL-driven job changes (Back/Forward or external navigation) reset only the
  // job-specific UI state. Workspace-scoped queries are re-keyed naturally and
  // are never invalidated here.
  if (jobId !== prevJobId) {
    setPrevJobId(jobId)
    setSelectedCandidateId(null)
    setDetailsClosed(false)
    setFeedback(null)
    setRunError(null)
  }

  const jobsQuery = useQuery({
    queryKey: ['jobs', wsId],
    queryFn: () => fetchJobs(wsId!),
    enabled: !!wsId,
  })
  const jobs = jobsQuery.data ?? []

  const { data: results, isLoading, isError: matchingQueryIsError, error: matchingQueryError } = useQuery({
    queryKey: ['matching', wsId, jobId],
    queryFn: () => fetchMatching(wsId!, jobId),
    enabled: !!wsId && !!jobId,
  })

  const shortlistsQuery = useQuery({
    queryKey: ['shortlists', wsId, jobId],
    queryFn: async () => (await apiClient.get<ShortlistRecord[]>('/shortlists', {
      params: { workspace_id: wsId, job_id: jobId },
    })).data,
    enabled: !!wsId && !!jobId,
  })

  const selectedJob = jobs.find(job => job.job_id === jobId)
  const list = results ?? EMPTY_MATCH_RESULTS
  const shortlistedIds = new Set((shortlistsQuery.data ?? []).map(item => item.candidate_id))
  const assignedCount = selectedJob?.candidate_count ?? 0
  const scoredCount = list.length
  const shortlistedCount = shortlistedIds.size
  const canRun = !!wsId && !!jobId && assignedCount > 0

  const sortedResults = useMemo(
    () => [...list].sort((a, b) => ((b.tfidf_similarity ?? -1) - (a.tfidf_similarity ?? -1)) * (sortDescending ? 1 : -1)),
    [list, sortDescending],
  )

  const selectedCandidate = detailsClosed
    ? null
    : sortedResults.find(result => result.candidate_id === selectedCandidateId) ?? sortedResults[0] ?? null
  const activeCandidateId = selectedCandidate?.candidate_id ?? null

  const candidateQuery = useQuery({
    queryKey: ['candidate', wsId, activeCandidateId],
    queryFn: () => fetchCandidate(wsId!, activeCandidateId!),
    enabled: !!wsId && !!activeCandidateId,
  })

  const runMatchingMutation = useMutation({
    mutationFn: () => runMatching(wsId!, jobId),
    onMutate: () => {
      setRunError(null)
      setFeedback(null)
    },
    onSuccess: data => {
      qc.setQueryData(['matching', wsId, jobId], data)
      qc.invalidateQueries({ queryKey: ['shortlists', wsId, jobId] })
      setFeedback({ candidateId: '', message: `Matching complete — ${data.length} candidate(s) scored.`, error: false })
    },
    onError: error => {
      const detail: unknown = error && typeof error === 'object' && 'response' in error
        ? (error as { response?: { data?: { detail?: unknown } } }).response?.data?.detail
        : undefined
      setRunError(typeof detail === 'string' ? detail : 'Matching could not be completed.')
    },
  })

  const shortlist = useMutation({
    mutationFn: (variables: { workspaceId: string; jobId: string; candidateId: string }) =>
      apiClient.post('/shortlists', {
        workspace_id: variables.workspaceId,
        job_id: variables.jobId,
        candidate_id: variables.candidateId,
      }),
    onSuccess: (response, variables) => {
      setFeedback({
        candidateId: variables.candidateId,
        message: response.status === 200 ? 'This candidate is already shortlisted for this job.' : 'Candidate added to the shortlist.',
        error: false,
      })
      qc.invalidateQueries({ queryKey: ['shortlists', variables.workspaceId, variables.jobId] })
      qc.invalidateQueries({ queryKey: ['shortlists', variables.workspaceId] })
    },
    onError: (error, variables) => setFeedback({
      candidateId: variables.candidateId,
      message: getErrorMessage(error, 'Could not add candidate to shortlist.'),
      error: true,
    }),
  })

  const removeFromShortlist = useMutation({
    mutationFn: (variables: { workspaceId: string; jobId: string; candidateId: string }) =>
      apiClient.delete('/shortlists', {
        params: { workspace_id: variables.workspaceId, job_id: variables.jobId, candidate_id: variables.candidateId },
      }),
    onSuccess: (_, variables) => {
      setFeedback({ candidateId: variables.candidateId, message: 'Removed from shortlist.', error: false })
      qc.invalidateQueries({ queryKey: ['shortlists', variables.workspaceId, variables.jobId] })
      qc.invalidateQueries({ queryKey: ['shortlists', variables.workspaceId] })
    },
    onError: (error, variables) => setFeedback({
      candidateId: variables.candidateId,
      message: getErrorMessage(error, 'Could not remove candidate from shortlist.'),
      error: true,
    }),
  })

  const workflowStep = shortlistedCount > 0 ? 4 : scoredCount > 0 ? 3 : jobId ? 2 : 1
  const handleJobChange = (value: string) => {
    const next = new URLSearchParams(searchParams)
    if (value) next.set('job', value)
    else next.delete('job')
    setSearchParams(next, { replace: !value })
    setSelectedCandidateId(null)
    setDetailsClosed(false)
    setFeedback(null)
    setRunError(null)
  }
  const selectCandidate = (result: MatchResult) => {
    setSelectedCandidateId(result.candidate_id)
    setDetailsClosed(false)
  }

  return (
    <ApplicationShell>
      <main className="matching-page-main">
        <div className="matching-page-shell">
          <header className="matching-page-header">
            <p className="matching-eyebrow">Recruitment</p>
            <h1 className="page-title">Recruitment matching</h1>
            <p className="matching-page-description">Analyze assigned candidates against job requirements and identify profiles worth reviewing.</p>
            <span className="matching-tech-label"><Target size={13} aria-hidden="true" /> Powered by TF-IDF + Cosine Similarity</span>
          </header>

          <section className="matching-job-panel" aria-label="Job selection">
            <div className="matching-job-field">
              <label htmlFor="matching-job-select">Job to analyze</label>
              <StyledSelect
                id="matching-job-select"
                aria-label="Job"
                value={jobId}
                placeholder="Choose a job to analyze"
                options={jobs.map(job => ({ value: job.job_id, label: job.title }))}
                disabled={!wsId}
                onValueChange={handleJobChange}
              />
            </div>
            {selectedJob ? (
              <>
                <div className="matching-job-facts">
                  <div className="matching-job-fact-title">
                    <span className="matching-job-title">{selectedJob.title}</span>
                    <StatusBadge label={selectedJob.status} tone="success" />
                  </div>
                  <div className="matching-job-fact-row">
                    <span><MapPin size={14} aria-hidden="true" />{selectedJob.location || 'Location not specified'}</span>
                    {selectedJob.employment_type && <span>{selectedJob.employment_type}</span>}
                    <span><Users size={14} aria-hidden="true" />{assignedCount} assigned candidate{assignedCount !== 1 ? 's' : ''}</span>
                  </div>
                </div>
                {selectedJob.required_skills.length > 0 && (
                  <div className="matching-job-skills">
                    <span>Required skills</span>
                    <SkillChips skills={selectedJob.required_skills} label="Required skills" />
                  </div>
                )}
              </>
            ) : jobId && jobsQuery.isLoading ? (
              <p className="matching-job-placeholder" role="status">Loading job details…</p>
            ) : jobId && jobsQuery.isError ? (
              <p className="matching-job-placeholder" role="alert">
                Job details could not be loaded. Try again later.
              </p>
            ) : jobId ? (
              <p className="matching-job-placeholder" role="alert">
                This job is not available in the current workspace. Choose another job to analyze.
              </p>
            ) : (
              <p className="matching-job-placeholder">Select a job to review its assigned candidates.</p>
            )}
            <button
              type="button"
              className="matching-primary-button"
              disabled={!canRun || runMatchingMutation.isPending}
              onClick={() => runMatchingMutation.mutate()}
            >
              {runMatchingMutation.isPending ? <LoaderCircle size={16} className="animate-spin" aria-hidden="true" /> : <Search size={16} aria-hidden="true" />}
              {runMatchingMutation.isPending ? 'Running matching' : 'Run matching'}
            </button>
          </section>

          <Workflow step={workflowStep} />

          {!jobId && jobs.length > 0 && (
            <section className="matching-start-state" aria-label="Start matching">
              <Target size={18} aria-hidden="true" />
              <div><h2>Select a job to begin</h2><p>Matching analyzes candidates already assigned to the selected job. Run matching to generate results.</p></div>
            </section>
          )}

          {jobId && selectedJob && (
            <>
              <section className="matching-kpi-grid" aria-label="Job matching overview">
                <KpiCard icon={Users} label="Assigned candidates" value={assignedCount} description="Candidates assigned to this job" />
                <KpiCard icon={BarChart3} label="Scored candidates" value={scoredCount} description="Candidates with match results" />
                <KpiCard icon={Bookmark} label="Shortlisted" value={shortlistedCount} description="Profiles selected for further review" />
              </section>

              <section className="matching-results-section" aria-label="Candidate matching results">
                <div className="matching-results-heading">
                  <div>
                    <h2>Candidate matches</h2>
                    <p>{scoredCount > 0 ? 'Ranked by textual relevance' : 'Run matching to compare assigned candidates'}{scoredCount > 0 && ' · Similarity is not a hiring probability'}</p>
                  </div>
                  {scoredCount > 0 && (
                    <button type="button" className="matching-sort-button" onClick={() => setSortDescending(current => !current)} aria-label={`Sort ${sortDescending ? 'lowest' : 'highest'} similarity first`}>
                      {sortDescending ? <ArrowDown size={14} aria-hidden="true" /> : <ArrowUp size={14} aria-hidden="true" />}
                      {sortDescending ? 'Highest similarity' : 'Lowest similarity'}
                    </button>
                  )}
                </div>

                {isLoading && <div className="matching-inline-state"><LoaderCircle size={18} className="animate-spin" aria-hidden="true" /> Loading matching results</div>}
                {matchingQueryIsError && <ErrorState title="Failed to load matching results." description={getErrorMessage(matchingQueryError, 'The matching service could not be reached.')} />}
                {runError && <ErrorState title={runError} description="Check the job and try again, or contact your administrator if the problem continues." />}
                {!isLoading && !matchingQueryIsError && !runError && scoredCount === 0 && (
                  <EmptyState
                    title={assignedCount > 0 ? 'No stored matching results for this job' : 'No candidates assigned'}
                    description={assignedCount > 0 ? 'Run matching to score candidates assigned to this job.' : 'Assign candidates on the Jobs page, then return here to run matching.'}
                  />
                )}
                {feedback && !runMatchingMutation.isPending && (
                  <p role={feedback.error ? 'alert' : 'status'} className={`matching-feedback ${feedback.error ? 'is-error' : ''}`}>{feedback.message}</p>
                )}
                {scoredCount > 0 && (
                  <div className="matching-results-layout">
                    <div className="matching-table-wrap">
                      <table className="matching-results-table">
                        <thead>
                          <tr>
                            <th>Candidate</th><th>Similarity</th><th>Skill coverage</th><th>Experience</th><th>Location</th><th>Skills</th><th>Action</th>
                          </tr>
                        </thead>
                        <tbody>
                          {sortedResults.map(result => (
                            <CandidateRow
                              key={result.candidate_id}
                              result={result}
                              selected={result.candidate_id === activeCandidateId}
                              shortlisted={shortlistedIds.has(result.candidate_id)}
                              pending={shortlist.isPending || removeFromShortlist.isPending}
                              onSelect={() => selectCandidate(result)}
                              onShortlist={() => {
                                if (!wsId) return
                                const variables = { workspaceId: wsId, jobId, candidateId: result.candidate_id }
                                if (shortlistedIds.has(result.candidate_id)) removeFromShortlist.mutate(variables)
                                else shortlist.mutate(variables)
                              }}
                            />
                          ))}
                        </tbody>
                      </table>
                    </div>
                    {selectedCandidate && <CandidateDetailPanel candidate={selectedCandidate} profile={candidateQuery.data} profileLoading={candidateQuery.isLoading} profileError={candidateQuery.isError} onClose={() => setDetailsClosed(true)} />}
                  </div>
                )}
              </section>
            </>
          )}

          {wsId && (
            <AIMatchingCenter key={`${wsId}:${jobId}`} wsId={wsId} jobId={jobId} job={selectedJob} />
          )}
        </div>
      </main>
    </ApplicationShell>
  )
}

function Workflow({ step }: { step: number }) {
  const labels = ['Select job', 'Analyze candidates', 'Review results', 'Shortlist']
  return (
    <section className="matching-workflow-section" aria-label="Matching workflow">
      <ol className="matching-workflow">
        {labels.map((label, index) => {
          const number = index + 1
          const completed = number < step || (number === 1 && step > 1)
          const active = number === step
          return (
            <li key={label} className={`matching-workflow-item ${completed ? 'is-complete' : ''} ${active ? 'is-active' : ''}`}>
              <span className="matching-workflow-number">{completed ? <Check size={13} aria-hidden="true" /> : number}</span>
              <span>{label}</span>
              {number < labels.length && <ChevronRight size={14} aria-hidden="true" className="matching-workflow-chevron" />}
            </li>
          )
        })}
      </ol>
    </section>
  )
}

function KpiCard({ icon: Icon, label, value, description }: { icon: typeof Users; label: string; value: number; description: string }) {
  return (
    <article className="matching-kpi-card">
      <Icon size={20} aria-hidden="true" className="matching-kpi-icon" />
      <div className="matching-kpi-copy"><strong>{value}</strong><span>{label}</span><small>{description}</small></div>
    </article>
  )
}

function CandidateRow({
  result, selected, shortlisted, pending, onSelect, onShortlist,
}: {
  result: MatchResult
  selected: boolean
  shortlisted: boolean
  pending: boolean
  onSelect: () => void
  onShortlist: () => void
}) {
  const matched = result.explanation?.matched_skills?.length ?? 0
  const related = result.explanation?.related_skills?.length ?? 0
  const missing = result.explanation?.missing_skills?.length ?? 0
  return (
    <tr className={selected ? 'is-selected' : ''}>
      <td>
        <div className="matching-candidate-cell">
          <button type="button" className="matching-candidate-select" onClick={onSelect} aria-label={`Select ${result.candidate_name}`}>
            <span className="matching-avatar">{initials(result.candidate_name)}</span>
            <span className="matching-candidate-name-wrap"><strong>{result.candidate_name}</strong><small>{result.current_title ?? 'Title unavailable'}</small></span>
          </button>
        </div>
      </td>
      <td>
        <div className="matching-similarity"><strong>{formatScore(result.tfidf_similarity)}</strong><span><i style={{ width: formatScore(result.tfidf_similarity) === '—' ? '0%' : formatScore(result.tfidf_similarity) }} /></span></div>
      </td>
      <td className="matching-table-value">{formatScore(result.skill_coverage)}</td>
      <td><StatusBadge label={result.experience_compatibility ?? 'Unavailable'} tone={compatibilityTone(result.experience_compatibility)} /></td>
      <td><StatusBadge label={result.location_compatibility ?? 'Unavailable'} tone={compatibilityTone(result.location_compatibility)} /></td>
      <td><div className="matching-skill-counts"><span className="is-matched">{matched} matched</span>{related > 0 && <span className="is-related">{related} related</span>}<span className={missing ? 'is-missing' : ''}>{missing} missing</span></div></td>
      <td>
        <button type="button" className={`matching-row-action ${shortlisted ? 'is-shortlisted' : ''}`} disabled={pending} onClick={onShortlist}>
          {shortlisted ? <><Check size={13} aria-hidden="true" /> Shortlisted</> : <><Plus size={13} aria-hidden="true" /> Shortlist</>}
        </button>
      </td>
    </tr>
  )
}

function CandidateDetailPanel({ candidate, profile, profileLoading, profileError, onClose }: { candidate: MatchResult; profile?: CandidateDetail; profileLoading: boolean; profileError: boolean; onClose: () => void }) {
  return (
    <aside className="matching-detail-panel" aria-label={`Details for ${candidate.candidate_name}`}>
      <div className="matching-detail-header"><div><h2>{candidate.candidate_name}</h2><p>{candidate.current_title ?? 'Title unavailable'}</p></div><button type="button" className="matching-detail-close" onClick={onClose} aria-label="Close candidate details"><X size={17} aria-hidden="true" /></button></div>
      <CandidateDetailContent candidate={candidate} profile={profile} profileLoading={profileLoading} profileError={profileError} />
    </aside>
  )
}

function CandidateDetailContent({ candidate, profile, profileLoading, profileError }: { candidate: MatchResult; profile?: CandidateDetail; profileLoading: boolean; profileError: boolean }) {
  const [tab, setTab] = useState<'explanation' | 'profile'>('explanation')
  return (
    <div className="matching-detail-content">
      <div className="matching-detail-tabs" role="tablist" aria-label="Candidate details">
        <button type="button" role="tab" aria-selected={tab === 'explanation'} onClick={() => setTab('explanation')}>Match explanation</button>
        <button type="button" role="tab" aria-selected={tab === 'profile'} onClick={() => setTab('profile')}>Profile summary</button>
      </div>
      {tab === 'explanation' ? (
        <>
          <h3>Why this match?</h3>
          <Metric icon={BarChart3} label="TF-IDF similarity" value={formatScore(candidate.tfidf_similarity)} note="Textual overlap between the job description and candidate profile." />
          <Metric icon={Search} label="Skill coverage" value={formatScore(candidate.skill_coverage)} note="Share of required skills found in the profile." />
          <Metric icon={Clock3} label="Experience" value={candidate.experience_compatibility ?? 'Unavailable'} tone={compatibilityTone(candidate.experience_compatibility)} />
          <Metric icon={MapPin} label="Location" value={candidate.location_compatibility ?? 'Unavailable'} tone={compatibilityTone(candidate.location_compatibility)} />
          <SkillExplanation candidate={candidate} />
        </>
      ) : (
        <div className="matching-profile-summary">
          {profileLoading && <p className="matching-detail-muted">Loading profile summary</p>}
          {profileError && <p className="matching-detail-muted">Profile summary is unavailable for this candidate.</p>}
          {!profileLoading && !profileError && profile && (
            <>
              <h3>Profile summary</h3>
              <p>{profile.summary || 'No profile summary is available.'}</p>
              <dl><div><dt>Location</dt><dd>{profile.location || 'Unavailable'}</dd></div><div><dt>Experience</dt><dd>{profile.experience_years == null ? 'Unavailable' : `${profile.experience_years} years`}</dd></div></dl>
              {profile.skills.length > 0 && <SkillChips skills={profile.skills.map(skill => skill.name)} label="Profile skills" />}
            </>
          )}
        </div>
      )}
    </div>
  )
}

function Metric({ icon: Icon, label, value, note, tone = 'neutral' }: { icon: typeof Search; label: string; value: string; note?: string; tone?: string }) {
  return <div className="matching-detail-metric"><span className="matching-detail-metric-icon"><Icon size={15} aria-hidden="true" /></span><span className="matching-detail-metric-label">{label}</span><strong className={`is-${tone}`}>{value}</strong>{note && <small>{note}</small>}</div>
}

function SkillExplanation({ candidate }: { candidate: MatchResult }) {
  const matched = candidate.explanation?.matched_skills ?? []
  const related = candidate.explanation?.related_skills ?? []
  const missing = candidate.explanation?.missing_skills ?? []
  const details = candidate.explanation?.skill_match_details ?? []
  const relatedReason = (skill: string) =>
    details.find(detail => detail.required === skill && detail.status === 'related')?.reason
  return (
    <div className="matching-detail-skill-explanation">
      <div><span>Matched skills</span><div>{matched.length ? matched.map(skill => <span key={skill} className="is-matched">{skill}</span>) : <small>None listed</small>}</div></div>
      {related.length > 0 && (
        <div>
          <span>Related skills (not counted as matched)</span>
          <div>{related.map(skill => <span key={skill} className="is-related" title={relatedReason(skill)}>{skill}</span>)}</div>
        </div>
      )}
      <div><span>Missing skills</span><div>{missing.length ? missing.map(skill => <span key={skill} className="is-missing">{skill}</span>) : <small>None listed</small>}</div></div>
      <p><CircleHelp size={14} aria-hidden="true" /> An unlisted skill is not proof that a candidate lacks it. Related skills are context, not an automatic match.</p>
    </div>
  )
}
