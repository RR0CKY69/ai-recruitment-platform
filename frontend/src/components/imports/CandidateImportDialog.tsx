import { useMemo, useRef, useState } from 'react'
import { Download, FileSpreadsheet, Upload } from 'lucide-react'
import {
  downloadCandidateTemplate,
  executeCandidateImport,
  previewCandidateImport,
  type CandidateImportResult,
  type CandidateImportPreview,
} from '../../features/imports/api'
import { getApiErrorMessage } from '../../lib/apiErrors'
import ModalDialog from '../shared/ModalDialog'
import StyledSelect from '../shared/StyledSelect'

const MAX_CSV_SIZE = 10 * 1024 * 1024
const FIELD_LABELS: Record<string, string> = {
  full_name: 'Full name *',
  email: 'Email *',
  summary: 'Summary *',
  current_title: 'Current title',
  experience_years: 'Experience years',
  location: 'Location',
  skills: 'Skills',
  linkedin_url: 'LinkedIn URL',
}

function headerGuess(headers: string[], field: string) {
  const aliases: Record<string, string[]> = {
    full_name: ['full_name', 'name', 'candidate_name'],
    email: ['email', 'email_address'],
    summary: ['summary', 'professional_summary', 'profile_summary'],
    current_title: ['current_title', 'title'],
    experience_years: ['experience_years', 'experience', 'years_of_experience'],
    location: ['location', 'city'],
    skills: ['skills', 'technical_skills'],
    linkedin_url: ['linkedin_url', 'linkedin', 'profile_url'],
  }
  const normalise = (value: string) => value.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')
  return headers.find(header => (aliases[field] ?? []).includes(normalise(header))) ?? ''
}

function readHeaders(file: File): Promise<string[]> {
  return file.text().then(text => {
    const firstLine = text.replace(/^\uFEFF/, '').split(/\r?\n/, 1)[0] ?? ''
    return firstLine.split(',').map(header => header.trim().replace(/^"|"$/g, '')).filter(Boolean)
  })
}

export default function CandidateImportDialog({
  open,
  workspaceId,
  jobId,
  title = 'Import candidates',
  onClose,
  onComplete,
}: {
  open: boolean
  workspaceId: string
  jobId?: string
  title?: string
  onClose: () => void
  onComplete: () => void
}) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [headers, setHeaders] = useState<string[]>([])
  const [mapping, setMapping] = useState<Record<string, string>>({})
  const [preview, setPreview] = useState<CandidateImportPreview | null>(null)
  const [step, setStep] = useState<'upload' | 'mapping' | 'preview' | 'result'>('upload')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<CandidateImportResult | null>(null)

  const reset = () => {
    setFile(null); setHeaders([]); setMapping({}); setPreview(null); setStep('upload'); setLoading(false); setError(null); setResult(null)
    if (inputRef.current) inputRef.current.value = ''
  }
  const close = () => { if (!loading) { reset(); onClose() } }
  const choose = async (next?: File) => {
    setError(null); setPreview(null); setResult(null)
    if (!next) return
    const ext = next.name.split('.').pop()?.toLowerCase()
    if (ext !== 'csv') { setError('Choose a CSV file.'); return }
    if (next.size === 0) { setError('The selected CSV is empty.'); return }
    if (next.size > MAX_CSV_SIZE) { setError('CSV files must be 10 MB or smaller.'); return }
    setFile(next)
    const nextHeaders = await readHeaders(next)
    setHeaders(nextHeaders)
    const guessed = Object.fromEntries(Object.keys(FIELD_LABELS).map(field => [field, headerGuess(nextHeaders, field)]).filter(([, value]) => value))
    setMapping(guessed)
    setLoading(true)
    try {
      setPreview(await previewCandidateImport(workspaceId, next, guessed, jobId))
      setStep('preview')
    } catch (previewError) {
      setStep('mapping')
      setError(getApiErrorMessage(previewError, 'Map the required CSV columns before previewing.'))
    } finally {
      setLoading(false)
    }
  }
  const updateMapping = (field: string, value: string) => setMapping(current => ({ ...current, [field]: value }))
  const runPreview = async () => {
    if (!file) return
    setLoading(true); setError(null)
    try {
      setPreview(await previewCandidateImport(workspaceId, file, mapping, jobId))
      setStep('preview')
    } catch (previewError) {
      setError(getApiErrorMessage(previewError, 'The CSV could not be validated.'))
    } finally { setLoading(false) }
  }
  const execute = async () => {
    if (!file) return
    setLoading(true); setError(null)
    try {
      const imported = await executeCandidateImport(workspaceId, file, mapping, jobId)
      setResult(imported)
      setStep('result')
      onComplete()
    } catch (executeError) {
      setError(getApiErrorMessage(executeError, 'The import could not be completed.'))
    } finally { setLoading(false) }
  }
  const invalidCount = preview?.summary.invalid_rows ?? 0
  const validCount = preview?.summary.valid_rows ?? 0
  const requiredMapped = useMemo(() => ['full_name', 'email', 'summary'].every(field => !!mapping[field]), [mapping])

  return (
    <ModalDialog open={open} title={title} description={jobId ? 'New candidates will be created in this workspace and assigned to this job. Existing profiles are never overwritten.' : 'Create new workspace profiles without changing existing candidates.'} onClose={close}>
      <div className="space-y-4">
        <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400"><span className={step === 'upload' ? 'font-semibold text-indigo-200' : ''}>1 Upload</span><span>→</span><span className={step === 'mapping' ? 'font-semibold text-indigo-200' : ''}>2 Map</span><span>→</span><span className={step === 'preview' ? 'font-semibold text-indigo-200' : ''}>3 Review</span><span>→</span><span className={step === 'result' ? 'font-semibold text-indigo-200' : ''}>4 Results</span></div>
        <button type="button" className="button-secondary inline-flex items-center gap-2 text-xs" onClick={async () => { const blob = await downloadCandidateTemplate(); const url = URL.createObjectURL(blob); const anchor = document.createElement('a'); anchor.href = url; anchor.download = 'apex-recruit-candidates-template.csv'; anchor.click(); URL.revokeObjectURL(url) }}><Download size={14} /> Download CSV template</button>
        <label className="flex min-h-28 cursor-pointer flex-col items-center justify-center gap-2 rounded-2xl border border-dashed border-slate-600 bg-slate-900/50 px-4 py-5 text-center hover:border-indigo-400/70">
          <Upload size={22} className="text-indigo-300" aria-hidden="true" />
          <span className="font-medium text-slate-100">{file ? 'Replace CSV file' : 'Choose CSV file'}</span>
          <span className="text-xs text-slate-400">UTF-8 or Windows-1252 · maximum 2,000 rows / 10 MB</span>
          <input ref={inputRef} className="sr-only" type="file" accept=".csv,text/csv" aria-label="Choose candidate CSV" onChange={event => void choose(event.target.files?.[0])} />
        </label>
        {file && <p className="flex items-center gap-2 break-all text-sm text-slate-300"><FileSpreadsheet size={16} className="shrink-0 text-cyan-300" />{file.name}</p>}
        {step === 'mapping' && (
          <div className="grid gap-3 sm:grid-cols-2">
            {Object.entries(FIELD_LABELS).map(([field, label]) => <label className="form-field" key={field}><span>{label}</span><StyledSelect aria-label={`Map ${label.replace(' *', '')}`} value={mapping[field] ?? ''} placeholder="Not mapped" options={[{ value: '', label: 'Not mapped' }, ...headers.map(header => ({ value: header, label: header }))]} onValueChange={value => updateMapping(field, value)} /></label>)}
            <button type="button" className="button-primary sm:col-span-2" disabled={!requiredMapped || loading} onClick={() => void runPreview()}>{loading ? 'Validating…' : 'Preview import'}</button>
          </div>
        )}
        {preview && step === 'preview' && (
          <>
            <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4"><Summary label="Rows" value={preview.summary.total_rows} /><Summary label="Valid" value={validCount} tone="success" /><Summary label="Invalid" value={invalidCount} tone="warning" /><Summary label={jobId ? 'New assignments' : 'New candidates'} value={jobId ? preview.summary.new_assignments : preview.summary.new_candidates} /></div>
            <div className="max-h-64 overflow-auto rounded-xl border border-slate-700"><table className="table-shell min-w-full text-xs"><thead><tr><th>Row</th><th>Name</th><th>Email</th><th>Result</th></tr></thead><tbody>{preview.rows.slice(0, 20).map(row => <tr key={row.row_number}><td>{row.row_number}</td><td>{row.full_name || '—'}</td><td>{row.email || '—'}</td><td className={row.errors.length ? 'text-rose-300' : 'text-emerald-300'}>{row.errors.length ? row.errors.join(' ') : row.already_assigned ? 'Already assigned' : row.existing_candidate_id ? 'Existing profile' : 'Ready'}</td></tr>)}</tbody></table></div>
            {invalidCount > 0 && <p className="text-xs text-amber-200">Invalid rows will be skipped. Valid rows can still be imported.</p>}
            <div className="form-actions"><button type="button" className="button-ghost" onClick={() => setStep('mapping')}>Back to mapping</button><button type="button" className="button-primary" disabled={loading || validCount === 0} onClick={() => void execute()}>{loading ? 'Importing…' : 'Confirm import'}</button></div>
          </>
        )}
        {step === 'result' && result && (
          <>
            <div className={`rounded-xl border p-4 text-sm ${result.rows.some(row => row.status === 'rejected') ? 'border-amber-400/25 bg-amber-400/5 text-amber-100' : 'border-emerald-400/25 bg-emerald-400/5 text-emerald-200'}`}>
              {result.rows.some(row => row.status === 'rejected') ? 'Import completed with rejected rows.' : 'Import completed successfully.'}
              <span className="mt-1 block text-xs text-slate-300">
                Created {result.summary.created_candidates ?? 0} candidate(s), reused {result.summary.existing_candidates ?? 0} existing profile(s), and created {result.summary.new_assignments ?? 0} assignment(s).
              </span>
            </div>
            <div className="max-h-72 overflow-auto rounded-xl border border-slate-700">
              <table className="table-shell min-w-full text-xs">
                <thead><tr><th>Row</th><th>Outcome</th><th>Details</th></tr></thead>
                <tbody>
                  {result.rows.map(row => {
                    const rejected = row.status === 'rejected'
                    const outcome = rejected
                      ? 'Rejected'
                      : row.status === 'created'
                        ? 'Candidate created'
                        : row.status === 'existing'
                          ? 'Existing candidate reused'
                          : row.status === 'already_assigned'
                            ? 'Already assigned'
                            : 'Job assignment created'
                    return (
                      <tr key={row.row_number}>
                        <td>{row.row_number}</td>
                        <td className={rejected ? 'text-rose-300' : 'text-emerald-300'}>{outcome}</td>
                        <td className={rejected ? 'text-rose-200' : 'text-slate-300'}>
                          {rejected ? row.errors?.join(' ') || 'Row failed validation.' : row.candidate_id ? `Candidate ${row.candidate_id}` : 'Completed'}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </>
        )}
        {error && <p role="alert" className="text-sm text-red-300">{error}</p>}
        {step === 'upload' && file && !loading && !preview && <p className="text-xs text-slate-400">The file could not be previewed automatically. Continue to column mapping.</p>}
      </div>
    </ModalDialog>
  )
}

function Summary({ label, value, tone = '' }: { label: string; value: number; tone?: string }) {
  return <div className={`rounded-xl border border-slate-700 bg-slate-900/50 p-3 ${tone === 'success' ? 'text-emerald-300' : tone === 'warning' ? 'text-amber-200' : 'text-slate-200'}`}><strong className="block text-lg">{value}</strong><span className="text-slate-400">{label}</span></div>
}
