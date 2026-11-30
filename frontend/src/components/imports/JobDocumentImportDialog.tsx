import { useRef, useState } from 'react'
import { FileText, Upload } from 'lucide-react'
import { importJobDocument, type JobImportDraft } from '../../features/imports/api'
import type { JobInput } from '../../features/jobs/api'
import { getApiErrorMessage } from '../../lib/apiErrors'
import ModalDialog from '../shared/ModalDialog'

const MAX_DOCUMENT_SIZE = 10 * 1024 * 1024

function validateDocument(file: File) {
  const extension = file.name.split('.').pop()?.toLowerCase()
  if (!['pdf', 'docx'].includes(extension ?? '')) return 'Choose a PDF or DOCX file.'
  if (file.size === 0) return 'The selected document is empty.'
  if (file.size > MAX_DOCUMENT_SIZE) return 'Documents must be 10 MB or smaller.'
  return null
}

export default function JobDocumentImportDialog({
  open,
  workspaceId,
  onClose,
  onConfirm,
  pending = false,
  submitError,
}: {
  open: boolean
  workspaceId: string
  onClose: () => void
  onConfirm: (input: JobInput) => void
  pending?: boolean
  submitError?: unknown
}) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [draft, setDraft] = useState<JobImportDraft | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const close = () => {
    if (loading || pending) return
    setFile(null)
    setDraft(null)
    setError(null)
    if (inputRef.current) inputRef.current.value = ''
    onClose()
  }

  const choose = async (next?: File) => {
    setError(null)
    setDraft(null)
    if (!next) {
      setFile(null)
      return
    }
    const validationError = validateDocument(next)
    if (validationError) {
      setFile(null)
      setError(validationError)
      return
    }
    setFile(next)
    setLoading(true)
    try {
      setDraft(await importJobDocument(workspaceId, next))
    } catch (importError) {
      setError(getApiErrorMessage(importError, 'The job document could not be extracted.'))
    } finally {
      setLoading(false)
    }
  }

  const setField = <K extends keyof JobImportDraft>(field: K, value: JobImportDraft[K]) =>
    setDraft(current => current ? { ...current, [field]: value } : current)

  return (
    <ModalDialog open={open} title="Import job description" description="Upload a PDF or DOCX. Extracted fields remain editable and no job is created until you confirm." onClose={close}>
      <div className="space-y-4">
        <label className="flex min-h-28 cursor-pointer flex-col items-center justify-center gap-2 rounded-2xl border border-dashed border-slate-600 bg-slate-900/50 px-4 py-5 text-center hover:border-indigo-400/70">
          <Upload size={22} className="text-indigo-300" aria-hidden="true" />
          <span className="font-medium text-slate-100">{file ? 'Replace document' : 'Choose document'}</span>
          <span className="text-xs text-slate-400">PDF or DOCX · maximum 10 MB</span>
          <input ref={inputRef} className="sr-only" type="file" accept=".pdf,.docx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document" aria-label="Choose job document" onChange={event => void choose(event.target.files?.[0])} />
        </label>
        {file && <p className="flex items-center gap-2 break-all text-sm text-slate-300"><FileText size={16} className="shrink-0 text-cyan-300" />{file.name}{loading ? ' · Extracting…' : ''}</p>}
        {error && <p role="alert" className="text-sm text-red-300">{error}</p>}
        {draft && (
          <>
            {draft.extraction_notes.length > 0 && <div className="rounded-xl border border-amber-400/20 bg-amber-400/5 p-3 text-xs text-amber-200"><strong>Review needed:</strong> {draft.extraction_notes.join(' ')}</div>}
            <div className="grid gap-3 sm:grid-cols-2">
              <label className="form-field sm:col-span-2"><span>Job title</span><input className="input-shell" value={draft.title ?? ''} onChange={event => setField('title', event.target.value)} /></label>
              <label className="form-field"><span>Employment type</span><input className="input-shell" value={draft.employment_type ?? ''} onChange={event => setField('employment_type', event.target.value || null)} /></label>
              <label className="form-field"><span>Location</span><input className="input-shell" value={draft.location ?? ''} onChange={event => setField('location', event.target.value || null)} /></label>
              <label className="form-field"><span>Minimum experience</span><input type="number" min="0" className="input-shell" value={draft.minimum_experience_years ?? ''} onChange={event => setField('minimum_experience_years', event.target.value === '' ? null : Number(event.target.value))} /></label>
              <label className="form-field"><span>Required skills</span><input className="input-shell" value={draft.required_skills.join(', ')} onChange={event => setField('required_skills', event.target.value.split(',').map(skill => skill.trim()).filter(Boolean))} /></label>
            </div>
            <label className="form-field"><span>Description</span><textarea required rows={7} className="textarea-shell" value={draft.description ?? ''} onChange={event => setField('description', event.target.value)} /></label>
            <details className="rounded-xl border border-slate-700/70 p-3"><summary className="cursor-pointer text-sm text-slate-300">View extracted text</summary><pre className="mt-3 max-h-44 overflow-auto whitespace-pre-wrap text-xs text-slate-400">{draft.extracted_text || 'No text extracted.'}</pre></details>
          </>
        )}
        <div className="form-actions">
          <button type="button" className="button-ghost" disabled={loading} onClick={close}>Cancel</button>
          <button type="button" className="button-primary" disabled={loading || pending || !draft?.title?.trim() || !draft.description?.trim()} onClick={() => draft && onConfirm({ title: draft.title!.trim(), description: draft.description!.trim(), required_skills: draft.required_skills, employment_type: draft.employment_type?.trim() || null, location: draft.location?.trim() || null, minimum_experience_years: draft.minimum_experience_years, status: 'OPEN' })}>{loading ? 'Extracting…' : pending ? 'Creating…' : 'Review and create job'}</button>
        </div>
        {!!submitError && <p role="alert" className="text-sm text-red-300">{getApiErrorMessage(submitError, 'Unable to create the imported job.')}</p>}
      </div>
    </ModalDialog>
  )
}
