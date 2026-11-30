import { apiClient } from '../../services/apiClient'
import type { JobInput } from '../jobs/api'

export interface JobImportDraft extends Pick<JobInput, 'title' | 'description' | 'required_skills' | 'employment_type' | 'location' | 'minimum_experience_years'> {
  extracted_text: string
  extraction_notes: string[]
}

export interface CandidateImportRow {
  row_number: number
  full_name: string
  email: string
  current_title: string | null
  summary: string
  experience_years: number | null
  location: string | null
  skills: string[]
  linkedin_url: string | null
  errors: string[]
  existing_candidate_id?: string | null
  already_assigned: boolean
}

export interface CandidateImportPreview {
  headers: string[]
  mapping: Record<string, string>
  rows: CandidateImportRow[]
  summary: Record<string, number>
}

export interface CandidateImportResult {
  summary: Record<string, number>
  rows: Array<{ row_number: number; status: string; errors?: string[]; candidate_id?: string | null }>
}

export async function importJobDocument(workspaceId: string, file: File): Promise<JobImportDraft | null> {
  const formData = new FormData()
  formData.append('workspace_id', workspaceId)
  formData.append('file', file)
  const { data } = await apiClient.post<{ parsed_job: JobImportDraft | null }>('/jobs/import/document', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data.parsed_job
}

export async function previewCandidateImport(
  workspaceId: string,
  file: File,
  mapping?: Record<string, string>,
  jobId?: string,
): Promise<CandidateImportPreview> {
  const formData = new FormData()
  formData.append('workspace_id', workspaceId)
  formData.append('file', file)
  if (mapping) formData.append('mapping', JSON.stringify(mapping))
  if (jobId) formData.append('job_id', jobId)
  const { data } = await apiClient.post<CandidateImportPreview>('/candidates/import/preview', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data
}

export async function executeCandidateImport(
  workspaceId: string,
  file: File,
  mapping?: Record<string, string>,
  jobId?: string,
): Promise<CandidateImportResult> {
  const formData = new FormData()
  formData.append('workspace_id', workspaceId)
  formData.append('file', file)
  if (mapping) formData.append('mapping', JSON.stringify(mapping))
  if (jobId) formData.append('job_id', jobId)
  const { data } = await apiClient.post<CandidateImportResult>('/candidates/import/execute', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data
}

export async function downloadCandidateTemplate(): Promise<Blob> {
  const { data } = await apiClient.get<Blob>('/candidates/import/template', { responseType: 'blob' })
  return data
}
