import axios from 'axios'

export interface ApiErrorDetail {
  reason?: unknown
  blockers?: unknown
  model_type?: unknown
  capability?: unknown
  job_id?: unknown
  status?: unknown
  [key: string]: unknown
}

function isRecord(value: unknown): value is ApiErrorDetail {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function safeString(value: unknown): string | null {
  if (typeof value === 'string') return value.trim() || null
  if (typeof value === 'number' || typeof value === 'boolean') return String(value)
  return null
}

/**
 * Extract a human-readable message from an API error without ever throwing.
 *
 * A 409 from the training endpoints returns an **object** `detail`
 * (`{ capability, model_type, can_train_now, blockers, reason }`). Rendering
 * that object directly into React children throws
 * "Objects are not valid as a React child" and blanks the page, so every
 * access here is defensive: any shape yields a string.
 */
export function getApiErrorMessage(error: unknown, fallback: string): string {
  try {
    if (!axios.isAxiosError(error)) {
      if (error instanceof Error && error.message) return error.message
      const direct = safeString(error)
      return direct ?? fallback
    }
    const data: unknown = error.response?.data
    const detail: unknown = isRecord(data) ? data.detail : undefined

    const direct = safeString(detail)
    if (direct) return direct

    if (Array.isArray(detail)) {
      const messages = detail
        .map(item => (isRecord(item) ? safeString(item.msg) : null))
        .filter((message): message is string => message !== null)
      if (messages.length) return messages.join(' ')
    }

    if (isRecord(detail)) {
      // Prefer the actionable reason; fall back to the structured blockers.
      const reason = safeString(detail.reason)
      if (reason) return reason
      if (Array.isArray(detail.blockers)) {
        const blockers = detail.blockers
          .map(item => safeString(item))
          .filter((item): item is string => item !== null)
        if (blockers.length) return blockers.join('; ')
      }
      const status = safeString(detail.status)
      if (status) return `Request rejected (${status}).`
    }

    if (error.response) return `${fallback} (HTTP ${error.response.status}).`
    return fallback
  } catch {
    // Never let error rendering itself crash the UI.
    return fallback
  }
}
