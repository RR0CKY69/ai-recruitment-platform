import { describe, expect, test } from 'vitest'
import type { AxiosError } from 'axios'

import { getApiErrorMessage } from './apiErrors'

/** Build an axios-shaped error with a given response body — no network. */
function apiError(status: number, data: unknown): AxiosError {
  return {
    isAxiosError: true,
    response: { status, data },
    message: `Request failed with status code ${status}`,
  } as unknown as AxiosError
}

describe('getApiErrorMessage', () => {
  test('renders a string detail (e.g. 404 "not found")', () => {
    expect(getApiErrorMessage(apiError(404, { detail: 'Training job not found.' }), 'fallback'))
      .toBe('Training job not found.')
  })

  test('renders an object-shaped 409 detail as a single string, never an object', () => {
    // This is the confirmed crash: treating the detail object as a React child.
    const message = getApiErrorMessage(
      apiError(409, {
        detail: {
          capability: 'training',
          model_type: 'suitability',
          can_train_now: false,
          blockers: ['Needs 10 pairs'],
          reason: 'The dataset fingerprint has not changed.',
        },
      }),
      'fallback',
    )
    expect(typeof message).toBe('string')
    expect(message).toBe('The dataset fingerprint has not changed.')
  })

  test('falls back to blockers when no reason is present', () => {
    expect(
      getApiErrorMessage(
        apiError(409, { detail: { blockers: ['needs more pairs', 'needs 2 job groups'] } }),
        'fallback',
      ),
    ).toBe('needs more pairs; needs 2 job groups')
  })

  test('handles a null reason without throwing', () => {
    expect(
      getApiErrorMessage(apiError(409, { detail: { reason: null, status: 'running' } }), 'fallback'),
    ).toBe('Request rejected (running).')
  })

  test('handles an array-shaped 422 detail', () => {
    expect(
      getApiErrorMessage(
        apiError(422, { detail: [{ msg: 'Field required.' }, { msg: 'Invalid UUID.' }] }),
        'fallback',
      ),
    ).toBe('Field required. Invalid UUID.')
  })

  test('never returns an object for unknown shapes', () => {
    for (const body of [{}, { detail: {} }, { detail: { reason: { nested: true } } }, null]) {
      const message = getApiErrorMessage(apiError(500, body), 'fallback')
      expect(typeof message).toBe('string')
      expect(message.length).toBeGreaterThan(0)
    }
  })

  test('does not throw for a hostile getter that raises', () => {
    const hostile = {
      isAxiosError: true,
      response: {
        status: 409,
        get data(): unknown {
          throw new Error('boom during render')
        },
      },
    } as unknown as AxiosError
    expect(getApiErrorMessage(hostile, 'safe fallback')).toBe('safe fallback')
  })

  test('handles a non-axios Error and unknown values', () => {
    expect(getApiErrorMessage(new Error('nope'), 'fallback')).toBe('nope')
    expect(getApiErrorMessage(undefined, 'fallback')).toBe('fallback')
    expect(getApiErrorMessage(42, 'fallback')).toBe('42')
  })
})
