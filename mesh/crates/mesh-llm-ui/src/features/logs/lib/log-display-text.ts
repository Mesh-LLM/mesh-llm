import type { LogOutcome } from '@/features/logs/api/schemas'

/** Group thousands with a comma by hand, so the text cannot change with the reader's locale. */
export function groupThousands(value: number): string {
  if (!Number.isInteger(value)) return String(value)
  const grouped = Math.abs(value)
    .toString()
    .replace(/\B(?=(\d{3})+(?!\d))/g, ',')
  return value < 0 ? `-${grouped}` : grouped
}

/** A recorded token such as `attempt_failed` read as words; the caller keeps the token small beside it. */
export function tokenWords(token: string): string {
  const spaced = token.replace(/[_-]+/g, ' ').trim()
  return spaced.length === 0 ? token : spaced.charAt(0).toUpperCase() + spaced.slice(1)
}

export type SelfReportedChecks = {
  readonly failureEvents: number | undefined
  readonly failedAttempts: number | undefined
  readonly errorFiles: number | undefined
  readonly attemptCount: number | undefined
  /** True when the inspector loaded only the first page of this request's records. */
  readonly historyPartial: boolean
}

function checkResult(count: number | undefined, historyPartial: boolean): string {
  if (count === undefined) return 'not available'
  if (historyPartial) return count === 0 ? 'none in the loaded records' : `at least ${groupThousands(count)}`
  return count === 0 ? 'none' : groupThousands(count)
}

/**
 * Says who reported, what was checked with each result, and that this view did not re-check. Each
 * record type is counted on its own, since one failure can leave both an event and a failed attempt.
 */
export function selfReportedLine(checks: SelfReportedChecks): string {
  const retries = checks.attemptCount === undefined ? undefined : Math.max(checks.attemptCount - 1, 0)
  const results = [
    `failure events: ${checkResult(checks.failureEvents, checks.historyPartial)}`,
    `failed attempts: ${checkResult(checks.failedAttempts, checks.historyPartial)}`,
    `error files kept: ${checkResult(checks.errorFiles, checks.historyPartial)}`,
    `retries: ${checkResult(retries, checks.historyPartial)}`
  ]
  return `Reported by this node's own request log: ${results.join('; ')}. This view shows that report; it did not re-check anything itself.`
}

/** The console's plain words for each recorded request outcome; the token stays small beside them. */
export const outcomeLabels: Record<LogOutcome, string> = {
  active: 'Active',
  completed: 'Completed',
  failed: 'Failed',
  rejected: 'Rejected',
  cancelled: 'Cancelled',
  dropped: 'Dropped'
}

export const anomaliesHeading = 'Problems spotted'
export const noAnomaliesText = 'None reported.'
