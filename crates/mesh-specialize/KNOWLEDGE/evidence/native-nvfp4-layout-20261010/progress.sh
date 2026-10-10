# Shared progress log for Carrack test scripts. Source it, then call `prog <event...>`.
# Every line: time, calling script, elapsed seconds since that script started, event.
PROGRESS_LOG=${PROGRESS_LOG:-/tmp/progress.log}
PROG_TAG=${PROG_TAG:-$(basename "$0" .sh)}
prog() {
  printf '%s %-18s +%5ss %s\n' "$(date +%H:%M:%S)" "$PROG_TAG" "$SECONDS" "$*" >> "$PROGRESS_LOG"
}
prog "begin pid=$$ T=${T:-} ORDER=${ORDER:-} args=$*"
trap 'prog "exit status=$?"' EXIT
