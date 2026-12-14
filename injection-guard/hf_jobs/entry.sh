#!/usr/bin/env bash
# Container entry of every Hugging Face job:   bash entry.sh <kind> <job.json>
#
# 1. Unpacks the repository export (/code/code.tar, mounted read-only beside this script) to /opt/halo-root and
#    links /opt/guard, the paths the configs and the Modal library name.
# 2. Runs `python3 /opt/guard/hf_jobs/container.py <kind> <job.json>` in its own process group. Everything it
#    writes goes to the container's disk under /mnt/halo.
# 3. Mirrors the folders the job names (its "sync" list, relative to /mnt/halo) to the bucket mounted at /bucket:
#    every GUARD_HF_SYNC_EVERY_S seconds (default 300), when the body asks (it touches /mnt/halo/.sync-request),
#    GUARD_HF_DEADLINE_MARGIN_S seconds (default 600) before the job's timeout, and when the script ends for any
#    reason. On TERM (a cancel or the timeout; the container is killed 60 seconds later) it stops the body, waits
#    at most GUARD_HF_TERM_WAIT_S seconds for it and mirrors once more, smallest files first. A TERM that arrives
#    while the last pass already runs (the body ended by itself) lets that pass finish.
#
# A file is copied to "<name>.part" and renamed, so the bucket never holds a half-copied file under its own name.
# Weight files written in the last GUARD_HF_QUIET_S seconds wait for the next pass (the last pass takes all).
# A file is copied again only when its size or modification time changed since its last good copy: that is kept
# in a list on the container's disk ($SCRATCH/mirror-state.tsv), because the bucket mount does not keep the
# modification time a copy sets (measured), so the two sides cannot be compared.
# When the body ended by itself and the last pass copied GUARD_HF_FLUSH_MIN_BYTES or more (default 1 GiB), the
# script calls sync and stays up another GUARD_HF_FLUSH_HOLD_S seconds (default 300) before it exits. Not after
# TERM: the container is killed first. The hold was added after two merge jobs ended 45 seconds after their last
# pass and the bucket held none of their weight files. It did not fix that: the next merge, with the hold, lost
# its weight files too. The cause was the account's private storage, which was at its limit. The bucket mount
# drops a file that does not fit and reports no error: the copy and the rename both succeed, so the pass counts
# the file as copied and exit status 74 does not show the loss. After a job that writes weights, list the
# bucket's files and compare their sizes; this script cannot tell. The hold is harmless and stays.
# Nothing is deleted from the bucket. The mirror never crosses into another file system, so a checkpoint mounted
# read-only under /mnt/halo is never copied back.
#
# Exit status: the body's; 143 after TERM; 74 when the body ended with 0 and the last pass could not copy a file.
# The GUARD_HF_* path variables exist for tests/test_hf_jobs.py.
set -u

CODE="${GUARD_HF_CODE:-/code}"
ROOT="${GUARD_HF_ROOT:-/opt/halo-root}"
GUARD="${GUARD_HF_GUARD:-/opt/guard}"
LOCAL="${GUARD_HF_LOCAL:-/mnt/halo}"
MIRROR="${GUARD_HF_MIRROR:-/bucket}"
SCRATCH="${GUARD_HF_SCRATCH:-/scratch}"
PYTHON="${GUARD_HF_PYTHON:-python3}"
SYNC_EVERY_S="${GUARD_HF_SYNC_EVERY_S:-300}"
DEADLINE_MARGIN_S="${GUARD_HF_DEADLINE_MARGIN_S:-600}"
QUIET_S="${GUARD_HF_QUIET_S:-15}"
TERM_WAIT_S="${GUARD_HF_TERM_WAIT_S:-10}"
TICK_S="${GUARD_HF_TICK_S:-2}"
FLUSH_MIN_BYTES="${GUARD_HF_FLUSH_MIN_BYTES:-1073741824}"
FLUSH_HOLD_S="${GUARD_HF_FLUSH_HOLD_S:-300}"
STATE="$SCRATCH/mirror-state.tsv"
declare -A COPIED=()

log() { echo "[entry $(date -u +%H:%M:%S)] $*"; }

# The list of good copies: one "<size> <mtime>\t<path>" line per copy, the last line of a path counts. Every line
# starts on a fresh line, so a line cut short by a kill never joins the next one.
load_state() {
  local stamp path
  COPIED=()
  [ -f "$STATE" ] || return 0
  while IFS=$'\t' read -r stamp path; do
    [ -n "$path" ] && COPIED["$path"]="$stamp"
  done < "$STATE"
}

# copy_one SRC DST MODE: MODE is "periodic" or "final". Skips a file whose last good copy had this size and
# modification time, as long as the bucket still holds a file of that size.
copy_one() {
  local src="$1" dst="$2" mode="$3" stamp mtime
  stamp="$(stat -c '%s %.9Y' "$src" 2>/dev/null)" || return 0     # gone since it was listed
  if [ "${COPIED["$src"]:-}" = "$stamp" ] && [ "$(stat -c %s "$dst" 2>/dev/null)" = "${stamp%% *}" ]; then
    return 0
  fi
  if [ "$mode" = periodic ]; then
    case "$src" in
      *.safetensors|*.bin|*.pt|*.pth|*.tmp|*.part)
        mtime="${stamp#* }"
        if [ $(( $(date +%s) - ${mtime%.*} )) -lt "$QUIET_S" ]; then SYNC_WAITING=$((SYNC_WAITING + 1)); return 0; fi ;;
    esac
  fi
  mkdir -p "$(dirname "$dst")" || { SYNC_FAILED=$((SYNC_FAILED + 1)); return 1; }
  if cp -f "$src" "$dst.part" && mv -f "$dst.part" "$dst"; then
    SYNC_COPIED=$((SYNC_COPIED + 1)) SYNC_BYTES=$((SYNC_BYTES + ${stamp%% *}))
    # the size and time read before the copy: a file that changed while it was copied differs from them, so
    # the next pass takes it again
    COPIED["$src"]="$stamp"
    printf '\n%s\t%s\n' "$stamp" "$src" >> "$STATE"
  else
    rm -f "$dst.part"; SYNC_FAILED=$((SYNC_FAILED + 1)); return 1
  fi
}

# sync_once MODE: mirror every sync path, smallest files first (a pass cut short by the kill has the records,
# logs and adapters before any large file).
sync_once() {
  local mode="$1" rel src size file
  SYNC_COPIED=0 SYNC_WAITING=0 SYNC_FAILED=0 SYNC_BYTES=0
  [ -d "$MIRROR" ] || { log "mirror $MIRROR is not a directory: nothing copied"; return 1; }
  load_state
  for rel in "${SYNC_PATHS[@]}"; do
    src="$LOCAL/$rel"
    [ -e "$src" ] || continue
    while IFS=$'\t' read -r -d '' size file; do
      copy_one "$file" "$MIRROR/${file#"$LOCAL"/}" "$mode" || true
    done < <(find "$src" -xdev -type f -printf '%s\t%p\0' 2>/dev/null | sort -z -n)
  done
  log "sync $mode: copied $SYNC_COPIED, waiting $SYNC_WAITING, failed $SYNC_FAILED"
  [ "$SYNC_FAILED" = 0 ]
}

# The background mirror. The platform counts a job's timeout from its creation, time spent waiting for hardware
# included (measured), so the deadline is counted from the submission time the launcher passes; the one counted
# from this container's start covers a job started without it.
sync_loop() {
  local started="$1" timeout_s="${HF_JOB_TIMEOUT:-}" now next d margin deadlines=()
  if [[ "$timeout_s" =~ ^[0-9]+$ ]] && [ "$timeout_s" -gt 0 ]; then
    margin="$DEADLINE_MARGIN_S"
    [ "$margin" -le $(( timeout_s / 4 )) ] || margin=$(( timeout_s / 4 ))      # a short job: its last quarter
    for d in "${GUARD_HF_SUBMITTED_EPOCH:-}" "$started"; do
      [[ "$d" =~ ^[0-9]+$ ]] && deadlines+=($(( d + timeout_s - margin )))
    done
  fi
  next=$(( started + SYNC_EVERY_S ))
  while :; do
    sleep "$TICK_S"
    now="$(date +%s)"
    for d in "${!deadlines[@]}"; do
      if [ "$now" -ge "${deadlines[$d]}" ]; then
        log "timeout in about ${margin}s: mirroring everything"
        sync_once final || true
        unset "deadlines[$d]"; next=$(( now + SYNC_EVERY_S ))
      fi
    done
    if [ -e "$LOCAL/.sync-request" ]; then
      rm -f "$LOCAL/.sync-request"; sync_once periodic || true; next=$(( $(date +%s) + SYNC_EVERY_S ))
    elif [ "$now" -ge "$next" ]; then
      sync_once periodic || true; next=$(( $(date +%s) + SYNC_EVERY_S ))
    fi
  done
}

read_sync_paths() {
  mapfile -t SYNC_PATHS < <("$PYTHON" -c 'import json, sys
for p in json.load(open(sys.argv[1], encoding="utf-8"))["sync"]:
    print(p)' "$1") || true
  [ "${#SYNC_PATHS[@]}" -gt 0 ] || { log "$1 names no sync path"; return 1; }
}

bootstrap() {
  if [ ! -e "$ROOT" ]; then
    [ -f "$CODE/code.tar" ] || { log "no repository export at $CODE/code.tar"; return 1; }
    mkdir -p "$ROOT" && tar -x -f "$CODE/code.tar" -C "$ROOT" || return 1
    [ -d "$ROOT/injection-guard/guard" ] || { log "$CODE/code.tar does not hold injection-guard/guard"; return 1; }
  fi
  if [ ! -e "$GUARD" ]; then
    mkdir -p "$(dirname "$GUARD")" && ln -s "$ROOT/injection-guard" "$GUARD" || return 1
  fi
  mkdir -p "$LOCAL/checkpoints" "$LOCAL/datasets" "$SCRATCH/hf/datasets" "$SCRATCH/tmp" || return 1
  : > "$STATE" || return 1          # a fresh container has copied nothing
}

finish() {
  [ "$FINISHED" = 0 ] || return 0
  FINISHED=1
  if [ -n "$SYNC_PID" ]; then
    kill -KILL -- "-$SYNC_PID" 2>/dev/null || kill -KILL "$SYNC_PID" 2>/dev/null
    wait "$SYNC_PID" 2>/dev/null
  fi
  sync_once final || MIRROR_FAILED=1
  if [ "$TERMED" = 0 ] && [ "$SYNC_BYTES" -ge "$FLUSH_MIN_BYTES" ] && [ "$FLUSH_HOLD_S" -gt 0 ]; then
    log "the last pass copied $SYNC_BYTES bytes: sync, then ${FLUSH_HOLD_S}s before the exit"
    sync
    sleep "$FLUSH_HOLD_S"
    log "hold over"
  fi
}

on_term() {
  trap '' TERM INT
  TERMED=1
  if [ "$FINISHED" = 1 ]; then
    log "TERM during the last mirror pass: finishing it"
    return 0
  fi
  log "TERM: stopping the job body"
  if [ -n "$BODY_PID" ] && kill -0 "$BODY_PID" 2>/dev/null; then
    kill -TERM -- "-$BODY_PID" 2>/dev/null || kill -TERM "$BODY_PID" 2>/dev/null
    local waited=0
    while kill -0 "$BODY_PID" 2>/dev/null && [ "$waited" -lt "$TERM_WAIT_S" ]; do sleep 1; waited=$((waited + 1)); done
    kill -KILL -- "-$BODY_PID" 2>/dev/null
  fi
  exit 143        # the EXIT trap mirrors
}

main() {
  [ $# -eq 2 ] || { echo "usage: entry.sh <kind> <job.json>" >&2; return 2; }
  local kind="$1" job="$2" started rc
  started="$(date +%s)"
  FINISHED=0 MIRROR_FAILED=0 TERMED=0 SYNC_BYTES=0 SYNC_PID="" BODY_PID="" SYNC_PATHS=()
  log "kind $kind, job ${HF_JOB_ID:-local}, flavor ${HF_JOB_FLAVOR:-?}, timeout ${HF_JOB_TIMEOUT:-?}s"
  bootstrap || { log "bootstrap failed"; return 1; }
  read_sync_paths "$job" || return 1
  log "mirroring ${SYNC_PATHS[*]} from $LOCAL to $MIRROR every ${SYNC_EVERY_S}s"
  trap finish EXIT
  trap on_term TERM INT
  setsid bash "${BASH_SOURCE[0]}" --sync-loop "$job" "$started" &      # its own group: stopping it stops its cp
  SYNC_PID=$!
  if [ -n "${GUARD_HF_BODY:-}" ]; then
    setsid bash -c "$GUARD_HF_BODY" body "$kind" "$job" &
  else
    setsid "$PYTHON" "$GUARD/hf_jobs/container.py" "$kind" "$job" &
  fi
  BODY_PID=$!
  rc=0
  while :; do
    wait "$BODY_PID"; rc=$?
    kill -0 "$BODY_PID" 2>/dev/null || break       # a trapped signal interrupts wait while the body still runs
  done
  log "body exited $rc"
  finish
  if [ "$rc" = 0 ] && [ "$MIRROR_FAILED" = 1 ]; then
    log "the body ended with 0 but the last mirror pass failed: exit 74"
    rc=74
  fi
  return "$rc"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  if [ "${1:-}" = --sync-loop ]; then
    SYNC_PATHS=()
    read_sync_paths "$2" || exit 1
    sync_loop "$3"
    exit 0
  fi
  main "$@"
  exit $?
fi
