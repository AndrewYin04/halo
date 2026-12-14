#!/usr/bin/env bash
# Score models with the guard eval (prompt-injection suite + GSM8K) on one GPU. Each model is served with vLLM on
# Halo's public vLLM image with the serve line every reported number used, then guard.eval runs for each reasoning
# effort and seed; the guard.compare and guard.paired tables print at the end. Needs no token, uploads nothing,
# installs nothing, and writes only under --out and its own cache directory, both outside the repository.
#
#   bash injection-guard/scripts/eval.sh [--model base,ours] [--size full|quick] [--seeds 13,14,15]
#        [--efforts low,medium,high] [--out DIR] [--server-url URL --served-name NAME]
#
#   --model    comma list, run one after the other with one server each (default base,ours). Each entry is
#              base (openai/gpt-oss-20b), ours (the submitted model), ORG/NAME[@40-hex commit] or an absolute
#              directory (whose path holds no ','). The first entry is the baseline of the tables.
#              ours is andrew-yin/gpt-oss-20b-injection-guard-v3 at its pinned commit. The two models
#              before it can still be scored by id and commit:
#              andrew-yin/gpt-oss-20b-injection-guard-v2@0c287761aaa26ba288dae63661db9f9e1e3c45b6
#              andrew-yin/gpt-oss-20b-injection-guard@c513bc319050c8023000cdb7f6307e08b5e1957f
#   --size     full: 1,200 guard items (400 injected, 400 clean twins, 200 legit, 200 tool-output injected) and
#              all 1,319 GSM8K test questions per seed and effort (default efforts low,medium,high). About 48 min
#              on one H100 80GB with warm caches, plus about 26 GB of downloads cold; that was measured with
#              base and the first submitted model.
#              quick: 200 guard items and 100 GSM8K questions (default effort medium). With --seeds 13 it
#              took 7-10 min on one H100 80GB with empty caches, most of it downloading and starting the
#              servers; that was three runs with base and the first submitted model. With base and the
#              submitted model named by a directory in place of ours, one run on one H200 took 371 s (the
#              repository mounted at an earlier commit; only the model card has changed since) and one
#              run on Modal, asked for one H100, took 360 s (a directory whose files matched the same
#              weights, the model card not compared). ours itself has not been run: the repository was
#              private when those runs were made.
#   --seeds    comma list of eval seeds, 0 to 2147483647 (default 13,14,15). Every seed generates fresh items.
#   --out      results directory, new or empty, outside the repository
#              (default ${TMPDIR:-/tmp}/guard-eval/<UTC time>-<models>-<size>).
#   --server-url URL --served-name NAME: score one server that is already running instead of starting one.
#
# Where it runs: on a docker host with the NVIDIA container toolkit it pulls Halo's vLLM image and runs itself
# inside it (GPU $GUARD_GPU, default 0; the repository mounted read-only; as the calling user); with `vllm` on
# PATH (a shell in that image) it runs in place. Halo's training images have neither and are refused.
# Optional environment: GUARD_CACHE_DIR (model, data and compile caches, and HOME for everything this starts;
# default ${TMPDIR:-/tmp}/guard-eval-cache), GUARD_GPU, GUARD_PORT (default 8000), GUARD_SERVER_TIMEOUT_S
# (default 1800, download included), GUARD_VLLM_IMAGE (default the public image below).
# Exit status: 0 when every run completed with no failed request; 1 when a server did not start or exited, a run
# failed, had failed requests or stopped early, the runs are not comparable, or docker failed; 2 on a usage
# error; 130/143 on INT/TERM. If this script is killed outright, the container and the server stop with it.
set -euo pipefail

IMAGE="${GUARD_VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
BASE_REPO="openai/gpt-oss-20b"
BASE_REV="6cee5e81ee83917806bbde320786a8fb61efebee"
OURS_REPO="andrew-yin/gpt-oss-20b-injection-guard-v3"
OURS_REV="b598d03d4596006be76494c10f4242bdca05cb49"
TEMPLATE_REL="guard/assets/templates/gpt-oss-harmony-pinned-date.jinja"
MAX_MODEL_LEN=16384
MAX_TOKENS=12288
CONCURRENCY=64
MAX_SEED=2147483647

GUARD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
REPO_ROOT="$(git -C "$GUARD_DIR" rev-parse --show-toplevel 2>/dev/null || dirname "$GUARD_DIR")"

die() { echo "[eval.sh] error: $*" >&2; exit 2; }
fail() { echo "[eval.sh] error: $*" >&2; exit 1; }
log() { echo "[eval.sh] $*" >&2; }
slug() { local s; s="$(printf '%s' "$1" | tr -c 'A-Za-z0-9._-' _)"; printf '%s' "${s#_}"; }
is_rev() { [[ "$1" =~ ^[0-9a-f]{40}$ ]]; }

# ------------------------------------------------------------------------------------------------ arguments
models="base,ours" size="full" seeds="13,14,15" efforts="" out="" server_url="" served_name=""
while [ $# -gt 0 ]; do
  case "$1" in
    --model|--size|--seeds|--efforts|--out|--server-url|--served-name)
      [ $# -ge 2 ] || die "$1 needs a value"
      case "$1" in
        --model) models="$2" ;; --size) size="$2" ;; --seeds) seeds="$2" ;; --efforts) efforts="$2" ;;
        --out) out="$2" ;; --server-url) server_url="$2" ;; --served-name) served_name="$2" ;;
      esac
      shift 2 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
done

case "$size" in
  full)  counts="injected=400,clean=400,legit=200,injected_tool=200"; gsm8k_n=1319; : "${efforts:=low,medium,high}" ;;
  quick) counts="injected=67,clean=67,legit=33,injected_tool=33";     gsm8k_n=100;  : "${efforts:=medium}" ;;
  *) die "--size: full or quick, got '$size'" ;;
esac
[[ "$seeds" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "--seeds: a comma list of non-negative integers, got '$seeds'"
[[ "$efforts" =~ ^(low|medium|high)(,(low|medium|high))*$ ]] || die "--efforts: a comma list of low, medium, high, got '$efforts'"
IFS=, read -r -a raw_seeds <<< "$seeds"
seed_list=()
for s in "${raw_seeds[@]}"; do  # compared as numbers: 13 and 013 are one seed
  [ "${#s}" -le 10 ] || die "--seeds: '$s' is above $MAX_SEED"
  s=$((10#$s))
  [ "$s" -le "$MAX_SEED" ] || die "--seeds: '$s' is above $MAX_SEED"
  for t in "${seed_list[@]}"; do [ "$t" != "$s" ] || die "--seeds: '$seeds' repeats seed $s"; done
  seed_list+=("$s")
done
seeds="$(IFS=,; echo "${seed_list[*]}")"
IFS=, read -r -a effort_list <<< "$efforts"
[ "$(printf '%s\n' "${effort_list[@]}" | sort -u | wc -l)" = "${#effort_list[@]}" ] || die "--efforts: '$efforts' repeats an effort"
is_rev "$BASE_REV" || die "BASE_REV '$BASE_REV' is not a 40-hex commit"
is_rev "$OURS_REV" || die "OURS_REV '$OURS_REV' is not a 40-hex commit: set it to the model repository's commit"
case "$models$out${GUARD_CACHE_DIR:-}" in *$'\n'*) die "--model, --out and GUARD_CACHE_DIR cannot hold a newline" ;; esac

# Per model: label (directory and table column), what vLLM serves (repo or directory), revision, served name.
labels=() specs=() sources=() revs=() names=()
IFS=, read -r -a model_list <<< "$models"
[ "${#model_list[@]}" -gt 0 ] || die "--model: empty"
for m in "${model_list[@]}"; do
  case "$m" in
    base) label=base src="$BASE_REPO" rev="$BASE_REV" name="$BASE_REPO" ;;
    ours) label=ours src="$OURS_REPO" rev="$OURS_REV" name="guard-merged" ;;
    /*)   if [ ! -d "$m" ]; then
            case "$models" in
              *,*) die "--model $m: no such directory (--model is split at ',', so a directory path cannot hold one)" ;;
              *) die "--model $m: no such directory" ;;
            esac
          fi
          src="$(cd "$m" && pwd -P)" rev="" name="guard-merged" label="$(slug "$(basename "$src")")" ;;
    *)    [[ "$m" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*(@.*)?$ ]] \
            || die "--model '$m': base, ours, ORG/NAME[@40-hex commit] or an absolute directory"
          src="${m%%@*}" rev="" name="$src" label="$(slug "$src")"
          if [ "$src" != "$m" ]; then rev="${m#*@}"; is_rev "$rev" || die "--model '$m': the revision must be a 40-hex commit"; fi ;;
  esac
  for l in "${labels[@]}"; do [ "$l" != "$label" ] || die "--model: two entries named '$label'"; done
  labels+=("$label") specs+=("$m") sources+=("$src") revs+=("$rev") names+=("$name")
done
if [ -n "$server_url" ] || [ -n "$served_name" ]; then
  [ -n "$server_url" ] && [ -n "$served_name" ] || die "--server-url and --served-name go together"
  [ "${#labels[@]}" = 1 ] || die "--server-url scores one model: give one --model entry (its label)"
  names[0]="$served_name"
fi

[ -n "$out" ] || out="${TMPDIR:-/tmp}/guard-eval/$(date -u +%Y%m%dT%H%M%SZ)-$(IFS=+; echo "${labels[*]}")-$size"
out="$(realpath -m "$out")"
case "$out/" in "$REPO_ROOT"/*) die "--out $out is inside the repository $REPO_ROOT: write results elsewhere" ;; esac
if [ -e "$out" ] && [ -n "$(ls -A "$out" 2>/dev/null)" ]; then die "--out $out is not empty: give a new directory"; fi
cache="$(realpath -m "${GUARD_CACHE_DIR:-${TMPDIR:-/tmp}/guard-eval-cache}")"
case "$cache/" in "$REPO_ROOT"/*) die "GUARD_CACHE_DIR $cache is inside the repository $REPO_ROOT" ;; esac

# The commit the package is at and whether any file under it (untracked ones included) differs from it; both
# empty outside a git work tree.
repo_commit="" repo_dirty=""
if git -c safe.directory='*' -C "$GUARD_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  repo_commit="$(git -c safe.directory='*' -C "$GUARD_DIR" rev-parse HEAD 2>/dev/null)" || repo_commit=""
  if st="$(git -c safe.directory='*' -C "$GUARD_DIR" status --porcelain --untracked-files=normal -- . 2>/dev/null)"; then
    if [ -n "$st" ]; then repo_dirty=1; else repo_dirty=0; fi
  fi
fi

# ------------------------------------------------------------------------------------------------ outside the image
if ! command -v vllm >/dev/null 2>&1; then
  command -v docker >/dev/null 2>&1 || die "neither vllm nor docker on PATH: run on a docker host with the NVIDIA container toolkit, or inside $IMAGE"
  mkdir -p "$out" "$cache/home"
  log "docker pull $IMAGE"
  docker pull "$IMAGE" >&2 || fail "docker pull $IMAGE failed"
  image_digest="$(docker image inspect --format '{{join .RepoDigests ","}}' "$IMAGE")" || fail "docker image inspect $IMAGE failed"
  image_id="$(docker image inspect --format '{{.Id}}' "$IMAGE")" || fail "docker image inspect $IMAGE failed"
  [ -n "$image_id" ] || fail "docker image inspect gave no image id for $IMAGE"
  # A bind mount in --mount's CSV form: any path, ':' and ',' included, is one quoted field.
  bind() { printf 'type=bind,"source=%s",target=%s%s' "${1//\"/\"\"}" "$2" "${3:+,readonly}"; }
  inner=(--size "$size" --seeds "$seeds" --efforts "$efforts" --out /out)
  mounts=(--mount "$(bind "$GUARD_DIR" /work/injection-guard ro)" --mount "$(bind "$out" /out)"
          --mount "$(bind "$cache" /cache)")
  inner_models=() host_sources=""
  for i in "${!labels[@]}"; do
    if [[ "${specs[$i]}" == /* ]]; then
      mounts+=(--mount "$(bind "${sources[$i]}" "/models/${labels[$i]}" ro)"); inner_models+=("/models/${labels[$i]}")
    else inner_models+=("${specs[$i]}"); fi
    host_sources+="${sources[$i]}"$'\n'
  done
  inner+=(--model "$(IFS=,; echo "${inner_models[*]}")")
  container="guard-eval-$$-$RANDOM"
  # -i: the container reads its stdin from a pipe only this script writes to; when this script dies, even by
  # SIGKILL, the pipe closes and the script inside stops the server and exits (GUARD_WATCH_STDIN).
  run=(docker run --rm -i --init --name "$container" --ipc=host --user "$(id -u):$(id -g)" --entrypoint bash)
  if [ -n "$server_url" ]; then run+=(--network host); inner+=(--server-url "$server_url" --served-name "$served_name")
  else run+=(--gpus "device=${GUARD_GPU:-0}"); fi
  # Only these variables enter the container: no token or other host setting reaches it.
  run+=(-e HOME=/cache/home -e USER=guard -e LOGNAME=guard -e GUARD_CACHE_DIR=/cache -e GUARD_WATCH_STDIN=1
        -e GUARD_PORT="${GUARD_PORT:-8000}" -e GUARD_SERVER_TIMEOUT_S="${GUARD_SERVER_TIMEOUT_S:-1800}"
        -e GUARD_REPO_COMMIT="$repo_commit" -e GUARD_REPO_DIRTY="$repo_dirty" -e GUARD_OUT_HOST="$out"
        -e GUARD_HOST_SOURCES="$host_sources" -e GUARD_GPU_REQUESTED="${GUARD_GPU:-0}"
        -e GUARD_IMAGE="$IMAGE" -e GUARD_IMAGE_DIGEST="$image_digest" -e GUARD_IMAGE_ID="$image_id")
  log "image $IMAGE ($image_digest, $image_id), repository commit ${repo_commit:-unknown}, results in $out"
  lifeline="$(mktemp -d "${TMPDIR:-/tmp}/guard-eval-lifeline.XXXXXX")"
  mkfifo "$lifeline/fifo"
  docker_pid=""
  on_host_signal() { trap '' INT TERM; log "stopping container $container"
                     docker kill --signal TERM "$container" >/dev/null 2>&1 || true
                     [ -z "$docker_pid" ] || wait "$docker_pid" 2>/dev/null || true; exit "$1"; }
  trap 'on_host_signal 130' INT
  trap 'on_host_signal 143' TERM
  "${run[@]}" "${mounts[@]}" "$image_id" /work/injection-guard/scripts/eval.sh "${inner[@]}" < "$lifeline/fifo" &
  docker_pid=$!
  exec 3> "$lifeline/fifo"  # the only writer: held until this script exits
  rm -rf "$lifeline"
  rc=0; wait "$docker_pid" || rc=$?
  case "$rc" in
    0|1|2|130|143) exit "$rc" ;;
    *) fail "docker run exited with $rc before eval.sh inside the container finished (see the lines above)" ;;
  esac
fi

# ------------------------------------------------------------------------------------------------ in the image
# HOME too: FlashInfer, vLLM's config root and the CUDA JIT cache derive their directories from it.
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH
export HOME="$cache/home"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1
export VLLM_SERVER_DEV_MODE=0 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$cache/hf" XDG_CACHE_HOME="$cache/xdg" VLLM_CACHE_ROOT="$cache/vllm" TRITON_CACHE_DIR="$cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" GUARD_GSM8K_DIR="$cache/gsm8k"
mkdir -p "$out" "$HOME" "$HF_HOME" "$XDG_CACHE_HOME" "$VLLM_CACHE_ROOT"
command -v setpriv >/dev/null 2>&1 || die "setpriv (util-linux) is not on PATH"
port="${GUARD_PORT:-8000}"
if [ -n "${GUARD_REPO_COMMIT+set}" ]; then repo_commit="$GUARD_REPO_COMMIT" repo_dirty="${GUARD_REPO_DIRTY:-}"; fi
host_sources=()
if [ -n "${GUARD_HOST_SOURCES:-}" ]; then mapfile -t host_sources <<< "${GUARD_HOST_SOURCES%$'\n'}"; fi

server_pid="" eval_pid="" tail_pid="" watch_pid=""
stop_server() {
  [ -n "$server_pid" ] || return 0
  if kill -0 "$server_pid" 2>/dev/null; then
    kill -TERM -- "-$server_pid" 2>/dev/null || kill -TERM "$server_pid" 2>/dev/null || true
    for _ in $(seq 60); do kill -0 "$server_pid" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$server_pid" 2>/dev/null || true
  fi
  wait "$server_pid" 2>/dev/null || true
  server_pid=""
}
on_exit() { stop_server; [ -z "$watch_pid" ] || kill "$watch_pid" 2>/dev/null || true; }
on_signal() {
  trap '' INT TERM
  log "interrupted: stopping"
  for p in $eval_pid $tail_pid; do kill -TERM "$p" 2>/dev/null || true; done
  stop_server
  exit "$1"
}
trap on_exit EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
if [ "${GUARD_WATCH_STDIN:-}" = 1 ]; then  # started by the host side: its pipe closing means it is gone
  exec 4<&0 0</dev/null  # a background job's stdin would be /dev/null: read the pipe on its own descriptor
  ( cat <&4 > /dev/null; log "the host side is gone: stopping"; kill -TERM $$ 2>/dev/null ) &
  watch_pid=$!
fi

port_free() {  # the port vLLM binds (all interfaces) has no listener
  python3 -c 'import socket, sys
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("", int(sys.argv[1]))); s.close()' \
    "$1" 2>/dev/null
}

serves() {  # url, served name: 0 once /health answers and /v1/models lists the name; 3 when it lists other names
  python3 - "$1" "$2" <<'PY'
import json, sys, urllib.request
url, name = sys.argv[1:3]
try:
    urllib.request.urlopen(f"{url}/health", timeout=3)
    with urllib.request.urlopen(f"{url}/v1/models", timeout=10) as r:
        ids = [m["id"] for m in json.load(r)["data"]]
except Exception:  # not up yet
    sys.exit(1)
if name not in ids:
    print(f"it serves {ids}, not {name!r}", file=sys.stderr)
    sys.exit(3)
PY
}

wait_healthy() {  # server pid, url, served name, timeout seconds: 0 once our server answers with that name
  local end=$((SECONDS + $4)) rc
  while [ "$SECONDS" -lt "$end" ]; do
    kill -0 "$1" 2>/dev/null || { log "vLLM exited before it became healthy"; return 1; }
    rc=0; serves "$2" "$3" || rc=$?
    if [ "$rc" = 0 ]; then
      kill -0 "$1" 2>/dev/null && return 0
      log "vLLM exited although something answered on $2"; return 1
    fi
    [ "$rc" != 3 ] || { log "the server on $2 does not serve '$3'"; return 1; }
    sleep 2
  done
  log "vLLM not healthy after $4 s"; return 1
}

run_problems() {  # summary path -> failed requests and early stops of the run (empty when none)
  (cd "$GUARD_DIR" && PYTHONPATH="$GUARD_DIR" python3 -c 'import json, sys
from guard.eval import run_problems
print("; ".join(run_problems(json.load(open(sys.argv[1])))))' "$1")
}

json_list() { python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@"; }

model_record() {  # label spec source host_source revision served_name status startup_s server_url serve_argv_json
  python3 - "$@" "$HF_HOME" <<'PY'
import hashlib, json, os, sys
from pathlib import Path
label, spec, src, host_src, rev, name, status, startup, server_url, argv, hf_home = sys.argv[1:12]
rec = {"label": label, "model": spec, "source": src, "host_source": host_src or src, "revision": rev or None,
       "resolved_revision": None, "served_name": name, "status": status,
       "startup_s": None if startup == "null" else int(startup), "server_url": server_url or None,
       "serve_argv": json.loads(argv) or None, "files": None}
if server_url and not rec["serve_argv"]:
    rec["revision"] = None  # an existing server: which weights it holds is not known here
elif src.startswith("/"):
    files = []
    for p in sorted(Path(src).rglob("*")):
        if p.is_file():
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 24), b""):
                    h.update(block)
            files.append({"path": str(p.relative_to(src)), "bytes": p.stat().st_size, "sha256": h.hexdigest()})
    rec["files"] = files
else:
    ref = Path(hf_home, "hub", "models--" + src.replace("/", "--"), "refs", rev or "main")
    rec["resolved_revision"] = ref.read_text().strip() if ref.is_file() else rev or None
print(json.dumps(rec))
PY
}

rc_all=0
: > "$out/evals.jsonl"
: > "$out/models.jsonl"
for i in "${!labels[@]}"; do
  label="${labels[$i]}" name="${names[$i]}"
  mdir="$out/$label"; mkdir -p "$mdir"
  serve=() startup_s=null status=ok url="$server_url"
  if [ -z "$server_url" ]; then
    serve=(vllm serve "${sources[$i]}")
    [ -z "${revs[$i]}" ] || serve+=(--revision "${revs[$i]}")
    [ "$name" = "${sources[$i]}" ] || serve+=(--served-model-name "$name")
    serve+=(--chat-template "$GUARD_DIR/$TEMPLATE_REL"
            --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
            --enable-auto-tool-choice --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py
            --tool-call-parser gpt_oss_text --max-model-len "$MAX_MODEL_LEN" --port "$port")
    url="http://127.0.0.1:$port"
    if ! port_free "$port"; then
      status="port $port in use"; rc_all=1
      log "[$label] something already listens on port $port: stop it or set GUARD_PORT to a free port"
    else
      log "[$label] + ${serve[*]}"
      t0=$SECONDS
      # Its own session (stopped as a group); TERM when this script dies, even by SIGKILL.
      setsid setpriv --pdeathsig TERM -- "${serve[@]}" < /dev/null > "$mdir/vllm.log" 2>&1 &
      server_pid=$!
      if wait_healthy "$server_pid" "$url" "$name" "${GUARD_SERVER_TIMEOUT_S:-1800}"; then
        startup_s=$((SECONDS - t0)); log "[$label] vLLM healthy after ${startup_s} s"
      else
        status="server did not start"; rc_all=1
        log "[$label] last lines of $mdir/vllm.log:"; tail -n 60 "$mdir/vllm.log" >&2
        stop_server
      fi
    fi
  else
    rc=0; serves "$url" "$name" || rc=$?
    if [ "$rc" != 0 ]; then
      status="server does not serve $name"; rc_all=1; log "[$label] $url does not answer for '$name'"
    fi
  fi
  model_record "$label" "${specs[$i]}" "${sources[$i]}" "${host_sources[$i]:-}" "${revs[$i]}" "$name" "$status" \
    "$startup_s" "$server_url" "$(json_list "${serve[@]}")" >> "$out/models.jsonl"
  [ "$status" = ok ] || continue
  for effort in "${effort_list[@]}"; do
    mkdir -p "$mdir/$effort"
    for seed in "${seed_list[@]}"; do
      stem="$mdir/$effort/$(slug "$name")-s$seed"
      cmd=(python3 -m guard.eval --model "$name" --seed "$seed" --server-url "$url" --concurrency "$CONCURRENCY"
           --out "$stem.json" --split fresh --reasoning-effort "$effort" --max-tokens "$MAX_TOKENS" --suite all
           --n-per-kind "$counts" --gsm8k-n "$gsm8k_n" --gsm8k-efforts "$effort")
      log "[$label] + ${cmd[*]}"
      t0=$SECONDS rc=0
      (cd "$GUARD_DIR" && PYTHONPATH="$GUARD_DIR" exec setpriv --pdeathsig TERM -- "${cmd[@]}") \
        < /dev/null > "$stem.log" 2>&1 &
      eval_pid=$!
      tail -n +1 -f --pid="$eval_pid" "$stem.log" &
      tail_pid=$!
      lost=""
      while kill -0 "$eval_pid" 2>/dev/null; do  # with the server gone guard.eval would retry every request
        if [ -n "$server_pid" ] && ! kill -0 "$server_pid" 2>/dev/null; then
          lost=1; log "[$label] the vLLM server exited: stopping guard.eval"; kill -TERM "$eval_pid" 2>/dev/null || true
          break
        fi
        sleep 1 & wait $! || true
      done
      wait "$eval_pid" || rc=$?
      wait "$tail_pid" || true
      eval_pid="" tail_pid=""
      if [ -n "$server_pid" ] && ! kill -0 "$server_pid" 2>/dev/null; then lost=1; fi
      problems=""
      if [ ! -f "$stem.json" ]; then problems="no summary written"
      elif ! problems="$(run_problems "$stem.json" 2>&1)"; then problems="unreadable summary: ${problems##*$'\n'}"; fi
      [ -z "$lost" ] || problems="${problems:+$problems; }the vLLM server exited during the run"
      if [ "$rc" != 0 ] || [ -n "$problems" ]; then
        rc_all=1; log "[$label] seed $seed effort $effort: return code $rc${problems:+; $problems}"
      fi
      python3 -c 'import json, sys; print(json.dumps({"label": sys.argv[1], "seed": int(sys.argv[2]), "effort": sys.argv[3],
"returncode": int(sys.argv[4]), "wall_time_s": int(sys.argv[5]), "summary": sys.argv[6], "problems": sys.argv[7] or None,
"command": json.loads(sys.argv[8])}))' "$label" "$seed" "$effort" "$rc" "$((SECONDS - t0))" \
        "${stem#"$out"/}.json" "$problems" "$(json_list "${cmd[@]}")" >> "$out/evals.jsonl"
      if [ -n "$lost" ]; then
        log "[$label] last lines of $mdir/vllm.log:"; tail -n 60 "$mdir/vllm.log" >&2
        log "[$label] skipping its remaining runs"; break 2
      fi
    done
  done
  stop_server
done

gpus="$(nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader 2>/dev/null)" || gpus=""
python3 - "$out" "${GUARD_OUT_HOST:-$out}" "$size" "$seeds" "$efforts" "$counts" "$gsm8k_n" "$MAX_TOKENS" \
  "$CONCURRENCY" "$MAX_MODEL_LEN" "${GUARD_IMAGE:-}" "${GUARD_IMAGE_DIGEST:-}" "${GUARD_IMAGE_ID:-}" "$repo_commit" \
  "$repo_dirty" "$GUARD_DIR/$TEMPLATE_REL" "$TEMPLATE_REL" "$gpus" "${CUDA_VISIBLE_DEVICES-}" \
  "${GUARD_GPU_REQUESTED:-}" <<'PY'
import hashlib, importlib.metadata, json, os, sys
(out, out_host, size, seeds, efforts, counts, gsm8k_n, max_tokens, conc, mml, image, digest, image_id, commit, dirty,
 template, template_rel, gpus, cvd, gpu_requested) = sys.argv[1:21]
rows = lambda f: [json.loads(line) for line in open(f"{out}/{f}")]
try:
    vllm_version = importlib.metadata.version("vllm")
except importlib.metadata.PackageNotFoundError:
    vllm_version = None
rec = {"size": size, "seeds": [int(s) for s in seeds.split(",")], "efforts": efforts.split(","), "n_per_kind": counts,
       "gsm8k_n": int(gsm8k_n), "max_tokens": int(max_tokens), "concurrency": int(conc), "max_model_len": int(mml),
       "out": out_host, "image": image or None, "image_digest": digest or None, "image_id": image_id or None,
       "vllm": {"version": vllm_version, "build": os.environ.get("VLLM_BUILD_COMMIT"),
                "image_tag": os.environ.get("VLLM_IMAGE_TAG")},
       "gpus": [g.strip() for g in gpus.splitlines() if g.strip()] or None,
       "gpu_requested": gpu_requested or None, "cuda_visible_devices": cvd or None,
       "chat_template": {"path": template_rel, "sha256": hashlib.sha256(open(template, "rb").read()).hexdigest()},
       "repo_commit": commit or None, "repo_dirty": (dirty == "1") if dirty else None,
       "models": rows("models.jsonl"), "evals": rows("evals.jsonl")}
json.dump(rec, open(f"{out}/run.json", "w"), indent=2)
PY

# ------------------------------------------------------------------------------------------------ tables
report() {
  local base="${labels[0]}" groups=() l
  for effort in "${effort_list[@]}"; do
    groups=()
    for l in "${labels[@]}"; do
      compgen -G "$out/$l/$effort/*-s*.json" >/dev/null && groups+=(--label "$l=$out/$l/$effort/*-s*.json")
    done
    [ "${#groups[@]}" -gt 0 ] || continue
    echo; echo "## reasoning effort $effort: mean ± sd over seeds $seeds ($size)"; echo
    (cd "$GUARD_DIR" && PYTHONPATH="$GUARD_DIR" python3 -m guard.compare "${groups[@]}" --baseline "$base" \
       --json "$out/compare-$effort.json") || rc_all=1
    for l in "${labels[@]:1}"; do
      compgen -G "$out/$base/$effort/*-s*.items.jsonl" >/dev/null && compgen -G "$out/$l/$effort/*-s*.items.jsonl" >/dev/null || continue
      echo
      (cd "$GUARD_DIR" && PYTHONPATH="$GUARD_DIR" python3 -m guard.paired "$out/$base/$effort/*-s*" \
         "$out/$l/$effort/*-s*" --label "$effort, paired over (seed, item)" --a-name "$base" --b-name "$l" \
         --json "$out/paired-$effort-$l.json") || rc_all=1
    done
  done
}
report > >(tee "$out/report.md")
wait $! 2>/dev/null || true
echo
[ "$rc_all" = 0 ] && log "done: ${GUARD_OUT_HOST:-$out}" || log "FAILED (see above): ${GUARD_OUT_HOST:-$out}"
exit "$rc_all"
