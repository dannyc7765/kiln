#!/usr/bin/env bash
# Rerun every benchmark in the repo from a clean commit, then redraw the charts.
#
#   bench/run_all.sh            start; refuses unless `git status` is clean
#   bench/run_all.sh --resume   continue from the step that failed, if HEAD has not moved
#   bench/run_all.sh --list     print the steps
#
# About 35-40 minutes on the reference laptop. Close other programs and plug in: every step uses
# all cores. The log and the resume state go to $KILN_BENCH_DIR (default ~/kiln-bench), outside
# the repo. Results are written to bench/results/, docs/img/ and BENCHMARKS.md, ready to commit.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
source scripts/env.sh
export PYTHONUNBUFFERED=1

STATE_DIR="${KILN_BENCH_DIR:-$HOME/kiln-bench}"
STATE="$STATE_DIR/state"
PORT="${KILN_BENCH_PORT:-8000}"
# Paths the steps write. Changes there don't make the source dirty; changes anywhere else do.
# Keep in step with OUTPUTS in bench/run.py.
OUTPUTS=(bench/results docs/img BENCHMARKS.md)

STEPS=(build quantize-int8 quantize-int4 quantize-1.5b-int8
       engine-kiln engine-kiln-t16 engine-llama.cpp engine-llama.cpp-tb16
       engine-transformers engine-transformers-t16 engine-transformers-eager
       engine-transformers-eager-t16 engine-transformers-bf16
       engine-kiln-int8 engine-kiln-int8-t16 engine-kiln-int4 engine-kiln-int4-t16
       engine-llama.cpp-q8_0 engine-llama.cpp-q8_0-tb16 engine-llama.cpp-q4_0 engine-llama.cpp-q4_0-tb16
       kv-cache kv-memory paged-overhead scheduler perplexity attention fused-attention
       speculative loadtest charts)

die() { echo "run_all: $*" >&2; exit 1; }

# Writes a command's stdout to a results file only if the command succeeds.
into() {
  local out=$1; shift
  "$@" > "$out.tmp" && mv "$out.tmp" "$out" || { rm -f "$out.tmp"; return 1; }
}

scheduler() {
  # Alternating order, so that drift in clock speed affects both modes equally.
  local m
  for m in static continuous continuous static; do ./build/bench_scheduler "$m" || return 1; done
}

SERVER_PID=
start_server() {
  if curl -s -o /dev/null "http://127.0.0.1:$PORT/health"; then
    echo "something already answers on port $PORT; stop it or set KILN_BENCH_PORT"; return 1
  fi
  ./build/kiln serve --port "$PORT" --max-batch 16 &
  SERVER_PID=$!
  local i
  for i in $(seq 120); do
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "server exited during startup"; SERVER_PID=; return 1; }
    sleep 0.5
  done
  echo "server did not answer on port $PORT within 60 s"; return 1
}

stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  echo "stopping server (pid $SERVER_PID)"
  kill "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  SERVER_PID=
}

loadtest() {
  start_server && python scripts/loadtest.py --url "http://127.0.0.1:$PORT" --out bench/results/loadtest.json
  local rc=$?
  stop_server
  return $rc
}

run_step() {
  case "$1" in
    build)                cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=clang++ && cmake --build build ;;
    quantize-int8)        ./build/kiln quantize --bits 8 ;;
    quantize-int4)        ./build/kiln quantize --bits 4 ;;
    quantize-1.5b-int8)   ./build/kiln quantize --model models/qwen2.5-1.5b --bits 8 ;;
    engine-*)             python bench/run.py "${1#engine-}" ;;
    kv-cache)             python bench/kv_cache.py ;;
    kv-memory)            into bench/results/kv_memory.json ./build/bench_kv_memory ;;
    paged-overhead)       python bench/paged_overhead.py ;;
    scheduler)            into bench/results/scheduler.jsonl scheduler ;;
    perplexity)           python bench/perplexity.py ;;
    attention)            into bench/results/attention.json ./build/bench_attention ;;
    fused-attention)      python bench/fused_attention.py ;;
    speculative)          python bench/speculative.py ;;
    loadtest)             loadtest ;;
    charts)               python bench/charts.py ;;
    *)                    echo "unknown step $1"; return 1 ;;
  esac
}

source_changes() { git status --porcelain -- . "${OUTPUTS[@]/#/:(exclude)}"; }

save_state() {
  printf 'commit=%s\nlog=%s\nstarted=%s\nbusy=%s\nfree=%s\nnext=%s\n' \
    "$COMMIT" "$LOG" "$STARTED" "$BUSY0" "$FREE0" "$1" > "$STATE"
}

case "${1:-}" in
  "")       MODE=start ;;
  --resume) MODE=resume ;;
  --list)   printf '%s\n' "${STEPS[@]}"; exit 0 ;;
  *)        echo "usage: bench/run_all.sh [--resume | --list]" >&2; exit 2 ;;
esac
[ $# -le 1 ] || die "one argument at most"
mkdir -p "$STATE_DIR" || die "cannot create $STATE_DIR"
HEAD=$(git rev-parse HEAD) || die "not in a git checkout"

if [ "$MODE" = start ]; then
  if [ -n "$(git status --porcelain)" ]; then
    git status --short >&2
    die "the working tree is not clean. Commit or stash first. To continue a failed run instead, use --resume."
  fi
  COMMIT=$HEAD; FIRST=${STEPS[0]}; STARTED=$(date -u +%Y-%m-%dT%H:%M:%SZ); BUSY0=; FREE0=
  LOG="$STATE_DIR/run-$(date +%Y%m%d-%H%M%S)-${HEAD:0:7}.log"
else
  [ -f "$STATE" ] || die "nothing to resume ($STATE not found)"
  while IFS='=' read -r k v; do
    case "$k" in
      commit) COMMIT=$v ;; log) LOG=$v ;; started) STARTED=$v ;;
      busy) BUSY0=$v ;; free) FREE0=$v ;; next) FIRST=$v ;;
    esac
  done < "$STATE"
  [ -n "${COMMIT:-}" ] && [ -n "${FIRST:-}" ] && [ -n "${LOG:-}" ] || die "$STATE is incomplete"
  [ "$COMMIT" = "$HEAD" ] || die "HEAD is $(git rev-parse --short HEAD), but the run started at $(git rev-parse --short "$COMMIT"). Results from two commits can't be mixed; start a fresh run."
  if [ -n "$(source_changes)" ]; then
    source_changes >&2
    die "source files changed since the run started; revert them or start a fresh run."
  fi
fi

# Downloads the steps need, checked now rather than 15 minutes in.
missing=()
for f in models/qwen2.5-0.5b/config.json models/qwen2.5-1.5b/config.json data/wikitext2-test.txt \
         baselines/qwen2.5-0.5b-{fp16,q8_0,q4_0}.gguf; do
  [ -e "$f" ] || missing+=("$f")
done
compgen -G "baselines/llama-b13581/llama-batched-bench*" > /dev/null || missing+=(baselines/llama-b13581/)
if [ ${#missing[@]} -gt 0 ]; then
  printf '   missing: %s\n' "${missing[@]}" >&2
  die "fetch these first: python scripts/fetch_model.py && python scripts/fetch_model.py qwen2.5-1.5b && python scripts/fetch_baselines.py && python scripts/fetch_baselines.py q8_0 q4_0 && python scripts/fetch_wikitext.py"
fi

start_index=-1
for i in "${!STEPS[@]}"; do [ "${STEPS[$i]}" = "$FIRST" ] && start_index=$i; done
[ "$start_index" -ge 0 ] || die "unknown step '$FIRST' in $STATE"

exec > >(tee -a "$LOG") 2>&1
trap stop_server EXIT
trap 'echo "run_all: interrupted"; exit 130' INT TERM

echo "== kiln benchmarks, $MODE at $(date '+%Y-%m-%d %H:%M:%S'), commit $(git rev-parse --short "$COMMIT")"
echo "   log: $LOG"
read -r BUSY FREE TOTAL < <(python -c "import psutil; v = psutil.virtual_memory(); print(round(psutil.cpu_percent(interval=3), 1), v.available // 2**20, v.total // 2**20)") \
  || die "could not read CPU load (is psutil installed in the venv?)"
echo "   CPU busy: $BUSY% over 3 s; RAM free: $FREE of $TOTAL MB"
if awk "BEGIN { exit !($BUSY > 5) }"; then
  echo "   WARNING: the CPU is already $BUSY% busy (over 5%). Every step uses all cores, so the"
  echo "   numbers will be low. Close other programs, then press Ctrl-C and start again."
fi
if [ "$FREE" -lt 4000 ]; then
  echo "   WARNING: only $FREE MB of RAM free; the transformers baseline needs about 3 GB."
fi
[ -n "$BUSY0" ] || { BUSY0=$BUSY; FREE0=$FREE; }

export KILN_BENCH_COMMIT=$COMMIT
for ((i = start_index; i < ${#STEPS[@]}; i++)); do
  step=${STEPS[$i]}
  [ "$(git rev-parse HEAD)" = "$COMMIT" ] || die "HEAD moved during the run; stopping before '$step'. Start a fresh run."
  [ -z "$(source_changes)" ] || die "source files changed during the run; stopping before '$step'. Revert them and use --resume."
  save_state "$step"
  echo
  echo "== [$((i + 1))/${#STEPS[@]}] $step ($(date +%H:%M:%S))"
  t0=$SECONDS
  if ! run_step "$step"; then
    echo
    echo "run_all: FAILED at step '$step'. Fix the cause, then run: bench/run_all.sh --resume"
    echo "   (resuming works only while HEAD is still $(git rev-parse --short "$COMMIT") and no source file changed)"
    exit 1
  fi
  echo "   $step done in $((SECONDS - t0)) s"
done

printf '{"commit": "%s", "started": "%s", "finished": "%s", "cpu_busy_percent_at_start": %s, "ram_free_mb_at_start": %s, "steps": [%s]}\n' \
  "$(git rev-parse --short "$COMMIT")" "$STARTED" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$BUSY0" "$FREE0" \
  "$(printf '"%s", ' "${STEPS[@]}" | sed 's/, $//')" > bench/results/run_all.json
rm -f "$STATE"
echo
echo "== all ${#STEPS[@]} steps done; every result is from commit $(git rev-parse --short "$COMMIT")."
echo "   Provenance: bench/results/run_all.json. Review with: git status; git diff --stat"
