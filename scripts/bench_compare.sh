#!/usr/bin/env bash
# =============================================================================
# bench_compare.sh — reproduce the README "llm.asm vs llama.cpp" CPU decode
# benchmark on ANY machine, and emit a ready-to-paste markdown table.
#
# Answers the standing request in issue #8 ("Request: llama-bench command and
# script for the Q8_0 comparison table") with a script instead of a table.
#
# MATCHED WORKLOADS (one definition per column, identical work on both sides)
# -------------------------------------------------------------------------
#   pp  : PP raw token ids, fed as ONE prompt into an EMPTY kv cache.
#   tg  : NG tokens generated from an (almost) EMPTY kv cache:
#           - llama-bench tg row: n_prompt=0, decode starts at position 0
#           - asm-llm: a ONE-token seed prompt, so the first timed forward
#             pass runs at position 1
#         Residual asymmetry: 1 cached position on the asm side vs 0 on the
#         llama.cpp side, i.e. one position out of NG — not PP.
#         Decoding after a PP-token prompt is NOT used for the tg column:
#         attention cost grows with cached length, so a PP-prefilled asm run
#         would be timed against a llama.cpp run that never saw that context.
#         This is the CPU mirror of the convention already used by
#         00-engine/kernels/sm86/dense/ENGINEERING.md ("prefill a single seed
#         token and time exactly N subsequent forward calls").
#
# TOKEN ACCOUNTING
# ----------------
#   asm-llm prints "decode : NG tok in T ms" but times NG-1 forward passes
#   (the first token comes straight out of the seed prefill). Its tok/s is
#   passes/second, exactly like llama-bench's tg rate, which times NG passes.
#   The 1-in-NG difference is documented rather than hidden; the harness
#   recomputes the rate from count/ms and rejects a sample that disagrees.
#
# VALIDATION (result-acceptance boundary)
# ---------------------------------------
#   Before launching: reject ranges the binaries cannot honour — threads over
#   MAX_THREADS and prompt/generated counts over MAX_PROMPT_TOKENS /
#   MAX_GEN_TOKENS (buffer sizes in shared/constants.inc, which the harness
#   mirrors). The sequence window is deliberately NOT hardcoded here:
#   CTX_MAX_SEQ is a struct offset holding the loaded model's own limit, so a
#   fixed cap would reject workloads a larger-context model can run.
#   After each run: the reported prefill/generated counts, the thread count
#   and the tok/s must match the requested workload, otherwise the sample is
#   rejected (EOS early stop, a clamp, or a rate that does not follow from
#   count and elapsed time). If the model's context is too small for a
#   workload the binary stops early and the count check catches it.
#   tok/s is compared against the interval implied by the PRINTED ms: both
#   values are rounded to 2 decimals independently (main.asm times in ns,
#   shared/syscalls.asm:write_f64_2dp rounds each), so a short measurement can
#   disagree with passes/ms by more than a fixed percentage while still being
#   correct. A sample is rejected only when the printed rate falls outside the
#   rounding interval of the printed elapsed time.
#   llama-bench JSON rows are validated on n_prompt/n_gen/n_threads/avg_ts.
#   The markdown fallback has no thread column, so it is used only when a row
#   is MISSING; a row that was present and rejected is never replaced from
#   markdown (that would restore a workload already shown to be wrong).
#
# Token ids fed to --tokens are deterministic pseudo-random values below
# 149000, inside the Qwen vocab; an id past the vocab size is rejected by the
# --tokens bounds check (exit 5) instead of faulting.
# =============================================================================
set -euo pipefail

# ---------- defaults ----------
PP=34                 # prompt tokens (matches the README table)
NG=64                 # generated tokens (matches the README table)
THREADS=""            # unset => derived from nproc
REPS=3
NGL=0                 # -ngl for llama-bench: 0 == pure CPU, as in the README
ASM_BIN=""
LLAMA_BENCH=""
ASM_MODEL=""
GGUF=""
OUTDIR=""
NO_WARMUP=0
DRY_RUN=0

# ---------- binary-side limits (mirror shared/constants.inc) ----------
MAX_THREADS=64
MAX_PROMPT_TOKENS=8192    # CTX_BUF_PROMPT / CTX_BUF_GEN element capacity
MAX_GEN_TOKENS=8192

usage() {
  cat <<'USAGE'
bench_compare.sh — llm.asm vs llama.cpp CPU decode benchmark, reproduced.

Usage:
  ./scripts/bench_compare.sh -m models/asmbin -g model.gguf -t 1,2,4 -r 3

Options:
  -m <asmbin>          .asmbin model for asm-llm            (required, or --asm-model)
  -g <gguf>            GGUF model for llama-bench            (required, or --gguf)
  --asm-bin <path>     asm-llm binary      (default: auto-search build/bin, ., $PATH)
  --llama-bench <path> llama-bench binary  (default: auto-search build/bin dirs, $PATH)
  --asm-model <path>   same as -m
  --gguf <path>        same as -g
  -t "1,4,8,16,24"     comma-separated thread counts (default: 1,2,4,...40 capped at nproc)
  -r <reps>            repetitions per thread count per workload (default: 3; llama-bench
                       side is done inside one invocation via its own -r)
  --no-warmup          skip the untimed warmup run on the asm side (default: warmup run
                       first, mirrors llama-bench's own internal warmup)
  -p <tokens>          prompt tokens for the pp column (default: 34); the tg column
                       always decodes from a one-token seed, regardless of -p
  -n <tokens>          generated tokens (default: 64, minimum 2)
  --ngl <n>            llama-bench -ngl override (default: 0, CPU-only as in the README)
  --out <dir>          results directory (default: results/)
  --quick              1 rep per thread count
  --dry-run            print every command that would run, then exit (works with
                       unbuilt/unresolved binaries: nothing is executed)
  -h | --help          this help
USAGE
  exit 0
}

die()  { printf 'bench_compare: %s\n' "$*" >&2; exit 1; }
info() { printf '%s\n' "$*" >&2; }

# ---------- args ----------
need_val() { [ "$#" -ge 2 ] || die "option $1 requires a value"; }

while [ $# -gt 0 ]; do
  case "$1" in
    -m|--asm-model) need_val "$@"; ASM_MODEL="$2"; shift 2;;
    -g|--gguf)      need_val "$@"; GGUF="$2"; shift 2;;
    --asm-bin)      need_val "$@"; ASM_BIN="$2"; shift 2;;
    --llama-bench)  need_val "$@"; LLAMA_BENCH="$2"; shift 2;;
    -t)             need_val "$@"; THREADS="$2"; shift 2;;
    -r)             need_val "$@"; REPS="$2"; shift 2;;
    -p)             need_val "$@"; PP="$2"; shift 2;;
    -n)             need_val "$@"; NG="$2"; shift 2;;
    --ngl)          need_val "$@"; NGL="$2"; shift 2;;
    --out)          need_val "$@"; OUTDIR="$2"; shift 2;;
    --quick)        REPS=1; shift;;
    --no-warmup)    NO_WARMUP=1; shift;;
    --dry-run)      DRY_RUN=1; shift;;
    -h|--help)      usage;;
    *) printf 'bench_compare: unknown option: %s\n' "$1" >&2
       printf 'try: %s --help\n' "${0##*/}" >&2
       exit 2;;
  esac
done

[ -n "$ASM_MODEL" ] || die "-m/--asm-model <path.to.asmbin> is required"
[ -n "$GGUF" ]      || die "-g/--gguf <path.to.gguf> is required"
[ -f "$ASM_MODEL" ] || die "asmbin model not found: $ASM_MODEL"
[ -f "$GGUF" ]      || die "gguf not found: $GGUF"
case "$PP $NG $REPS $NGL" in *[!0-9\ ]*) die "-p/-n/-r/--ngl must be integers";; esac
[ "$PP" -ge 1 ] && [ "$NG" -ge 1 ] && [ "$REPS" -ge 1 ] || die "token/reps values must be >= 1"

# ---------- reject unsupported ranges BEFORE launching anything ----------
# With -n 1 the decode loop records the token the prefill already selected,
# sees r15 == max_tok and jumps to .decode_done_unfed (main.asm:836) before
# calling transformer_forward at all, yet the stats line still divides 1 by the
# elapsed time. Zero forward passes, positive rate: not a measurable workload.
[ "$NG" -ge 2 ] || die "-n 1 measures no decode work: main.asm:836 leaves the loop via .decode_done_unfed before any transformer_forward call, while the stats line still prints one token over the elapsed time. Use -n >= 2."
# Only the buffer sizes are the other hard limits. The sequence window belongs
# to the model (CTX_MAX_SEQ is a struct field filled by model_init), so an
# oversized workload is caught by the count check below, not a hardcoded cap.
[ "$NG" -le "$MAX_GEN_TOKENS" ] || die "-n $NG exceeds MAX_GEN_TOKENS=$MAX_GEN_TOKENS (shared/constants.inc); asm-llm would clamp or truncate the request, so the reported rate would describe work that never ran."
[ "$PP" -le "$MAX_PROMPT_TOKENS" ] || die "-p $PP exceeds MAX_PROMPT_TOKENS=$MAX_PROMPT_TOKENS (shared/constants.inc); asm-llm would reject the prompt."

case "${THREADS:-}" in ''|*[!0-9,]*) [ -z "${THREADS:-}" ] || die "-t must be comma-separated integers (got: $THREADS)";; esac

# ---------- preflight ----------
info "== preflight =="
if [ "${BENCH_SKIP_CPU_CHECK:-0}" = "1" ]; then
  info "cpu feature check skipped (BENCH_SKIP_CPU_CHECK=1)"
elif [ ! -r /proc/cpuinfo ]; then info "cpuinfo unreadable; SIMD not verified"; else
  FLAGS=$(grep -m1 '^flags' /proc/cpuinfo || true)
  for need in avx2 fma f16c; do
    grep -qw "$need" <<<"$FLAGS" || die "CPU lacks $need — both binaries require AVX2+FMA+F16C (see llm.asm README: Haswell/Excavator or newer)"
  done
  info "cpu flags ok: avx2 + fma + f16c"
fi

# ---------- binaries ----------
# Resolve a binary without ever making an unbuilt tree fatal in --dry-run:
# dry-run keeps the unresolved/conventional path so the command can be echoed.
find_bin() { # $1=name $2=explicit path override $3..=default search paths
  local name="$1" override="$2"; shift 2
  local d
  if [ -n "$override" ]; then
    if [ -x "$override" ]; then printf '%s' "$override"; return 0; fi
    [ "$DRY_RUN" -eq 1 ] && { info "$name: $override is not executable (dry-run: echoed anyway)"; printf '%s' "$override"; return 0; }
    return 1
  fi
  for d in "$@"; do
    if [ -x "$d" ]; then printf '%s' "$d"; return 0; fi
    if [ -x "$d/$name" ]; then printf '%s' "$d/$name"; return 0; fi
  done
  command -v "$name" 2>/dev/null || true
}

ASM_EXEC=$(find_bin "asm-llm" "$ASM_BIN" "build/bin/asm-llm" "01-qwen3-inference/build/asm-llm" "build/asm-llm" "llm.asm/build/asm-llm" "../llm.asm/build/asm-llm" || true)
BENCH_EXEC=$(find_bin "llama-bench" "$LLAMA_BENCH" "llama.cpp/build/bin/llama-bench" "build/bin/llama-bench" "../llama.cpp/build/bin/llama-bench" || true)

if [ "$DRY_RUN" -eq 1 ]; then
  [ -n "$ASM_EXEC" ]   || { ASM_EXEC="${ASM_BIN:-build/bin/asm-llm}"; info "asm-llm not found — dry-run will echo $ASM_EXEC"; }
  [ -n "$BENCH_EXEC" ] || { BENCH_EXEC="${LLAMA_BENCH:-llama.cpp/build/bin/llama-bench}"; info "llama-bench not found — dry-run will echo $BENCH_EXEC"; }
else
  [ -n "$ASM_EXEC" ] || {
    if [ -n "$ASM_BIN" ]; then die "asm-llm not executable: $ASM_BIN"
    else die "asm-llm not found — build it or pass --asm-bin <path>"; fi
  }
  [ -x "$ASM_EXEC" ] || die "asm-llm not executable: $ASM_EXEC"
  [ -n "$BENCH_EXEC" ] || {
    if [ -n "$LLAMA_BENCH" ]; then die "llama-bench not executable: $LLAMA_BENCH"
    else die "llama-bench not found — build it (cmake --build ... --target llama-bench) or pass --llama-bench <path>"; fi
  }
  [ -x "$BENCH_EXEC" ] || die "llama-bench not executable: $BENCH_EXEC"
fi
info "asm-llm    : $ASM_EXEC"
info "llama-bench: $BENCH_EXEC"

# ---------- threads ----------
HW=$(nproc 2>/dev/null || grep -c '^processor' /proc/cpuinfo)
if [ -z "$THREADS" ]; then
  list=1
  for t in 2 4 8 16 24 32 40; do
    if [ "$t" -le "$HW" ]; then list="$list,$t"; fi
  done
  THREADS="$list"
fi
IFS=',' read -r -a TLIST <<<"$THREADS"
for t in "${TLIST[@]}"; do
  [ -n "$t" ] || die "-t has an empty entry: $THREADS"
  [ "$t" -ge 1 ] || die "-t entries must be >= 1"
  [ "$t" -le "$MAX_THREADS" ] || die "-t $t exceeds MAX_THREADS=$MAX_THREADS (shared/constants.inc); asm-llm clamps the pool, so the printed threads= would not match the request."
  [ "$t" -le "$HW" ] || info "note: -t $t exceeds hw threads ($HW) — oversubscribed, reported as requested"
done
info "threads: ${TLIST[*]}"

# ---------- token ids ----------
# exact-comparable prompt: deterministic pseudo-random token ids, no chat template
# (llama-bench also feeds raw ids). Diversity matters: repetitive ids distort timing.
TOK_IDS=$(awk -v n="$PP" 'BEGIN{
  for (i=0;i<n;i++) {
    id = 1000 + int((i*1103515245 + 73126469) % 148000)
    printf "%s%s", (i ? "," : ""), id
  }
}')
# decode seeds: single raw id, rotated only if a run ends early (EOS) or clamps
SEED_IDS=(1000 1001 1002)

# cache needed by each run: seed + NG generated positions (decode), PP (prefill)
CACHE_DEC=$((NG + 4))    # + headroom: the seed prefill and the -c allocation
CACHE_PP=$((PP + 4))
info "workloads: pp=$PP tokens (single prompt, empty cache); tg=$NG tokens from a 1-token seed (llama: from position 0)"

# ---------- output ----------
if [ "$DRY_RUN" -eq 1 ]; then
  info "== dry-run: commands that would execute =="
  if command -v python3 >/dev/null 2>&1; then OOPT=json; else OOPT=md; fi
  for t in "${TLIST[@]}"; do
    info "\$ $BENCH_EXEC -m \"$GGUF\" -p $PP -n $NG -t $t -r $REPS -ngl $NGL -o $OOPT     (pp$PP row + tg$NG row)"
    if [ "$NO_WARMUP" != "1" ]; then
      info "\$ $ASM_EXEC -m \"$ASM_MODEL\" --tokens <1 seed id> -n $NG -t $t -c $CACHE_DEC   (warmup, decode)"
      info "\$ $ASM_EXEC -m \"$ASM_MODEL\" --tokens <$PP raw ids> -n 2 -t $t -c $CACHE_PP     (warmup, prefill)"
    fi
    info "\$ $ASM_EXEC -m \"$ASM_MODEL\" --tokens <$PP raw ids> -n 2 -t $t -c $CACHE_PP     (prefill pp$PP, x$REPS)"
    info "\$ $ASM_EXEC -m \"$ASM_MODEL\" --tokens <1 seed id> -n $NG -t $t -c $CACHE_DEC   (decode tg$NG, x$REPS)"
  done
  info "dry-run complete (nothing executed)"
  exit 0
fi

OUTDIR="${OUTDIR:-results}"
mkdir -p "$OUTDIR"
NOW=$(date +%Y%m%d-%H%M%S)
OUT_FILE="$OUTDIR/bench-compare-$NOW.md"

# ---------- machine info ----------
CPU_MODEL=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs || true)
KB_MEM=$(awk '/MemTotal/{print $2}' /proc/meminfo 2>/dev/null || echo 0)
GB_MEM=$(( KB_MEM / 1024 / 1024 ))
KERNEL=$(uname -sr)

{
  echo "| | |"
  echo "|---|---|"
  echo "| CPU | \`$CPU_MODEL\` |"
  echo "| threads (hw) | $HW |"
  echo "| memory | ${GB_MEM} GiB |"
  echo "| kernel | $KERNEL |"
  echo "| models | asm: \`$ASM_MODEL\` — gguf: \`$GGUF\` |"
  echo "| test | $REPS reps per workload, -ngl $NGL |"
  echo ""
  echo "| workload | both sides measure |"
  echo "|---|---|"
  echo "| pp$PP | $PP raw token ids as one prompt, empty KV cache |"
  echo "| tg$NG | $NG tokens generated from an empty cache (llama-bench tg row, position 0) / from a 1-token seed (asm-llm, position 1) |"
  echo ""
  echo "| Threads | llama.cpp pp$PP tok/s (avg ± sd) | llm.asm pp$PP tok/s (avg ± sd) | pp × | llama.cpp tg$NG tok/s (avg ± sd) | llm.asm tg$NG tok/s (avg ± sd) | tg × |"
  echo "|---|---|---|---|---|---|---|"
} > "$OUT_FILE"

# ---------- helpers ----------
is_num() { awk -v v="$1" 'BEGIN{ exit !(v ~ /^[0-9]+([.][0-9]+)?$/) }'; }

stats() { # stdin = one float per line -> "mean sd" (2 decimals, 1 line); empty -> "n/a"
  awk '
    $1 !~ /^[0-9.]+$/ { next }
    { x[++n]=$1; s+=$1 }
    END {
      if (!n) { print "n/a"; exit }
      m=s/n
      if (n==1) { printf "%.2f %.2f", m, 0; exit }
      v=0; for(i=1;i<=n;i++) v+=(x[i]-m)^2
      printf "%.2f %.2f", m, sqrt(v/(n-1))
    }'
}

# parse one asm-llm stats line -> "COUNT MS RATE THREADS" ("-" when absent)
parse_asm() { # $1=log $2=prefill|decode
  local n ms r th
  n=$(sed -nE "s/^\[asm-llm\] ${2}[[:space:]]*:[[:space:]]*([0-9]+) tok in .*/\1/p" "$1" | tail -1)
  ms=$(sed -nE "s/^\[asm-llm\] ${2}[[:space:]]*:[[:space:]]*[0-9]+ tok in ([0-9.]+) ms \(.*/\1/p" "$1" | tail -1)
  r=$(sed -nE "s/^\[asm-llm\] ${2}[[:space:]]*:[[:space:]]*[0-9]+ tok in [0-9.]+ ms \(([0-9.]+) tok\/s.*/\1/p" "$1" | tail -1)
  th=$(sed -nE "s/^\[asm-llm\] ${2}[[:space:]]*:.*threads=([0-9]+).*/\1/p" "$1" | tail -1)
  printf '%s %s %s %s' "${n:--}" "${ms:--}" "${r:--}" "${th:--}"
}

# run + validate one asm-llm measurement; echoes the tok/s, or returns
#   1 = process failed, 2 = wrong token count (EOS/clamp), 3 = wrong thread
#   count, 4 = reported rate does not follow from count and elapsed time
asm_sample() { # $1=threads $2=prefill|decode $3=expected count $4=log $5..=argv
  local t="$1" kind="$2" want="$3" log="$4"; shift 4
  local rc=0
  "$@" >"$log" 2>&1 || rc=$?
  { printf -- '--- t=%s %s rc=%s ---\n' "$t" "$kind" "$rc"; cat "$log"; } >> "$RAW_ASME"
  [ "$rc" -eq 0 ] || { info "asm-llm exited $rc ($kind, t=$t, $*)"; return 1; }
  local n ms r th
  read -r n ms r th <<<"$(parse_asm "$log" "$kind")"
  if [ "$n" = "-" ] || [ "$ms" = "-" ] || [ "$r" = "-" ]; then
    info "no '$kind' stats line (t=$t) — sample rejected"; return 1
  fi
  if [ "$n" != "$want" ]; then
    info "$kind reported $n tokens, requested $want (early EOS stop or clamp) — sample rejected"; return 2
  fi
  if [ "$th" != "-" ] && [ "$th" != "$t" ]; then
    info "$kind ran with threads=$th, requested $t — sample rejected"; return 3
  fi
  # decode times exactly want-1 forward passes: the first token is selected by
  # the seed prefill and the last one is recorded without a following forward
  # pass (main.asm:836). NG >= 2 is enforced before launch, so passes >= 1.
  local passes="$want"
  if [ "$kind" = "decode" ]; then passes=$((want - 1)); fi
  # ms and tok/s are both printed rounded to 2 decimals, independently, from
  # different quantities (ms from ns/1e6, rate from ns directly). Compare the
  # printed rate against the interval the printed ms could represent, widened
  # by the rate's own rounding, instead of applying a fixed relative tolerance.
  if ! awk -v r="$r" -v p="$passes" -v ms="$ms" 'BEGIN{
        if (p <= 0) exit 1
        lo = (ms + 0.005 > 0) ? p * 1e3 / (ms + 0.005) : 0
        hi = (ms - 0.005 > 0) ? p * 1e3 / (ms - 0.005) : 1e18
        rl = r - 0.005; rh = r + 0.005
        exit !(rh >= lo && rl <= hi)
      }'; then
    info "$kind rate $r tok/s is outside the interval implied by $passes passes in $ms ms (rounded to 2dp) — sample rejected"; return 4
  fi
  printf '%s' "$r"
}

# pull the t/s value for one test label out of a markdown llama-bench table,
# locating the t/s column by HEADER NAME (llama-bench has added columns over time)
lb_md_ts() { # $1=md output  $2=test label (pp<N>/tg<N>)  -> "avg[ sd]" or nothing
  awk -v want="$2" '
    function trim(s) { gsub(/^[ \t]+|[ \t]+$/, "", s); return s }
    /^[[:space:]]*\|/ {
      n = split($0, c, "|")
      if (!hdr) {
        tscol = 0; testcol = 0
        for (i = 1; i <= n; i++) {
          t = trim(c[i])
          if (t == "t/s")  tscol   = i
          if (t == "test") testcol = i
        }
        if (tscol) hdr = 1
        next
      }
      if (!testcol) {
        for (i = 1; i <= n; i++) if (trim(c[i]) == want) { testcol = i; break }
        if (!testcol) next
      }
      if (trim(c[testcol]) != want) next
      v = trim(c[tscol])
      sd = ""
      if (v ~ /±/) { split(v, p, "±"); v = trim(p[1]); sd = trim(p[2]) }
      gsub(/[^0-9.]/, "", v); gsub(/[^0-9.]/, "", sd)
      printf "%s%s", v, (sd == "" ? "" : " " sd)
      exit
    }' <<<"$1"
}

norm_ts() { # $1=raw -> "avg[ sd]" | "n/a"
  awk -v s="$1" 'BEGIN{
    n = split(s, a, /[[:space:]]+/)
    if (n < 1 || a[1] !~ /^[0-9]+([.][0-9]+)?$/) { print "n/a"; exit }
    v = a[1] + 0
    if (v <= 0) { print "n/a"; exit }
    printf "%.2f", v
    if (n > 1 && a[2] ~ /^[0-9]+([.][0-9]+)?$/) printf " %.2f", a[2] + 0
  }'
}

# llama-bench JSON -> one line per workload:
#   "pp <avg> <sd> <n_prompt> <n_threads> <ok|reason>"
#   "tg <avg> <sd> <n_prompt> <n_threads> <ok|reason>"
# reason: norow (workload absent), count (row does not describe PP/NG),
#         threads (llama.cpp ran a different thread count), rate (non-positive)
lb_json_rows() { # $1=json file $2=PP $3=NG $4=threads
  python3 - "$2" "$3" "$4" "$1" <<'PY'
import json, sys
pp, ng, th = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
try:
    with open(sys.argv[4]) as fh:
        rows = json.load(fh)
except Exception:
    sys.exit(3)
if isinstance(rows, dict):
    rows = [rows]
def as_int(v, d=-1):
    try:
        return int(v)
    except Exception:
        return d
def as_float(v):
    try:
        return float(v)
    except Exception:
        return 0.0
def pick(want_p, want_g):
    hits = [r for r in rows if as_int(r.get("n_prompt")) == want_p and as_int(r.get("n_gen")) == want_g]
    return hits[-1] if hits else None
for label, wp, wg in (("pp", pp, 0), ("tg", 0, ng)):
    r = pick(wp, wg)
    if r is None:
        print("%s - - - - norow" % label)
        continue
    avg, sd = as_float(r.get("avg_ts")), as_float(r.get("stddev_ts"))
    np_, ngen, nth = as_int(r.get("n_prompt")), as_int(r.get("n_gen")), as_int(r.get("n_threads"))
    if np_ != wp or ngen != wg:
        reason = "count"
    elif nth != th:
        reason = "threads"
    elif avg <= 0:
        reason = "rate"
    else:
        reason = "ok"
    print("%s %.2f %.2f %d %d %s" % (label, avg, sd, np_, nth, reason))
PY
}

# ---------- run ----------
for t in "${TLIST[@]}"; do
  info "== threads=$t =="
  RAW_ASME="$OUTDIR/asm-llm-p${PP}-n${NG}-t${t}.$NOW.log"
  : > "$RAW_ASME"

  # --- llama.cpp: one invocation yields the pp row and the tg row ---
  # LB_*_STATE records why a row is absent:
  #   ""        never seen (row missing -> markdown fallback allowed)
  #   rejected  present but failed validation (no fallback: the workload is
  #             known to be wrong, and md carries even less metadata)
  LB_PP=""; LB_TG=""; LB_PP_STATE=""; LB_TG_STATE=""; LB_MD_NOTE=""
  HAVE_PY=0
  command -v python3 >/dev/null 2>&1 && HAVE_PY=1
  LB_JSON=$(mktemp "$OUTDIR/.lb-XXXXXX")
  LB_CMD=("$BENCH_EXEC" -m "$GGUF" -p "$PP" -n "$NG" -t "$t" -r "$REPS" -ngl "$NGL" -o json)
  info "\$ ${LB_CMD[*]}"
  if [ "$HAVE_PY" -eq 1 ] && "${LB_CMD[@]}" >"$LB_JSON" 2>>"$RAW_ASME"; then
    while read -r tag avg sd cnt th ok; do
      [ -n "${tag:-}" ] || continue
      if [ "$ok" != "ok" ]; then
        if [ "$ok" = "norow" ]; then
          info "llama-bench json has no $tag row for this workload (t=$t)"
        else
          info "llama-bench $tag row REJECTED for t=$t: $ok (n_prompt=$cnt, n_threads=$th)"
          if [ "$tag" = "pp" ]; then LB_PP_STATE="rejected"; else LB_TG_STATE="rejected"; fi
        fi
        continue
      fi
      case "$tag" in
        pp) LB_PP="$avg $sd";;
        tg) LB_TG="$avg $sd";;
      esac
    done <<<"$(lb_json_rows "$LB_JSON" "$PP" "$NG" "$t" 2>>"$RAW_ASME" || true)"
    if [ -z "$LB_PP" ] || [ -z "$LB_TG" ]; then
      info "llama-bench json gave no usable row for t=$t"
    fi
  else
    info "llama-bench json run failed/unusable for t=$t (see $RAW_ASME)"
  fi
  rm -f "$LB_JSON"

  # markdown fallback, only for a row that is MISSING (never for a rejected one)
  NEED_MD=0
  if [ -z "$LB_PP" ] && [ "$LB_PP_STATE" != "rejected" ]; then NEED_MD=1; fi
  if [ -z "$LB_TG" ] && [ "$LB_TG_STATE" != "rejected" ]; then NEED_MD=1; fi
  if [ "$NEED_MD" -eq 1 ]; then
    info "falling back to markdown for the missing row(s) at t=$t"
    LB_MD=$(mktemp "$OUTDIR/.lbm-XXXXXX")
    MD_CMD=("$BENCH_EXEC" -m "$GGUF" -p "$PP" -n "$NG" -t "$t" -r "$REPS" -ngl "$NGL" -o md)
    info "\$ ${MD_CMD[*]}"
    if "${MD_CMD[@]}" >"$LB_MD" 2>>"$RAW_ASME"; then
      if [ -z "$LB_PP" ] && [ "$LB_PP_STATE" != "rejected" ]; then
        LB_PP=$(norm_ts "$(lb_md_ts "$(cat "$LB_MD")" "pp$PP")")
        if [ "$LB_PP" = "n/a" ]; then LB_PP=""; info "md has no pp$PP row for t=$t"; fi
      fi
      if [ -z "$LB_TG" ] && [ "$LB_TG_STATE" != "rejected" ]; then
        LB_TG=$(norm_ts "$(lb_md_ts "$(cat "$LB_MD")" "tg$NG")")
        if [ "$LB_TG" = "n/a" ]; then LB_TG=""; info "md has no tg$NG row for t=$t"; fi
      fi
      if [ -n "$LB_PP" ] || [ -n "$LB_TG" ]; then
        LB_MD_NOTE="llama-bench markdown carries no n_threads column: the t=$t rows are label-matched only"
        info "$LB_MD_NOTE (saved $RAW_ASME)"
      fi
    else
      info "llama-bench FAILED for t=$t (see $RAW_ASME)"
    fi
    rm -f "$LB_MD"
  fi
  if [ -z "$LB_PP" ]; then
    if [ "$LB_PP_STATE" = "rejected" ]; then info "pp$PP baseline REJECTED by validation for t=$t — cell stays n/a"
    else info "no pp$PP baseline for t=$t"; fi
    LB_PP="n/a"
  fi
  if [ -z "$LB_TG" ]; then
    if [ "$LB_TG_STATE" = "rejected" ]; then info "tg$NG baseline REJECTED by validation for t=$t — cell stays n/a"
    else info "no tg$NG baseline for t=$t"; fi
    LB_TG="n/a"
  fi
  LB_PP=$(norm_ts "$LB_PP"); LB_TG=$(norm_ts "$LB_TG")

  # --- llm.asm workloads ---
  # prefill: PP ids in one prompt (empty cache), -n 2 so the run has a decode
  # tail but the prefill line is what is scored
  PREFILL_ARGV=("$ASM_EXEC" -m "$ASM_MODEL" --tokens "$TOK_IDS" -n 2 -t "$t" -c "$CACHE_PP")
  DECODE_ARGV=("$ASM_EXEC" -m "$ASM_MODEL" -n "$NG" -t "$t" -c "$CACHE_DEC")
  REP_LOG=$(mktemp "$OUTDIR/.asmrep-XXXXXX")

  if [ "$NO_WARMUP" != "1" ]; then
    info "\$ ${DECODE_ARGV[*]} --tokens ${SEED_IDS[0]}   (warmup decode, not measured)"
    asm_sample "$t" decode "$NG" "$REP_LOG" "${DECODE_ARGV[@]}" --tokens "${SEED_IDS[0]}" >/dev/null || true
    info "\$ ${PREFILL_ARGV[*]}   (warmup prefill, not measured)"
    asm_sample "$t" prefill "$PP" "$REP_LOG" "${PREFILL_ARGV[@]}" >/dev/null || true
  fi

  PP_RATES=""; PP_N=0
  for rep in $(seq "$REPS"); do
    info "\$ ${PREFILL_ARGV[*]}   (pp$PP rep $rep/$REPS)"
    if R=$(asm_sample "$t" prefill "$PP" "$REP_LOG" "${PREFILL_ARGV[@]}"); then
      PP_RATES+="$R"$'\n'; PP_N=$((PP_N + 1))
    else
      info "prefill sample rejected for t=$t rep $rep; stopping reps"
      break
    fi
  done

  TG_RATES=""; TG_N=0
  for rep in $(seq "$REPS"); do
    R=""
    for seed in "${SEED_IDS[@]}"; do
      info "\$ ${DECODE_ARGV[*]} --tokens $seed   (tg$NG rep $rep/$REPS)"
      if R=$(asm_sample "$t" decode "$NG" "$REP_LOG" "${DECODE_ARGV[@]}" --tokens "$seed"); then
        break
      else
        rc=$?
        R=""
        # only an early stop (EOS/clamp) is worth a different seed
        [ "$rc" -eq 2 ] || { info "decode sample rejected (rc=$rc) for t=$t rep $rep; stopping reps"; break 2; }
        info "retrying decode with the next seed id"
      fi
    done
    [ -n "$R" ] || { info "no usable decode sample for t=$t rep $rep; stopping reps"; break; }
    TG_RATES+="$R"$'\n'; TG_N=$((TG_N + 1))
  done
  rm -f "$REP_LOG"

  PP_ST=$(stats <<<"${PP_RATES:-}")
  TG_ST=$(stats <<<"${TG_RATES:-}")
  PP_MEAN=${PP_ST%% *}; TG_MEAN=${TG_ST%% *}

  fmt_row() { # $1="avg sd"|n/a $2=accepted $3=requested
    if [ "$1" = "n/a" ]; then printf 'n/a'; return; fi
    local m=${1%% *} sd=${1##* } part=""
    [ "$2" -lt "$3" ] && part=" (n=$2/$3)"
    printf '**%s ± %s**%s' "$m" "$sd" "$part"
  }
  ratio_of() { # $1=asm mean $2=llama mean
    awk -v a="$1" -v b="$2" 'BEGIN{ if (a+0<=0 || b+0<=0) { print "n/a"; exit } printf "%.2f (%+.1f%%)", a/b, (a/b-1)*100 }'
  }
  fmt_lb() { # $1="avg sd"|n/a -> "**avg ± sd**"
    if [ "$1" = "n/a" ]; then printf 'n/a'; return; fi
    local m=${1%% *} sd=${1##* }
    if [ "$m" = "$sd" ]; then printf '**%s**' "$m"; else printf '**%s ± %s**' "$m" "$sd"; fi
  }
  LB_PP_VAL=${LB_PP%% *}; LB_TG_VAL=${LB_TG%% *}
  LB_PP_ROW=$(fmt_lb "$LB_PP"); LB_TG_ROW=$(fmt_lb "$LB_TG")
  PP_RATIO=$(ratio_of "$PP_MEAN" "$LB_PP_VAL")
  TG_RATIO=$(ratio_of "$TG_MEAN" "$LB_TG_VAL")

  echo "| $t | $LB_PP_ROW | $(fmt_row "$PP_ST" "$PP_N" "$REPS") | $PP_RATIO | $LB_TG_ROW | $(fmt_row "$TG_ST" "$TG_N" "$REPS") | $TG_RATIO |" >> "$OUT_FILE"
  info "threads=$t  pp: llama=$LB_PP asm=${PP_MEAN}±$PP_ST (n=$PP_N/$REPS) => $PP_RATIO  |  tg: llama=$LB_TG asm=${TG_MEAN}±$TG_ST (n=$TG_N/$REPS) => $TG_RATIO  (raw: $RAW_ASME)"
  if [ -n "$LB_MD_NOTE" ]; then echo "<!-- t=$t: $LB_MD_NOTE -->" >> "$OUT_FILE"; fi
done

info ""
info "== done — table appended to: $OUT_FILE =="
cat "$OUT_FILE"
