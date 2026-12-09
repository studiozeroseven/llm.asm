#!/usr/bin/env bash
# =============================================================================
# bench_compare.sh — reproduce the README "llm.asm vs llama.cpp" CPU decode
# benchmark on ANY machine, and emit a ready-to-paste markdown table.
#
# Answers the standing request in issue #8 ("Request: llama-bench command and
# script for the Q8_0 comparison table") with a script instead of a table:
#   * llama.cpp side:  llama-bench -p 34 -n 64 -r 3 -ngl 0 (avg ± sd from its
#     own repetitions; JSON parsed when python3 is present, markdown table
#     parsed by HEADER COLUMN NAME otherwise)
#   * llm.asm side:    asm-llm --tokens <exact prompt ids> -n 64, one run per
#     repetition, decode tok/s parsed from that repetition's own
#     "[asm-llm] decode :" performance line; mean ± sd computed here with awk
#   * both sides use the SAME prompt token count and generated token count,
#     so the decode (tg) column is directly comparable token-for-token.
#
# Prefill is intentionally NOT scored. Main now carries batched prefill
# (streaming each weight row once per 32-token chunk) and llama.cpp
# batch-prefills through batched GEMM, so a pp number compares two different
# batch shapes rather than two implementations of one workload. The
# decodable claim — "tg tok/s" — is what this table certifies.
#
# Token ids fed to --tokens are deterministic pseudo-random values below
# 149000, inside the Qwen2 vocab; an id past the vocab size still segfaults
# asm-llm instead of erroring out (bounds check wanted upstream).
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
  -r <reps>            repetitions per thread count (default: 3; llama-bench side is done
                       inside one invocation via its own -r)
  --no-warmup          skip the untimed warmup run on the asm side (default: warmup run first,
                       mirrors llama-bench's own internal warmup)
  -p <tokens>          prompt tokens   (default: 34)
  -n <tokens>          generated tokens (default: 64)
  --ngl <n>            llama-bench -ngl override (default: 0, CPU-only as in the README)
  --out <dir>          results directory (default: results/)
  --quick              1 rep per thread count
  --dry-run            print every command that would run, then exit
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
case "${THREADS:-}" in ''|*[!0-9,]*) [ -z "${THREADS:-}" ] || die "-t must be comma-separated integers (got: $THREADS)";; esac

# ---------- preflight ----------
info "== preflight =="
if [ ! -r /proc/cpuinfo ]; then info "cpuinfo unreadable; SIMD not verified"; else
  FLAGS=$(grep -m1 '^flags' /proc/cpuinfo || true)
  for need in avx2 fma f16c; do
    grep -qw "$need" <<<"$FLAGS" || die "CPU lacks $need — both binaries require AVX2+FMA+F16C (see llm.asm README: Haswell/Excavator or newer)"
  done
  info "cpu flags ok: avx2 + fma + f16c"
fi

# ---------- binaries ----------
find_bin() { # $1=name $2=explicit path override $3..=default search dirs
  local name="$1" override="$2"; shift 2
  local -a dirs=("$@")
  if [ -n "$override" ]; then
    if [ -x "$override" ]; then printf '%s' "$override"; return 0; fi
    die "$name: not executable: $override"
  fi
  local d
  for d in "${dirs[@]}"; do
    if [ -x "$d" ]; then printf '%s' "$d"; return 0; fi
    if [ -x "$d/$name" ]; then printf '%s' "$d/$name"; return 0; fi
  done
  command -v "$name" 2>/dev/null || true
}

ASM_EXEC=$(find_bin "asm-llm" "$ASM_BIN" "build/bin/asm-llm" "01-qwen3-inference/build/asm-llm" "build/asm-llm" "llm.asm/build/asm-llm" "../llm.asm/build/asm-llm")
BENCH_EXEC=$(find_bin "llama-bench" "$LLAMA_BENCH" "llama.cpp/build/bin/llama-bench" "build/bin/llama-bench" "../llama.cpp/build/bin/llama-bench")

# --dry-run only prints the commands, so a missing binary is not fatal there:
# substitute the conventional path and say so, instead of aborting before the echo.
if [ "$DRY_RUN" -eq 1 ]; then
  [ -n "$ASM_EXEC" ] || { ASM_EXEC="${ASM_BIN:-build/bin/asm-llm}"; info "asm-llm not found — dry-run will echo $ASM_EXEC"; }
  [ -n "$BENCH_EXEC" ] || { BENCH_EXEC="${LLAMA_BENCH:-llama.cpp/build/bin/llama-bench}"; info "llama-bench not found — dry-run will echo $BENCH_EXEC"; }
fi

[ -n "$ASM_EXEC" ] || die "asm-llm not found — build it or pass --asm-bin <path>"
[ -x "$ASM_EXEC" ] || die "asm-llm not executable: $ASM_EXEC"
[ -n "$BENCH_EXEC" ] || die "llama-bench not found — build it (cmake --build ... --target llama-bench) or pass --llama-bench <path>"
[ -x "$BENCH_EXEC" ] || die "llama-bench not executable: $BENCH_EXEC"
info "asm-llm   : $ASM_EXEC"
info "llama-bench: $BENCH_EXEC"

# ---------- threads ----------
if [ -z "$THREADS" ]; then
  HW=$(nproc 2>/dev/null || grep -c '^processor' /proc/cpuinfo)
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
done
info "threads: ${TLIST[*]}"

# ---------- prompt token ids ----------
# exact-comparable prompt: deterministic pseudo-random token ids, no chat template
# (llama-bench also feeds raw ids). Diversity matters: repetitive ids distort timing.
TOK_IDS=$(awk -v n="$PP" 'BEGIN{
  for (i=0;i<n;i++) {
    id = 1000 + int((i*1103515245 + 73126469) % 148000)
    printf "%s%s", (i ? "," : ""), id
  }
}')
info "prompt: $PP deterministic pseudo-random raw token ids (no template) + $NG generated"

# ---------- output ----------
if [ "$DRY_RUN" -eq 1 ]; then
  info "== dry-run: commands that would execute =="
  for t in "${TLIST[@]}"; do
    if command -v python3 >/dev/null 2>&1; then OOPT=json; else OOPT=md; fi
    info "\$ $BENCH_EXEC -m \"$GGUF\" -p $PP -n $NG -t $t -r $REPS -ngl $NGL -o $OOPT (md fallback)"
    for rep in $(seq "$REPS"); do
      info "\$ $ASM_EXEC -m \"$ASM_MODEL\" --tokens <$PP raw ids> -n $NG -t $t -c $((PP+NG+64))"
    done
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
HW_TOTAL=$(nproc 2>/dev/null || echo '?')
KB_MEM=$(awk '/MemTotal/{print $2}' /proc/meminfo 2>/dev/null || echo 0)
GB_MEM=$(( KB_MEM / 1024 / 1024 ))
KERNEL=$(uname -sr)

{
  echo "| | |"
  echo "|---|---|"
  echo "| CPU | \`$CPU_MODEL\` |"
  echo "| threads (hw) | $HW_TOTAL |"
  echo "| memory | ${GB_MEM} GiB |"
  echo "| kernel | $KERNEL |"
  echo "| models | asm: \`$ASM_MODEL\` — gguf: \`$GGUF\` |"
  echo "| test | $PP prompt tokens, $NG generated, -ngl $NGL, $REPS reps |"
  echo ""
  echo "| Threads | llama.cpp tg$NG tok/s (avg ± sd) | llm.asm tg$NG tok/s (avg ± sd) | llm.asm vs llama.cpp |"
  echo "|---|---|---|---|"
} > "$OUT_FILE"

# ---------- helpers: mean & sd ----------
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

# pull the t/s value for one test label out of a markdown llama-bench table,
# locating the t/s column by HEADER NAME (llama-bench has added columns over time)
lb_md_ts() { # $1=md output  $2=test label (tg<N>)  -> "avg[ sd]" or nothing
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

# normalize "avg[ sd]" -> 2 decimals, or "n/a" when unusable / non-positive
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

# ---------- run ----------
for t in "${TLIST[@]}"; do
  info "== threads=$t =="
  RAW_ASME="$OUTDIR/asm-llm-p${PP}-n${NG}-t${t}.$NOW.log"
  : > "$RAW_ASME"

  # --- llama.cpp (single invocation; -r reps produce avg ± sd) ---
  LB_RAW=""
  HAVE_PY=0
  command -v python3 >/dev/null 2>&1 && HAVE_PY=1
  if [ "$HAVE_PY" -eq 1 ]; then
    LB_CMD=("$BENCH_EXEC" -m "$GGUF" -p "$PP" -n "$NG" -t "$t" -r "$REPS" -ngl "$NGL" -o json)
    info "\$ ${LB_CMD[*]}"
    if LB_JSON=$("${LB_CMD[@]}" 2>>"$RAW_ASME"); then
      LB_RAW=$(printf '%s' "$LB_JSON" | python3 -c '
import json,sys
try:
    rows=json.load(sys.stdin)
except Exception:
    sys.exit(0)
if isinstance(rows, dict):
    rows=[rows]
cand=[r for r in rows if str(r.get("n_gen"))=="'"$NG"'" and str(r.get("n_prompt"))=="0"]
if cand:
    r=cand[-1]
    print(r.get("avg_ts",""), r.get("stddev_ts",""))
' 2>>"$RAW_ASME" || true)
    else
      info "llama-bench json failed for t=$t (see $RAW_ASME); falling back to md"
    fi
  fi
  if [ -z "${LB_RAW// /}" ]; then
    [ "$HAVE_PY" -eq 1 ] && info "no tg$NG row in llama-bench json for t=$t; falling back to md"
    LB_CMD=("$BENCH_EXEC" -m "$GGUF" -p "$PP" -n "$NG" -t "$t" -r "$REPS" -ngl "$NGL" -o md)
    info "\$ ${LB_CMD[*]}"
    if ! LB_MD=$("${LB_CMD[@]}" 2>>"$RAW_ASME"); then
      info "llama-bench FAILED for t=$t (see $RAW_ASME)"
      LB_RAW="n/a"
    else
      LB_RAW=$(lb_md_ts "$LB_MD" "tg$NG")
      [ -n "$LB_RAW" ] || { info "could not parse tg$NG tok/s from llama-bench md (saved $RAW_ASME)"; LB_RAW="n/a"; }
    fi
  fi

  LB_TG=$(norm_ts "${LB_RAW:-n/a}")
  if [ "$LB_TG" = "n/a" ]; then
    LB_VAL="n/a"; LB_SD=""
  else
    LB_VAL=${LB_TG%% *}
    LB_SD=""
    [ "$LB_TG" != "$LB_VAL" ] && LB_SD=${LB_TG#* }
  fi

  # --- llm.asm (untimed warmup run, then one captured run per rep) ---
  AME_TPS=""
  N_OK=0
  AM=("$ASM_EXEC" -m "$ASM_MODEL" --tokens "$TOK_IDS" -n "$NG" -t "$t" -c $((PP+NG+64)))
  if [ "$NO_WARMUP" != "1" ]; then
    info "\$ ${AM[*]}  (warmup, not measured)"
    { printf -- '--- threads=%s warmup (not measured) ---\n' "$t"
      "${AM[@]}" 2>&1 || true
    } >> "$RAW_ASME"
  fi
  for rep in $(seq "$REPS"); do
    info "\$ ${AM[*]}  (rep $rep/$REPS)"
    REP_LOG=$(mktemp "$OUTDIR/.asm-rep-XXXXXX")
    if ! "${AM[@]}" >"$REP_LOG" 2>&1; then
      info "asm-llm FAILED for t=$t rep $rep (see $RAW_ASME)"
      { printf -- '--- threads=%s rep=%s FAILED ---\n' "$t" "$rep"; cat "$REP_LOG"; } >> "$RAW_ASME"
      rm -f "$REP_LOG"
      break
    fi
    # parse THIS repetition only, so a failed/empty run cannot inherit a prior tok/s
    TPS=$(sed -nE 's/^\[asm-llm\] decode[[:space:]]*:[[:space:]]*[0-9]+ tok in [0-9.]+ ms \(([0-9.]+) tok\/s.*$/\1/p' "$REP_LOG" | tail -1)
    { printf -- '--- threads=%s rep=%s ---\n' "$t" "$rep"; cat "$REP_LOG"; } >> "$RAW_ASME"
    rm -f "$REP_LOG"
    if [ -z "$TPS" ] || ! is_num "$TPS"; then
      info "could not parse this repetition's asm decode tok/s (see $RAW_ASME); stopping reps for t=$t"
      break
    fi
    AME_TPS+="$TPS"$'\n'
    N_OK=$((N_OK+1))
  done
  ASME_STATS=$(stats <<<"${AME_TPS:-}")
  ASME_MEAN=${ASME_STATS%% *}
  ASME_SD=${ASME_STATS##* }
  PARTIAL=""
  [ "$N_OK" -lt "$REPS" ] && PARTIAL=" (n=$N_OK/$REPS)"
  if [ "$ASME_MEAN" = "n/a" ]; then AROW="failed"; else AROW="**${ASME_MEAN} ± ${ASME_SD}**$PARTIAL"; fi

  # --- ratio (single calculation, guarded against a zero/absent baseline) ---
  RATIO="n/a"
  if [ "$LB_VAL" != "n/a" ] && [ "$ASME_MEAN" != "n/a" ] \
     && awk -v a="$ASME_MEAN" -v b="$LB_VAL" 'BEGIN{exit !(a+0>0 && b+0>0)}'; then
    RATIO=$(awk -v a="$ASME_MEAN" -v b="$LB_VAL" 'BEGIN{printf "%.2f (%+.1f%%)", a/b, (a/b-1)*100}')
  elif [ "$LB_VAL" = "n/a" ]; then
    info "ratio n/a for t=$t: llama.cpp baseline unavailable"
  fi

  LROW="n/a"
  [ "$LB_VAL" != "n/a" ] && LROW="**$LB_VAL${LB_SD:+ ± $LB_SD}**"
  echo "| $t | $LROW | $AROW | $RATIO |" >> "$OUT_FILE"
  ASHOW="n/a"
  [ "$ASME_MEAN" != "n/a" ] && ASHOW="$ASME_MEAN±$ASME_SD$PARTIAL"
  info "threads=$t  llama.cpp=$LB_VAL${LB_SD:+±$LB_SD}  llm.asm=$ASHOW  => $RATIO  (raw: $RAW_ASME)"
done

info ""
info "== done — table appended to: $OUT_FILE =="
cat "$OUT_FILE"
