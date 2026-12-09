#!/usr/bin/env bash
# Regression tests for scripts/bench_compare.sh.
#
# Runs the harness against stub binaries (no model, no build, no AVX2 needed)
# and pins the harness's contracts:
#   * the tg column decodes from a one-token seed (matched cached context)
#   * a sample must match the requested counts and thread count, and its rate
#     must agree with the elapsed time it printed
#   * workloads the binaries cannot measure are rejected before launch: -n 1,
#     -t over MAX_THREADS, counts over the buffer sizes
#   * a llama-bench row that failed validation is never restored from the
#     markdown fallback
#   * --dry-run works with unbuilt binaries
#
# Usage: scripts/tests/bench_compare_test.sh [-v]
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BENCH="$HERE/../bench_compare.sh"
ASM_STUB="$HERE/stub-asm-llm"
LB_STUB="$HERE/stub-llama-bench"
VERBOSE=0
[ "${1:-}" = "-v" ] && VERBOSE=1

PASS=0; FAIL=0
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# the stubs replace both binaries, so the host's SIMD support is irrelevant
export BENCH_SKIP_CPU_CHECK=1

chmod +x "$ASM_STUB" "$LB_STUB" 2>/dev/null || true
: > "$TMP/model.asmbin"
: > "$TMP/model.gguf"

ok()   { PASS=$((PASS+1)); printf 'ok   %s\n' "$1"; }
bad()  { FAIL=$((FAIL+1)); printf 'FAIL %s\n' "$1"; [ -n "${2:-}" ] && printf '     %s\n' "$2"; }

# run <name> <expect-exit 0|1> <needle-in-output|-> [env assignments...] -- <args...>
run_case() {
  local name="$1" want="$2" needle="$3"; shift 3
  local -a envs=() args=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "${1:-}" = "--" ] && shift
  # leading VAR=value items after -- are environment for the run
  while [ $# -gt 0 ] && [[ "$1" == *=* ]]; do envs+=("$1"); shift; done
  args=("$@")
  local out rc
  out=$(env "${envs[@]}" "$BENCH" "${args[@]}" 2>&1); rc=$?
  [ "$VERBOSE" -eq 1 ] && printf '\n--- %s (rc=%s) ---\n%s\n' "$name" "$rc" "$out"
  if [ "$want" = "1" ] && [ "$rc" -ne 1 ]; then bad "$name" "expected exit 1, got $rc"; return; fi
  if [ "$want" = "0" ] && [ "$rc" -ne 0 ]; then bad "$name" "expected exit 0, got $rc"; return; fi
  if [ "$needle" != "-" ]; then
    case "$needle" in
      !*) local nope="${needle#!}"
          if grep -qF -- "$nope" <<<"$out"; then bad "$name" "unexpected text: $nope"; return; fi;;
      *)  if ! grep -qF -- "$needle" <<<"$out"; then bad "$name" "missing expected text: $needle"; return; fi;;
    esac
  fi
  ok "$name"
}

BASE=(-m "$TMP/model.asmbin" -g "$TMP/model.gguf" --asm-bin "$ASM_STUB" --llama-bench "$LB_STUB" --out "$TMP/res")

echo "== range / argument validation (must reject before running) =="
run_case "rejects -n above MAX_GEN_TOKENS"     1 "MAX_GEN_TOKENS"               -- "${BASE[@]}" -n 9000
run_case "rejects -p above MAX_PROMPT_TOKENS"  1 "MAX_PROMPT_TOKENS"            -- "${BASE[@]}" -p 9000
# no hardcoded sequence cap: CTX_MAX_SEQ is a struct offset holding the model's
# own limit, so a 200-token workload must be attempted (the binary, not the
# harness, decides whether the model can hold it)
run_case "allows -p 200 (model decides the window)" 0 "!sample rejected" -- "${BASE[@]}" -p 200 -t 2 -r 1 --no-warmup
# -n 1 emits a rate over zero forward passes (main.asm .decode_done_unfed)
run_case "rejects -n 1 (zero timed forward passes)" 1 "no decode work"  -- "${BASE[@]}" -n 1 -t 2 -r 1 --no-warmup
run_case "rejects -t above MAX_THREADS"        1 "MAX_THREADS"                  -- "${BASE[@]}" -t 128
run_case "rejects a missing model"             1 "asmbin model not found"       -- -m "$TMP/nope" -g "$TMP/model.gguf" --asm-bin "$ASM_STUB" --llama-bench "$LB_STUB"
run_case "rejects a non-executable asm-llm"    1 "not executable"               -- -m "$TMP/model.asmbin" -g "$TMP/model.gguf" --asm-bin "$TMP/nope" --llama-bench "$LB_STUB"

echo "== dry-run without built binaries =="
run_case "dry-run finds no binaries but still prints" 0 "--tokens <1 seed id>" -- -m "$TMP/model.asmbin" -g "$TMP/model.gguf" --dry-run -t 4 -r 2
run_case "dry-run survives a bogus --asm-bin"         0 "not executable (dry-run" -- -m "$TMP/model.asmbin" -g "$TMP/model.gguf" --dry-run -t 4 -r 2 --asm-bin "$TMP/bogus-asm" --llama-bench "$TMP/bogus-lb"
run_case "dry-run prints the prefill workload"        0 "-n 2"                -- -m "$TMP/model.asmbin" -g "$TMP/model.gguf" --dry-run -t 4 -r 2

echo "== happy path =="
OUT=$(env "$BENCH" "${BASE[@]}" -t 4 -r 2 --no-warmup 2>&1); rc=$?
[ "$VERBOSE" -eq 1 ] && printf '%s\n' "$OUT"
TABLE=$(ls -1t "$TMP/res"/bench-compare-*.md 2>/dev/null | head -1)
if [ "$rc" -eq 0 ] && [ -n "$TABLE" ]; then ok "runs to completion and writes a table"; else bad "runs to completion and writes a table" "rc=$rc table=${TABLE:-none}"; fi
# stub decode rate = (64-1)/40ms*1000 = 1575.00 tok/s -> ratio vs llama 85.00 = 18.53
if grep -q '1575.00' "$TABLE" 2>/dev/null; then ok "picks up the asm decode rate"; else bad "picks up the asm decode rate" "$(cat "$TABLE" 2>/dev/null | tail -2)"; fi
if grep -q '18\.53' "$TABLE" 2>/dev/null; then ok "computes the tg ratio"; else bad "computes the tg ratio" "$(grep tg "$TABLE" 2>/dev/null | tail -1)"; fi
# stub prefill rate = 34/12.5ms*1000 = 2720.00 -> ratio vs llama 1200 = 2.27
if grep -q '2720.00' "$TABLE" 2>/dev/null; then ok "picks up the asm prefill rate"; else bad "picks up the asm prefill rate"; fi
if grep -q '2\.27' "$TABLE" 2>/dev/null; then ok "computes the pp ratio"; else bad "computes the pp ratio"; fi
if grep -q '| 4 |' "$TABLE" 2>/dev/null; then ok "row is keyed by the requested thread count"; else bad "row is keyed by the requested thread count"; fi
if [ "$(grep -c '^|' "$TABLE")" -ge 5 ]; then ok "table structure present"; else bad "table structure present"; fi
# the tg workload must be described as a one-token seed, not a PP-token prompt
if grep -q '1-token seed' "$TABLE" 2>/dev/null; then ok "documents the matched tg workload"; else bad "documents the matched tg workload"; fi

echo "== sample validation =="
RES2="$TMP/res2"
env STUB_ASM_TG_COUNT=40 "$BENCH" -m "$TMP/model.asmbin" -g "$TMP/model.gguf" --asm-bin "$ASM_STUB" --llama-bench "$LB_STUB" --out "$RES2" -t 4 -r 1 --no-warmup >/dev/null 2>&1
T2=$(ls -1t "$RES2"/bench-compare-*.md 2>/dev/null | head -1)
if grep -q 'retrying decode with the next seed id' <<<"$(env STUB_ASM_TG_COUNT=40 "$BENCH" "${BASE[@]}" -t 4 -r 1 --no-warmup 2>&1)"; then ok "retries an early (EOS-like) stop with another seed"; else bad "retries an early (EOS-like) stop with another seed"; fi
run_case "rejects a decode run that stopped early"  0 "requested 64 (early EOS stop" -- STUB_ASM_TG_COUNT=40 "${BASE[@]}" -t 4 -r 1 --no-warmup
run_case "rejects a wrong thread count"             0 "requested 4 — sample rejected" -- STUB_ASM_THREADS=3 "${BASE[@]}" -t 4 -r 1 --no-warmup
run_case "rejects a rate that contradicts count/ms" 0 "outside the interval implied by" -- STUB_ASM_RATE_SCALE=1.5 "${BASE[@]}" -t 4 -r 1 --no-warmup
# a short measurement where ms and tok/s are rounded independently must pass
run_case "accepts a rounded short measurement"      0 "!sample rejected" -- STUB_ASM_TG_COUNT=3 STUB_ASM_TG_MS=0.12 STUB_ASM_TG_RATE=16129.03 "${BASE[@]}" -n 3 -t 4 -r 1 --no-warmup
run_case "rejects a crashed asm run"                0 "asm-llm exited 1"           -- STUB_ASM_FAIL=1 "${BASE[@]}" -t 4 -r 1 --no-warmup
run_case "rejects a run with no stats line"         0 "no 'decode' stats line"     -- STUB_ASM_NO_STATS=1 "${BASE[@]}" -t 4 -r 1 --no-warmup
run_case "rejects a wrong prefill count"            0 "prefill reported"           -- STUB_ASM_PP_COUNT=33 "${BASE[@]}" -t 4 -r 1 --no-warmup

echo "== llama-bench validation and fallback =="
run_case "rejects a llama row with wrong threads" 0 "REJECTED for t=4: threads" -- STUB_LB_THREADS=99 "${BASE[@]}" -t 4 -r 1 --no-warmup
run_case "falls back to md when json is unusable" 0 "falling back to markdown"   -- STUB_LB_JSON_BROKEN=1 "${BASE[@]}" -t 4 -r 1 --no-warmup
run_case "falls back to md when the tg row is absent" 0 "no tg row for this workload"             -- STUB_LB_NO_TG=1 "${BASE[@]}" -t 4 -r 1 --no-warmup
run_case "reports n/a when md has no t/s column"  0 "no tg64 baseline"            -- STUB_LB_NO_TG=1 STUB_LB_MD_MISSING=1 "${BASE[@]}" -t 4 -r 1 --no-warmup
run_case "reports n/a when llama-bench fails"     0 "llama-bench FAILED"         -- STUB_LB_FAIL=1 "${BASE[@]}" -t 4 -r 1 --no-warmup

echo "== rejected baselines are never restored from markdown =="
RES4="$TMP/res4"
STUB_LB_THREADS=99 "$BENCH" -m "$TMP/model.asmbin" -g "$TMP/model.gguf" --asm-bin "$ASM_STUB" --llama-bench "$LB_STUB" --out "$RES4" -t 4 -r 1 --no-warmup >/dev/null 2>&1
T4=$(ls -1t "$RES4"/bench-compare-*.md 2>/dev/null | head -1)
if [ -n "$T4" ] && ! grep -qE '1200\.00|85\.00' "$T4"; then
  ok "json-rejected baselines are not resurrected by label matching"
else
  bad "json-rejected baselines are not resurrected by label matching" "$(tail -1 "$T4" 2>/dev/null)"
fi
if [ -n "$T4" ] && awk -F'|' '/^\| 4 \|/ { ok = ($3 ~ /n\/a/) && ($5 ~ /n\/a/) && ($6 ~ /n\/a/) && ($8 ~ /n\/a/) } END{ exit !ok }' "$T4"; then
  ok "baseline and ratio cells stay n/a in the table"
else
  bad "baseline and ratio cells stay n/a in the table" "$(grep '^| 4 |' "$T4" 2>/dev/null)"
fi

echo
printf 'passed %d, failed %d\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ] || exit 1
