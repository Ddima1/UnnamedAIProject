#!/usr/bin/env bash
#
# check-all.sh — one command that checks the repo still builds and its test sets still make sense.
#
# WHAT IT CHECKS (each step prints OK / FAIL; the script exits 1 if any step failed):
#   1. Shell    : `bash -n` on every tracked *.sh file (syntax only, nothing is run).
#   2. Python   : every tracked *.py file compiles (syntax only; nothing is imported or run,
#                 and no __pycache__ is written). The test sets' buggy.py files are left out: some
#                 have planted syntax errors on purpose, and step 4 checks them instead.
#   3. Rust     : `cargo test` in serve-rs/ (builds it and runs its tests); with --desktop also
#                 `cargo check` in desktop/ (needs the Tauri system libraries, see CLAUDE.md).
#   4. Test sets: for each of the 40 problems in ml/training/grpo_testsets/, the solution must pass
#                 every test and the buggy file must fail at least one. A solution that fails means
#                 the test set is broken; a buggy file that passes means its planted bug isn't
#                 caught, so GRPO would reward the model for returning it unchanged.
#                 These run on the host with gcc and python3, like the commands in CLAUDE.md: the
#                 files are the repo's own, not model output (model code only ever runs in Docker).
#
# USAGE:
#   chmod +x scripts/check-all.sh
#   ./scripts/check-all.sh                 # everything except desktop/
#   ./scripts/check-all.sh --desktop       # also cargo check desktop/
#   ./scripts/check-all.sh --no-cargo      # skip Rust (e.g. on GPUServer, which has no cargo)
#   ./scripts/check-all.sh --no-testsets   # skip the 40 test sets (the slowest step, ~1 min)
#
# A step whose tool is missing (no cargo, gcc or python3) is reported as SKIP, not FAIL.

set -uo pipefail   # NOT -e: keep going after a failed step so the report is complete

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "$SCRIPT_DIR/.." && pwd)"   # repo root from this script's location
TESTSETS="$PROJECT/ml/training/grpo_testsets"

DO_CARGO=1; DO_DESKTOP=0; DO_TESTSETS=1
for arg in "$@"; do
  case "$arg" in
    --desktop)     DO_DESKTOP=1 ;;
    --no-cargo)    DO_CARGO=0 ;;
    --no-testsets) DO_TESTSETS=0 ;;
    -h|--help)     sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "[warn] unknown flag ignored: $arg" ;;
  esac
done

FAILED=()                      # names of the steps that failed, for the summary
TMP="$(mktemp -d)"             # compiled test binaries go here, never into the repo
trap 'rm -rf "$TMP"' EXIT

ok()   { printf '  OK    %s\n' "$1"; }
bad()  { printf '  FAIL  %s\n' "$1"; FAILED+=("$1"); }
skip() { printf '  SKIP  %s\n' "$1"; }

cd "$PROJECT" || exit 1

# ---------------------------------------------------------------- 1. shell
echo "== shell (bash -n)"
n=0; nbad=0
while IFS= read -r f; do
  n=$((n + 1))
  out="$(bash -n "$f" 2>&1)" || { nbad=$((nbad + 1)); bad "bash -n $f"; printf '%s\n' "$out" | sed 's/^/        /'; }
done < <(git ls-files '*.sh')
[ "$nbad" -eq 0 ] && ok "$n shell scripts parsed"

# ---------------------------------------------------------------- 2. python
echo "== python (compile)"
if command -v python3 >/dev/null 2>&1; then
  # compile() checks syntax like py_compile does, without writing __pycache__ files.
  out="$(git ls-files '*.py' | grep -v '/grpo_testsets/.*/buggy\.py$' | python3 -c '
import sys
bad = 0
files = [line.strip() for line in sys.stdin if line.strip()]
for path in files:
    try:
        compile(open(path, encoding="utf-8").read(), path, "exec")
    except (SyntaxError, ValueError) as e:
        bad += 1
        print(f"{path}: {e}")
print(f"{len(files)} files, {bad} with errors")
sys.exit(1 if bad else 0)
' 2>&1)"
  rc=$?
  if [ "$rc" -eq 0 ]; then ok "$(printf '%s\n' "$out" | tail -1)"
  else bad "python compile"; printf '%s\n' "$out" | sed 's/^/        /'; fi
else
  skip "python compile (no python3)"
fi

# ---------------------------------------------------------------- 3. rust
echo "== rust"
if [ "$DO_CARGO" -eq 0 ]; then
  skip "cargo (--no-cargo)"
elif ! command -v cargo >/dev/null 2>&1; then
  skip "cargo (not installed)"
else
  if out="$(cd serve-rs && cargo test --quiet 2>&1)"; then
    ok "serve-rs: cargo test ($(printf '%s\n' "$out" | grep -Eo '[0-9]+ passed' | awk '{s+=$1} END {print s+0}') tests passed)"
  else
    bad "serve-rs: cargo test"; printf '%s\n' "$out" | tail -20 | sed 's/^/        /'
  fi
  if [ "$DO_DESKTOP" -eq 1 ]; then
    if out="$(cd desktop && cargo check --quiet 2>&1)"; then ok "desktop: cargo check"
    else bad "desktop: cargo check"; printf '%s\n' "$out" | tail -20 | sed 's/^/        /'; fi
  fi
fi

# ---------------------------------------------------------------- 4. test sets
# "passed total" from a harness's "<tag> SUMMARY <passed> <total>" line; empty if there is none
# (the harness itself crashed or didn't compile).
summary() { awk '$2 == "SUMMARY" { print $3, $4 }' | tail -1; }

# check_problem LANG DIR: prints nothing if the solution passes everything and the buggy file
# fails something, otherwise one line saying what is wrong.
check_problem() {
  local lang="$1" dir="$2" sol bug
  if [ "$lang" = c ]; then
    sol="$( cd "$dir" && gcc -std=c11 -w tests.c -o "$TMP/sol" 2>/dev/null && timeout 120 "$TMP/sol" | summary )"
    bug="$( cd "$dir" && gcc -std=c11 -w -DCANDIDATE='"buggy.c"' tests.c -o "$TMP/bug" 2>/dev/null \
            && timeout 120 "$TMP/bug" | summary )"
  else
    sol="$( cd "$dir" && PYTHONDONTWRITEBYTECODE=1 timeout 120 python3 tests.py | summary )"
    bug="$( cd "$dir" && CANDIDATE=buggy.py PYTHONDONTWRITEBYTECODE=1 timeout 120 python3 tests.py | summary )"
  fi
  local sp st bp bt
  read -r sp st <<< "$sol"; read -r bp bt <<< "$bug"
  if [ -z "$sol" ]; then echo "solution didn't compile or crashed the harness"
  elif [ "$sp" != "$st" ]; then echo "solution passes only $sp/$st"
  elif [ -n "$bug" ] && [ "$bp" = "$bt" ]; then echo "buggy file passes all $bt tests (planted bug not caught)"
  fi   # an empty $bug (buggy C that doesn't compile) still counts as failing
}

echo "== grpo test sets (solution passes all, buggy fails some)"
if [ "$DO_TESTSETS" -eq 0 ]; then
  skip "test sets (--no-testsets)"
else
  for lang in c python; do
    tool=gcc; [ "$lang" = python ] && tool=python3
    if ! command -v "$tool" >/dev/null 2>&1; then skip "$lang test sets (no $tool)"; continue; fi
    n=0; nbad=0
    for dir in "$TESTSETS/$lang"/[0-9][0-9]_*/; do
      dir="${dir%/}"; n=$((n + 1))
      problem="$(check_problem "$lang" "$dir")"
      if [ -n "$problem" ]; then nbad=$((nbad + 1)); bad "$lang/$(basename "$dir"): $problem"; fi
    done
    [ "$nbad" -eq 0 ] && ok "$lang: $n problems"
  done
fi

# ---------------------------------------------------------------- summary
echo
if [ "${#FAILED[@]}" -eq 0 ]; then
  echo "All checks passed."
  exit 0
fi
echo "${#FAILED[@]} check(s) failed:"
printf '  - %s\n' "${FAILED[@]}"
exit 1
