#!/bin/sh
# One attempt of the A2 validation gate, logged (protocol A2).
# Usage: sh run_gate.sh <harness_dir> <model_dir> <prompts_json> <log_dir>
# Every attempt is appended, with its full output and exit code, to <log_dir>/gate_attempts.log.
# Exit 0 = PASS: writes <log_dir>/gate_pass.json; the main run may start only if that file exists.
# Exit 1 = FAIL (the gate printed its result with "pass": false): the experiment is void; writes <log_dir>/gate_void.json.
# Exit 2 = NOT EVALUATED (exit 2, a crash, an OOM kill, or no result line): not a pass. Fix the environment, run again.
set -u
H=$1 M=$2 P=$3 L=$4
mkdir -p "$L"
LOG="$L/gate_attempts.log"
[ -e "$L/gate_void.json" ] && { echo "gate already FAILED: experiment void"; exit 1; }
N=$(( $(grep -c '^=== begin attempt' "$LOG" 2>/dev/null || echo 0) + 1 ))
OUT="$L/gate_attempt_$N.out"
{
  echo "=== begin attempt $N $(date +%Y-%m-%dT%H:%M:%S%z)"
  echo "threads OPENBLAS=${OPENBLAS_NUM_THREADS:-unset} OMP=${OMP_NUM_THREADS:-unset} MKL=${MKL_NUM_THREADS:-unset}"
  echo "python $(command -v python)"
} >> "$LOG"
python -I "$H/tests/validate_real.py" "$H" "$M" "$P" > "$OUT" 2>&1
RC=$?
cat "$OUT" >> "$LOG"
echo "=== attempt $N exit $RC" >> "$LOG"
J=$(tail -n 1 "$OUT")
# A result exists only if the gate printed its JSON line; a crash (traceback, OOM kill) is NOT EVALUATED.
V=$(printf '%s' "$J" | python -I -c 'import json,sys
try: d = json.loads(sys.stdin.read()); print("pass" if d["pass"] is True else "fail" if d["pass"] is False else "none")
except Exception: print("none")')
if [ "$RC" = 0 ] && [ "$V" = pass ]; then RC=0; VERD=PASS
elif [ "$RC" = 1 ] && [ "$V" = fail ]; then RC=1; VERD=FAIL
else RC=2; VERD=NOT-EVALUATED; fi
echo "=== attempt $N verdict $VERD" >> "$LOG"
case $RC in
  0) printf '%s\n' "$J" > "$L/gate_pass.json"; echo "GATE PASS (attempt $N)";;
  1) printf '%s\n' "$J" > "$L/gate_void.json"; echo "GATE FAIL (attempt $N): experiment void";;
  *) echo "GATE NOT EVALUATED (attempt $N, exit $RC): not a pass; fix the environment and rerun";;
esac
exit $RC
