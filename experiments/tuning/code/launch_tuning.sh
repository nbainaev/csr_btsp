#!/usr/bin/env bash
# Launch this host's tuning dispatchers under tmux (protocol tuned-navigation-v1).
# Anonymized: interpreter and run-directory roots come from the environment, and no
# host or user identity appears in this file. Exact host commands live in the internal
# run ledger only.
#
# Required environment:
#   TUNE_PYTHON    interpreter with python 3.13.13, numpy==2.3.5, optuna==4.9.0
#   TUNE_RUN_DIR   run-directory root (e.g. <WORKSPACE>/<run-name>)
#   ENCODINGS      comma list of this host's four encodings
# Optional: TRIALS (60), WORKERS (3), LAYOUTS (59310-59317), EPISODES (5000),
#           WARMUP (200), CHECKPOINTS (200,500,1000,2500,5000), TUNE_OUT (tune),
#           TUNE_FIXTURE=1 (adds --fixture; engineering use only, Amendment A4.6)
#
# Amendment A4.8: each tmux session runs its dispatcher with exec and output
# redirection, no pipe and no tee: 1 tmux server + 4 dispatchers + 12 workers = 17
# processes per host at the scientific setting.
set -euo pipefail
: "${TUNE_PYTHON:?set TUNE_PYTHON}"
: "${TUNE_RUN_DIR:?set TUNE_RUN_DIR}"
: "${ENCODINGS:?set ENCODINGS to the four encodings of this host}"
CODE_DIR="$(cd "$(dirname "$0")" && pwd)"
TRIALS="${TRIALS:-60}"
WORKERS="${WORKERS:-3}"
LAYOUTS="${LAYOUTS:-59310-59317}"
EPISODES="${EPISODES:-5000}"
WARMUP="${WARMUP:-200}"
CHECKPOINTS="${CHECKPOINTS:-200,500,1000,2500,5000}"
TUNE_OUT="${TUNE_OUT:-tune}"
FIXTURE_FLAG="${TUNE_FIXTURE:+--fixture}"
mkdir -p "$TUNE_RUN_DIR/logs" "$TUNE_RUN_DIR/tmp"
export TMUX_TMPDIR="$TUNE_RUN_DIR/tmp"
SOCKET="tuned_nav_v1"
for ENCODING in ${ENCODINGS//,/ }; do
  if tmux -L "$SOCKET" has-session -t "tune_$ENCODING" 2>/dev/null; then
    echo "session tune_$ENCODING already exists; refusing to duplicate" >&2
    exit 3
  fi
done
for ENCODING in ${ENCODINGS//,/ }; do
  tmux -L "$SOCKET" new-session -d -s "tune_$ENCODING" \
    "exec nice -n 10 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
'$TUNE_PYTHON' '$CODE_DIR/tuned_study.py' --code-root '$CODE_DIR' tune $FIXTURE_FLAG \
--run '$TUNE_RUN_DIR/$TUNE_OUT' --encodings '$ENCODING' --layouts '$LAYOUTS' \
--trials '$TRIALS' --workers '$WORKERS' --episodes '$EPISODES' --warmup '$WARMUP' \
--checkpoints '$CHECKPOINTS' > '$TUNE_RUN_DIR/logs/tune_${TUNE_OUT##*/}_$ENCODING.log' 2>&1"
  echo "launched session tune_$ENCODING"
done
tmux -L "$SOCKET" list-sessions
