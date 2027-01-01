#!/usr/bin/env bash
# Build the HOST_B environment inside the run directory with uv (anonymized:
# every path is derived from TUNE_RUN_DIR; nothing outside it is touched).
# Pins: CPython 3.13.13, numpy==2.3.5, optuna==4.9.0.
set -euo pipefail
: "${TUNE_RUN_DIR:?set TUNE_RUN_DIR}"
ENVROOT="$TUNE_RUN_DIR/env"
for directory in python uvcache xdgcache tmp; do
  if [ -e "$ENVROOT/$directory" ]; then
    echo "refusing to reuse existing $ENVROOT/$directory" >&2
    exit 3
  fi
  mkdir -p "$ENVROOT/$directory"
done
export UV_PYTHON_INSTALL_DIR="$ENVROOT/python"
export UV_CACHE_DIR="$ENVROOT/uvcache"
export XDG_CACHE_HOME="$ENVROOT/xdgcache"
export TMPDIR="$ENVROOT/tmp"
uv venv --python 3.13.13 "$ENVROOT/venv"
uv pip install --python "$ENVROOT/venv/bin/python" numpy==2.3.5 optuna==4.9.0
"$ENVROOT/venv/bin/python" -V
uv pip freeze --python "$ENVROOT/venv/bin/python" > "$ENVROOT/pip-freeze.txt"
echo "environment ready: $ENVROOT/venv/bin/python"
