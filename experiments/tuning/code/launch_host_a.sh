#!/usr/bin/env bash
# HOST_A tuning launch (anonymized wrapper). Exact host identity lives in the
# internal command ledger only.
set -euo pipefail
export ENCODINGS="${ENCODINGS:-cue_count,pair_count,cue_presence,pair_presence}"
exec "$(cd "$(dirname "$0")" && pwd)/launch_tuning.sh"
