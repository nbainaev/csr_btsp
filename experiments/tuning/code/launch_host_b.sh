#!/usr/bin/env bash
# HOST_B tuning launch (anonymized wrapper). Exact host identity lives in the
# internal command ledger only.
set -euo pipefail
export ENCODINGS="${ENCODINGS:-raw,shuffled_pair_count,bernoulli_half,gaussian_norm_matched}"
exec "$(cd "$(dirname "$0")" && pwd)/launch_tuning.sh"
