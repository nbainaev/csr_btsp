# Locked navigation and recurrent transfer, 1 January 2027

Run this directory intact. The audited Python and C++ sources are unchanged. In the eight selection records, local storage prefixes have been removed from the paths to the trial and study files. The selected parameters, trial numbers and values are unchanged. The public SOURCE.sha256 describes these copies. Each selection follows a separate 60-trial Optuna study. This harness performs no hyperparameter search.

Requirements are Python 3.12 or later, NumPy (the invoking PI records the pinned version), and g++ with C++17 and OpenMP SIMD support. No Optuna, BLAS worker pool, or network access is needed. The archived compiler flags are `-std=c++17 -O3 -march=native -fopenmp-simd -shared -fPIC`. Both compilation commands and compiled library hashes are written to `kernels/build.json`.

Run the engineering fixture through the actual entry point in a new output directory on the authorized host:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -B study.py fixture --out /path/to/unique-fixture --workers 1
```

Only after fixture and independent review, the authorized frozen execution command is:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -B study.py production --out /path/to/unique-production --workers 12 \
  --confirm-production CSR-20270101-FROZEN
```

The fixture exercises every arm on one grid and one graph (seeds 67001 and 67002), with four warm-up and 25 policy episodes and eight donor training paths. Encoder, evaluation and probe sizes stay unchanged except for the donor evaluation bank (three paths). Production uses 16 grid seeds 67100–67115 and 16 graph seeds 67200–67215. All fits use 5,000 episodes, with 200 warm-up and the five archived evaluation checkpoints. Graphs are the union of two independently drawn, edge-disjoint Hamiltonian cycles with forward/reverse actions. An explicit production release token and a fresh output directory are required. The coordinator and workers remain within a thirteen-process numerical job budget, excluding tmux and shell. Output is printed when each root finishes. Stop on any failure and retain its partial directory. Do not retry in place.

## Output format

- `manifest.json`: exact source hashes, mode, task roots, selected settings, invocation, thread limits, environment, process ID and start time.
- `kernels/build.json`: compiler version, compilation commands and shared-library hashes.
- `{grid,graph}/seed_N/data.json`: root metadata, graph cycles where applicable, hashes of all generated arrays, and the compressed data receipt metadata. Training starts/uniforms are recorded by hash and can be regenerated from the historical streams.
- `{grid,graph}/seed_N/data.npz`: `layout`, `destinations`, `encoder_states`, `encoder_cues`, `encoder_actions`, `probe_states`, `probe_cues`, `probe_actions`, `evaluation_starts`, `evaluation_uniforms`.
- `{grid,graph}/seed_N/ARM/result.json`: archived `run_tuned` metrics in `scores`, `training`, `updates`, per-component timing, settings in `config`, initial/final/checkpoint parameter hashes, training tape hashes, recurrent norms, and evaluation receipt hashes. Transfer arms have `frozen_recurrent=true`. `scores` keys are checkpoint episode numbers encoded as strings.
- `{grid,graph}/seed_N/ARM/evaluation.npz`: `feature_table`, plus `checkpoint_E_actions`, `checkpoint_E_steps`, `checkpoint_E_hits`, `checkpoint_E_returns`, `checkpoint_E_collisions`, `checkpoint_E_probe_totals` for each checkpoint E. Probe totals hold the path's summed NLL and correct-cue count. Reconstruct each latent trajectory from the root evaluation start, destination table and action tape. Padded action slots are 255. Files are read back and array hashes checked before their receipt is written.
- `grid/seed_N/donor.json`: donor seed N+30000, source phase, source fit metadata, training/encoder/evaluation path hashes, source accuracy and loss, final parameter hashes and donor norm. No source episode trajectories or fitted weight arrays are retained.
- `{grid,graph}/seed_N/finished.json`: completed arm names, encoder checks, frozen transfer checks (grid only) and root wall time. Root completion requires all arms. `finished.json` at run root is written only after all expected roots finish and source integrity is rechecked.

Arm names are the eight historical encoding names and `shuffled_pair_count_matched`, `gaussian_norm_matched_pair_settings`, each using the archived `pair_count` settings exactly. Two additional grid arms are `transfer_learned_frozen` and `transfer_matched_random_frozen`. Both receive the target pair-count lookup, identical fresh target input/output weights and biases, pristine heads, tapes and pair-count config. Their sole initialization difference is a frozen recurrent matrix. The learned core comes from an independently seeded source grid fitted by the legacy supervised schedule, and the control core is the fresh target recurrent draw rescaled to its donor norm. The archived kernel resets hidden states and traces each episode. During target training its recurrent updates are disabled from the first call. Initial and checkpoint recurrent hashes and all other initial parameter hashes are verified.
