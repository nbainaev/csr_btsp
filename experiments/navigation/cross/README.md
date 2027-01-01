# Crossed comparison of four fixed settings

Execute `cross.py` from this directory using the unchanged adjacent `../sol` scaffold. The dependency and compiler requirements are those of that scaffold. No source fitting, transfer, or tuning is invoked. Use a fresh path for each run.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -B cross.py fixture --out /path/to/unique-fixture --workers 1 --sol-source ../sol
```

After fixture and independent pre-run review:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -B cross.py production --out /path/to/unique-production --workers 12 \
  --sol-source ../sol --confirm-production CSR-CROSS-20270101-v1
```

The fixture crosses all 16 encoding and settings combinations on each of two roots, with checkpoints 4 and 29. Production contains 32 distinct roots and 512 fits with checkpoints 200, 500, 1000, 2500 and 5000. For each root the settings blocks and encodings are cue_count, cue_presence, pair_count and pair_presence. Arm names follow `<encoding>__<settings_source>`. The four configs are the original unrounded selection records checked by `sol.selections()`.

The per-arm `result.json`, `evaluation.npz`, root `data.json` and `data.npz` use exactly the preceding scaffold's documented receipt schema. A root's `finished.json` adds `arm_checks` mapping every arm to its encoding, settings source, window, feature-table digest and result file digest. It includes a shared initialization hash bundle, shared-data check and encoder metadata for the three distinct selected windows. The wrapper checks every fit's exact configuration, budget, trainable recurrent mode, initial weights, table hash and unchanged base data. The inherited receipt writer reopens compressed arrays and checks hashes; `result.json` rejects nonfinite JSON numbers. The root must contain all 16 arm directories. `manifest.json` identifies the full crossing, selected settings, exact `cross.py` and protocol file digests, and the verified source manifest of `sol`. The run-level `finished.json` is written only after all expected roots and arms complete and after rechecking these source identities. Independent replay and reductions belong to the PI. No statistical aggregation is done by the wrapper.
