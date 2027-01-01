# Tuned navigation study — harness README (protocol tuned-navigation-v1)

Anonymized operational guide. Hosts are named HOST_A and HOST_B, the interpreter and
run-directory roots come from environment variables, and no absolute home paths appear
here. Exact commands with real host names and paths are recorded in the internal run
ledger (`commands.txt`) and the internal handoff, not in this file.

## Snapshot layout

    archived/                    byte-identical copy of the archived study code (read-only)
    tuned_control.py             parameterized joint-mode harness (default column is bit-identical)
    tuned_study.py               single entry point (subcommands listed below)
    protocol-tuned-navigation-v1.anonymized.md   shipped protocol copy (substitutions listed inside)
    SOURCE.sha256                SHA-256 manifest of this snapshot; verified before every run
    launch_tuning.sh             starts the per-encoding dispatcher tmux sessions
    launch_host_a.sh / launch_host_b.sh   thin wrappers with this host's encoding list
    setup_env_host_b.sh          builds the HOST_B environment with uv inside the run directory

Deployment rule: the whole snapshot directory is copied as-is to `<run>/code/` on each
host and never edited in place; `tuned_study.py` refuses to run when `SOURCE.sha256`
does not match the deployed files.

## Environment variables

    TUNE_PYTHON    interpreter with python 3.13.13, numpy==2.3.5, optuna==4.9.0
    TUNE_RUN_DIR   run-directory root, e.g. <WORKSPACE>/<run-name> (created on demand)
    ENCODINGS      comma list for launch_tuning.sh (wrappers set it)
    TUNE_OUT       output subdirectory under TUNE_RUN_DIR for the dispatcher run (default tune)
    TUNE_FIXTURE   set to 1 to pass --fixture (engineering mode; see below)

All commands below are run with `nice -n 10` and single numerical threads
(`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, enforced by the code).
Per Amendment A4.8 the launcher starts each dispatcher with `exec` and output
redirection, so one tmux server plus four dispatchers plus twelve workers equals
17 processes per host at the scientific setting.

## Guards and fixture mode (Amendment A4.6)

Without `--fixture`, `tune`, `select`, `dev-default`, `evaluate`, `analyze` and
`readback` are scientific: they require exactly the protocol seed sets, the full
budget (5000 episodes, warm-up 200, checkpoints 200,500,1000,2500,5000), all eight
encodings where applicable, at least 50 COMPLETE trials from a completed study for
`select`, and they refuse the fixture seed block. With `--fixture` the same command
logic runs under the fixture seed block 59000-59003 with reduced budgets, refuses
every protocol seed, requires a `*fixture*` output path, and stamps every record
with `"mode": "fixture"`. Smoke runs stamp `"mode": "smoke"`. A study that stopped
at the failure cap writes `STOPPED.json` and can never be resumed or selected from.

## 0. Environment (HOST_B only; HOST_A uses the existing pinned interpreter)

    bash setup_env_host_b.sh                      # after: export TUNE_RUN_DIR=...
    export TUNE_PYTHON="$TUNE_RUN_DIR/env/venv/bin/python"

HOST_A: `export TUNE_PYTHON=<existing project interpreter>` (recorded internally).

## 1. Engineering selftest (each host)

    "$TUNE_PYTHON" "$TUNE_RUN_DIR/code/tuned_study.py" --code-root "$TUNE_RUN_DIR/code" \
        selftest --out "$TUNE_RUN_DIR/prerun/selftest"

Checks config bounds, bitwise schedule identity at the default column, GAE and Adam
anchors, Student-t anchors, encoder tables at window lengths 3 and 5, and the manifest
guard. Uses deterministic synthetic arrays only; no protocol layout seed is touched.

## 2. Equivalence gate (each host, protocol Section 8)

Archived reference runs (12 arms each, new output directories):

    cd "$TUNE_RUN_DIR/code/archived" && "$TUNE_PYTHON" prototype_control.py smoke \
        --seed 9900 --out "$TUNE_RUN_DIR/prerun/eq_archived_smoke_9900"
    cd "$TUNE_RUN_DIR/code/archived" && "$TUNE_PYTHON" prototype_control.py full \
        --seed 9910 --out "$TUNE_RUN_DIR/prerun/eq_archived_full_9910"

Harness at the default column for the eight joint arms, then comparison:

    "$TUNE_PYTHON" "$TUNE_RUN_DIR/code/tuned_study.py" --code-root "$TUNE_RUN_DIR/code" \
        equivalence --archived-run "$TUNE_RUN_DIR/prerun/eq_archived_smoke_9900" \
        --out "$TUNE_RUN_DIR/prerun/eq_tuned_smoke_9900"
    "$TUNE_PYTHON" "$TUNE_RUN_DIR/code/tuned_study.py" --code-root "$TUNE_RUN_DIR/code" \
        equivalence --archived-run "$TUNE_RUN_DIR/prerun/eq_archived_full_9910" \
        --out "$TUNE_RUN_DIR/prerun/eq_tuned_full_9910"

Any difference above 1e-9 exits with status 2 and fails the gate. Long runs belong in
tmux; see the internal command ledger for the exact tmux invocations used.

Host-to-host comparison (run on the host holding both arrays):

    "$TUNE_PYTHON" tuned_study.py --code-root ... compare-hosts \
        --run-a <host A equivalence dir> --run-b <host B equivalence dir> \
        --out <new comparison dir>

## 3. Engineering smoke (each host, seed 59000)

    "$TUNE_PYTHON" tuned_study.py --code-root "$TUNE_RUN_DIR/code" smoke \
        --out "$TUNE_RUN_DIR/prerun/smoke_59000"

Runs two encodings, three trials, two concurrent workers through the same dispatcher
path as the real run (60 episodes, warm-up 20, checkpoint 60), then select, analyze
(--smoke), readback, the rerun-refusal lifecycle check, and a file inventory.
`smoke_report.json` has the verdict; status 1 on any failure.

## 4. Timing (each host, seed 9900)

    "$TUNE_PYTHON" tuned_study.py --code-root "$TUNE_RUN_DIR/code" timing \
        --out "$TUNE_RUN_DIR/prerun/timing_pair_count"

One full-budget (5000 episodes) default run of `pair_count`; prints and stores the
projection of the tuning stage for three workers per encoding and states plainly
whether it exceeds four hours.

## 5. Tuning launch (after the independent pre-run gate)

    bash launch_host_a.sh    # on HOST_A, after export TUNE_PYTHON=... and TUNE_RUN_DIR=...
    bash launch_host_b.sh    # on HOST_B

Each host runs four encodings, one dispatcher plus three workers each (16 compute
processes per host), tmux socket and all caches inside `$TUNE_RUN_DIR`. The dispatcher
verifies `SOURCE.sha256`, records failing trials as FAIL, stops after more than ten
failures, extends the study until 50 COMPLETE trials if needed, and writes
`trials_export.csv` and `tune_summary.json` per encoding.

## 6. Selection

    "$TUNE_PYTHON" tuned_study.py --code-root "$TUNE_RUN_DIR/code" select \
        --run "$TUNE_RUN_DIR/tune"

Writes `selection.json` per encoding (smallest COMPLETE objective, ties to the smaller
trial number) and prints its SHA-256. Run before any held-out evaluation.

## 7. Final evaluation (protocol Section 7: all fits on HOST_A)

    "$TUNE_PYTHON" tuned_study.py --code-root "$TUNE_RUN_DIR/code" evaluate \
        --run "$TUNE_RUN_DIR/eval" --selections "$TUNE_RUN_DIR/tune"

Default and selected settings for all eight encodings on the held-out layouts plus the
default on the development layouts (576 runs), up to 16 concurrent workers, final trip
tapes stored. `dev-default` runs the development part on its own if needed.

## 8. Analysis

    "$TUNE_PYTHON" tuned_study.py --code-root "$TUNE_RUN_DIR/code" analyze \
        --eval-dir "$TUNE_RUN_DIR/eval" --out "$TUNE_RUN_DIR/analyze"

Per-layout long table, T1/T2/T3 and the specific pair-count contrast with marginal 95%
Student intervals for held-out A, held-out B and the union, and the pre-registered
reading of T2.

## 9. Readback

    "$TUNE_PYTHON" tuned_study.py --code-root "$TUNE_RUN_DIR/code" readback \
        --paths "$TUNE_RUN_DIR/eval/*/*/layout_*.json" --out "$TUNE_RUN_DIR/readback"

Independent recomputation of trip length, success and discounted return from the stored
action tapes, starts and the destination table, compared against the reported metrics.

## Stop conditions (protocol Section 9)

Nonfinite values, a source-hash change, a failed readback, a process-budget overrun, or
a failed-trial cap abort with nonzero status; failed trials and runs are retained.
