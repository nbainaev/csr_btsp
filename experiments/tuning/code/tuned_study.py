"""Single entry point for protocol tuned-navigation-v1.

Subcommands
    selftest      deterministic engineering invariants (schedule bit-identity,
                  GAE/optimizer anchors, Student-t anchors, manifest guard).
    equivalence   run the harness at the default column for the eight joint
                  arms and compare bit-for-bit against an archived
                  ``prototype_control.py`` run directory (gate, protocol
                  Section 8).
    compare-hosts compare two equivalence run directories (host interchange).
    tune          per-encoding Optuna dispatcher (SQLite storage, TPESampler
                  seed 0, n_startup_trials 10, no pruning, ask/tell, workers
                  as subprocesses of this entry point).
    select        write selection.json (smallest COMPLETE objective, ties to
                  the smaller trial number) and print its SHA-256.
    dev-default   default setting on development layouts, all encodings.
    evaluate      default and selected settings on held-out layouts plus the
                  default on development layouts, with final trip tapes.
    analyze       per-layout long table, every protocol Section 7 estimand
                  with marginal 95% Student intervals, and the
                  pre-registered reading of T2.
    readback      independent recomputation of trip length, success and
                  discounted return from stored action tapes and starts.
    smoke         tiny engineering pass through the dispatcher path plus
                  select/analyze/readback and lifecycle refusal checks.
    run-trial     hidden worker used by tune/evaluate/dev-default.

Seeds are confined to the protocol splits: engineering 9900/9910/59000,
development 59310-59317, held-out A 9910-9925, held-out B 59410-59425
(protocol Section 5, with Amendment A2 for the engineering use of 9910).
"""

import argparse
import csv
import glob as globlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

import tuned_control as tc
import prototype_control as pc
import prototype_transfer as legacy
import transfer_assay as transfer
from assay import grid as env_grid


VERSION = "tuned-navigation-v1"
CODE_ROOT = Path(__file__).resolve().parent
THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
ENGINEERING_SEEDS = (9900, 9910, 59000)
DEVELOPMENT_SEEDS = tuple(range(59310, 59318))
HELDOUT_A_SEEDS = tuple(range(9910, 9926))
HELDOUT_B_SEEDS = tuple(range(59410, 59426))
# Fixture-only seed block (PI decision, TN1-build2): used exclusively with --fixture
# under prerun/fixture_* directories; never by a scientific command, never by the
# archived designs, and disjoint from every protocol split.
FIXTURE_SEEDS = tuple(range(59000, 59004))
PROTOCOL_SEEDS = frozenset(DEVELOPMENT_SEEDS) | frozenset(HELDOUT_A_SEEDS) | frozenset(HELDOUT_B_SEEDS)
PROTOCOL_EPISODES, PROTOCOL_WARMUP = 5000, 200
PROTOCOL_CHECKPOINTS = (200, 500, 1000, 2500, 5000)
ARCHIVED_DESIGN_CHECKPOINTS = {"smoke": (4, 29, 54), "full": (200, 500, 1000, 2500, 5000)}
DATA_ARRAY_NAMES = ("layout", "destinations", "encoder_states", "encoder_cues", "encoder_actions",
                    "probe_states", "probe_cues", "probe_actions", "training_starts",
                    "training_uniforms", "evaluation_starts", "evaluation_uniforms")
TRIALS_PER_ENCODING = 60
MIN_COMPLETE_TRIALS = 50
FAILURE_CAP = 10
TUNE_WORKERS_DEFAULT = 3          # PI amendment: 1 dispatcher + 3 workers per encoding
EVALUATE_WORKERS_DEFAULT = 16
OUTCOMES = ("mean_steps", "accuracy_pct", "success", "discounted_return")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dump_atomic(path, values, *, overwrite=False):
    path = Path(path)
    require(overwrite or not path.exists(), f"Refusing to overwrite {path}")
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8") as file:
        json.dump(values, file, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, path)


def parse_ints(spec):
    seeds = []
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            low, high = part.split("-")
            require(low.isdigit() and high.isdigit(), f"Bad range {part}")
            seeds.extend(range(int(low), int(high) + 1))
        else:
            require(part.isdigit(), f"Bad seed {part}")
            seeds.append(int(part))
    require(len(seeds) == len(set(seeds)), "Duplicate seeds in specification")
    return sorted(seeds)


def parse_encodings(spec):
    names = tuple(part for part in str(spec).split(",") if part)
    require(names, "No encodings given")
    for name in names:
        require(name in tc.ENCODERS, f"Unknown encoding {name}")
    return names


def verify_manifest(code_root):
    manifest = Path(code_root) / "SOURCE.sha256"
    require(manifest.exists(), f"Missing source manifest {manifest}")
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        path = Path(code_root) / name
        require(path.exists(), f"Missing snapshot file {path}")
        require(sha256_file(path) == digest, f"Source snapshot changed: {name}")
    return sha256_file(manifest)


def worker_environment():
    environment = dict(os.environ)
    environment.update(THREAD_ENV)
    return environment


def require_protocol_budget(episodes, warmup, checkpoints):
    """Amendment A4.6: scientific commands run only the full frozen budget."""
    require(episodes == PROTOCOL_EPISODES and warmup == PROTOCOL_WARMUP and
            tuple(checkpoints) == PROTOCOL_CHECKPOINTS,
            "Scientific commands require the full protocol budget (5000 episodes, warm-up 200, "
            "checkpoints 200,500,1000,2500,5000)")


def require_fixture_seeds(seeds):
    """Amendment A4.6: fixture mode accepts only the fixture block, never protocol seeds."""
    chosen = set(seeds)
    require(chosen and chosen <= set(FIXTURE_SEEDS),
            f"Fixture mode accepts only the fixture seed block {FIXTURE_SEEDS}")
    require(not chosen & PROTOCOL_SEEDS, "Fixture mode refuses protocol seeds")


def require_fixture_path(path):
    require(any("fixture" in part for part in Path(path).parts),
            f"Fixture outputs must live under a fixture* directory, got {path}")


def shortest_path_floor(destinations):
    """Amendment A4.5: mean shortest-route length from the 99 non-goal cells to the
    goal, by breadth-first search on the destination table."""
    from collections import deque
    goal = pc.GOAL
    distance = {goal: 0}
    queue = deque([goal])
    while queue:
        cell = queue.popleft()
        for action in range(4):
            following = int(destinations[cell, action])
            if following not in distance:
                distance[following] = distance[cell] + 1
                queue.append(following)
    cells = [cell for cell in range(destinations.shape[0]) if cell != goal]
    require(len(cells) == 99 and all(cell in distance for cell in cells),
            "Goal unreachable from some cell")
    return sum(distance[cell] for cell in cells) / len(cells)


def prepare_kernels(kernels_dir, code_root):
    kernels_dir = Path(kernels_dir)
    require(not kernels_dir.exists(), f"Refusing to reuse kernel directory {kernels_dir}")
    kernels_dir.mkdir(parents=True)
    archived = Path(code_root) / "archived"
    for name in ("prototype_control.cpp", "transfer_kernel.cpp"):
        shutil.copyfile(archived / name, kernels_dir / name)
    _, acting_command, acting_seconds = pc.build_acting(kernels_dir)
    _, kernel_command, compiler = transfer.build_kernel(kernels_dir)
    build = {"commands": [acting_command, kernel_command], "compiler": compiler,
             "compile_wall_seconds": acting_seconds}
    dump_atomic(kernels_dir / "build.json", build)
    return kernels_dir


# ---------------------------------------------------------------- selftest


def student_t_cdf(value, df):
    """CDF of Student t via the regularized incomplete beta (no dependencies)."""

    def betacf(a, b, x):
        max_iterations, epsilon, fp_min = 300, 3e-14, 1e-300
        qab, qap, qam = a + b, a + 1.0, a - 1.0
        c = 1.0
        d = 1.0 - qab * x / qap
        if abs(d) < fp_min:
            d = fp_min
        d = 1.0 / d
        h = d
        for m in range(1, max_iterations + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < fp_min:
                d = fp_min
            c = 1.0 + aa / c
            if abs(c) < fp_min:
                c = fp_min
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < fp_min:
                d = fp_min
            c = 1.0 + aa / c
            if abs(c) < fp_min:
                c = fp_min
            d = 1.0 / d
            change = d * c
            h *= change
            if abs(change - 1.0) < epsilon:
                break
        return h

    def betainc(a, b, x):
        require(0.0 <= x <= 1.0, "Incomplete beta argument out of range")
        if x in (0.0, 1.0):
            return x
        factor = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) +
                          a * math.log(x) + b * math.log1p(-x))
        if x < (a + 1.0) / (a + b + 2.0):
            return factor * betacf(a, b, x) / a
        return 1.0 - factor * betacf(b, a, 1.0 - x) / b

    if value == 0.0:
        return 0.5
    x = df / (df + value * value)
    tail = 0.5 * betainc(df / 2.0, 0.5, x)
    return 1.0 - tail if value > 0.0 else tail


def student_t_ppf(probability, df):
    require(0.0 < probability < 1.0 and df >= 1, "Invalid quantile request")
    low, high = 0.0, 1.0
    while student_t_cdf(high, df) < probability:
        high *= 2.0
        require(high <= 1e9, "Student quantile search failed")
    for _ in range(200):
        middle = 0.5 * (low + high)
        if student_t_cdf(middle, df) < probability:
            low = middle
        else:
            high = middle
        if high - low < 1e-12 * max(1.0, high):
            break
    return 0.5 * (low + high)


def synthetic_batch(count, lengths, scale=0.1):
    """Deterministic episode dicts for optimizer comparisons (no RNG)."""
    batch = []
    for index in range(count):
        steps = lengths[index % len(lengths)]
        grid_values = np.arange(steps * 128, dtype=np.float64)
        states = np.sin(grid_values / 31.0 + index).reshape(steps, 128) * scale
        actions = (np.arange(steps) * 3 + index) % 4
        rewards = np.cos(np.arange(steps) / 7.0 + index) / 10.0
        batch.append({"states": states, "actions": actions.astype(np.uint8), "rewards": rewards})
    return batch


def synthetic_head(rows):
    names = ("W1", "b1", "W2", "b2")
    shapes = ((128, 128), (128,), (rows, 128), (rows,))
    total = sum(int(np.prod(shape)) for shape in shapes)
    flat = np.sin(np.arange(total, dtype=np.float64) / 17.0) * 0.05
    head, offset = {}, 0
    for name, shape in zip(names, shapes):
        count = int(np.prod(shape))
        head[name] = flat[offset:offset + count].reshape(shape)
        offset += count
    return head


def run_selftest(code_root):
    checks = {}

    # Config validation and round trip.
    good = tc.TunedConfig().to_params()
    checks["config_default_valid"] = bool(tc.TunedConfig.from_params(good) == tc.TunedConfig())
    rejects = 0
    bad_values = {"lr_head": 1e-3 * 11, "lr_decay": 1.1, "entropy_start": 0.9, "entropy_floor": 0.3,
                  "entropy_decay_episodes": 400, "gae_lambda": 0.7, "batch_episodes": 20,
                  "critic_lr_mult": 5.0, "rnn_rate_mult": 0.1, "window_length": 7}
    for name, value in bad_values.items():
        try:
            tc.TunedConfig.from_params({**good, name: value})
        except ValueError:
            rejects += 1
    checks["config_rejects_out_of_bounds"] = rejects == len(bad_values)

    # Schedule bit-identity on the default column.
    default = tc.TunedConfig()
    schedule_equal = True
    for update in (*range(1, 3001), 4800, 10000):
        rate, critic_rate, entropy = tc.head_schedule(update, default)
        archived_rate, archived_entropy = pc.head_schedule(update)
        schedule_equal &= (rate == archived_rate and entropy == archived_entropy and
                           critic_rate == archived_rate)
    checks["head_schedule_bitwise_default"] = bool(schedule_equal)
    anchors = {update: pc.head_schedule(update) for update in (1, 25, 26, 79, 80, 192)}
    checks["schedule_anchors_match_archived"] = bool(
        anchors[1] == (.001, .296875) and anchors[25][0] == .001 and anchors[26][0] == .000975 and
        anchors[79][1] > .05 and anchors[80][1] == .05)

    # Non-default schedule formula spot checks (pure float arithmetic).
    tuned = replace(default, lr_head=0.002, lr_decay=0.95, entropy_start=0.4, entropy_floor=0.1,
                    entropy_decay_episodes=1000, batch_episodes=50, critic_lr_mult=2.0)
    rate, critic_rate, entropy = tc.head_schedule(26, tuned)
    slope = (0.4 - 0.1) / 1000
    checks["schedule_nondefault_formula"] = bool(
        rate == 0.002 * 0.95 ** 1 and critic_rate == rate * 2.0 and
        entropy == max(0.1, 0.4 - slope * 50 * 26))

    # Predictor rate anchors.
    checks["fit_rate_bitwise_default"] = bool(
        all(tc.fit_rate(episode, default) == legacy.fit_rate(episode)
            for episode in (*range(1, 3001), 5000)))
    checks["fit_rate_nondefault"] = bool(
        tc.fit_rate(26, replace(default, rnn_rate_mult=2.0)) == 2.0 * legacy.RATE * .975 ** 1)

    # GAE equivalence at the default decay.
    rewards = np.cos(np.arange(37) / 5.0) / 4.0
    values = np.sin(np.arange(37) / 3.0) / 4.0
    checks["gae_bitwise_default"] = bool(np.array_equal(pc.gae(rewards, values)[0],
                                                        tc.gae_lambda(rewards, values, pc.TRACE)[0]))

    # Optimizer bit-identity on the default column.
    batch = synthetic_batch(6, (30, 24, 18, 33, 21, 27))
    actor0 = synthetic_head(4)
    critic0 = synthetic_head(1)
    for episode in batch:
        episode["logits"] = pc.forward(episode["states"], actor0)[0].copy()

    def run_optimize(optimize_fn):
        actor, critic = pc.copy_head(actor0), pc.copy_head(critic0)
        record = optimize_fn(batch, actor, critic, pc.Adam(actor), pc.Adam(critic), 1)
        return record, actor, critic

    archived_record, archived_actor, archived_critic = run_optimize(pc.optimize)
    tuned_record, tuned_actor, tuned_critic = run_optimize(
        lambda batch_, actor_, critic_, actor_opt_, critic_opt_, number_:
            tc.optimize(batch_, actor_, critic_, actor_opt_, critic_opt_, number_, default))
    scalar_equal = all(archived_record[key] == tuned_record[key] for key in archived_record)
    weights_equal = (all(np.array_equal(archived_actor[name], tuned_actor[name])
                         for name in archived_actor) and
                     all(np.array_equal(archived_critic[name], tuned_critic[name])
                         for name in archived_critic))
    checks["optimize_bitwise_default"] = bool(scalar_equal and weights_equal)
    checks["optimize_anchors"] = bool(archived_record["learning_rate"] == .001 and
                                      tuned_record["critic_learning_rate"] == .001 and
                                      archived_record["entropy_coefficient"] == .296875)

    # Student-t anchors: df 1 and 15 from the archived assay table (T_CRITICAL),
    # df 31 from standard tables.
    t1, t15, t31 = (student_t_ppf(0.975, df) for df in (1, 15, 31))
    checks["student_t_anchors"] = bool(abs(t1 - 12.706205) < 1e-5 and
                                       abs(t15 - 2.131449) < 1e-5 and
                                       abs(t31 - 2.039513) < 1e-5)
    checks["student_t_roundtrip"] = bool(abs(student_t_cdf(t15, 15) - 0.975) < 1e-12 and
                                         abs(student_t_cdf(t31, 31) - 0.975) < 1e-12)

    # Encoder tables at non-default and default window lengths on deterministic paths.
    steps = 100
    cues = ((np.arange(132 * (steps + 1)).reshape(132, steps + 1) * 7 + 3) % 10).astype(np.uint8)
    actions = ((np.arange(132 * steps).reshape(132, steps) * 5 + 1) % 4).astype(np.uint8)
    tables_3, _, _ = legacy.encode_layout(9900, "engineering_selftest", cues, actions,
                                          cue_length=3, pair_length=3)
    tables_5, _, _ = legacy.encode_layout(9900, "engineering_selftest", cues, actions,
                                          cue_length=5, pair_length=5)
    checks["encoder_window_3"] = bool(all(table.shape == (10, 4, 78) and np.isfinite(table).all()
                                          for table in tables_3.values()))
    checks["encoder_window_5"] = bool(all(table.shape == (10, 4, 78) and np.isfinite(table).all()
                                          for table in tables_5.values()))

    # Manifest guard and shortest-path floor (Amendment A4.5; PI's direct value 500/99).
    checks["manifest_passes"] = bool(verify_manifest(code_root))
    floor = shortest_path_floor(np.ascontiguousarray(env_grid()[0], dtype=np.uint8))
    checks["shortest_path_floor"] = bool(abs(floor - 500 / 99) < 1e-12)
    return checks


def cmd_selftest(args):
    code_root = Path(args.code_root).resolve()
    checks = run_selftest(code_root)
    failed = [name for name, ok in checks.items() if not ok]
    summary = {"version": VERSION, "checks": checks, "pass": not failed, "failed": failed,
               "manifest_sha": sha256_file(code_root / "SOURCE.sha256")}
    if args.out:
        out = Path(args.out)
        require(not out.exists(), f"Refusing to reuse existing directory {out}")
        out.mkdir(parents=True)
        dump_atomic(out / "selftest_report.json", summary)
    print(json.dumps(summary))
    if failed:
        raise SystemExit(1)


# ------------------------------------------------------------- equivalence


def compare_array(name, archived, mine, categories):
    require(archived.dtype == mine.dtype and archived.shape == mine.shape,
            f"Array identity mismatch: {name}")
    identical = bool(np.array_equal(archived, mine))
    if archived.dtype.kind in "ui":
        largest = 0.0 if identical else float("inf")
    else:
        difference = np.abs(archived.astype(np.float64) - mine.astype(np.float64))
        largest = float(difference.max()) if difference.size else 0.0
    entry = {"dtype": str(archived.dtype), "shape": list(archived.shape),
             "bit_identical": identical, "max_abs_diff": largest}
    categories.setdefault(entry["dtype"], []).append((name, entry))
    return entry


def compare_ledger_arm(archived_ledger, mine):
    """Exact-equality comparison of one joint arm's reported ledger."""
    mismatches = []
    require(archived_ledger["encoder"] == mine["encoder"] and
            archived_ledger["mode"] == "joint", "Arm identity mismatch")
    for step, expected in archived_ledger["checkpoints"].items():
        if mine["scores"].get(step) != expected:
            mismatches.append(f"checkpoints[{step}]")
    if archived_ledger["training"] != mine["training"]:
        mismatches.append("training")
    require(len(archived_ledger["updates"]) == len(mine["updates"]), "Update count mismatch")
    for index, (expected, actual) in enumerate(zip(archived_ledger["updates"], mine["updates"])):
        for key, value in expected.items():
            if actual.get(key) != value:
                mismatches.append(f"updates[{index}].{key}")
    return mismatches


def compare_with_archived(arrays, ledger, archived_run, checkpoints, seed):
    archived_run = Path(archived_run)
    archived_scores = json.loads((archived_run / "scores.json").read_text())
    manifest = json.loads((archived_run / "manifest.json").read_text())
    require(archived_scores["checkpoints"] == list(checkpoints) and
            archived_scores["seed"] == seed and archived_scores["design"] == manifest["design"],
            "Archived run identity mismatch")
    for name, digest in manifest["artifact_hashes"].items():
        require(sha256_file(archived_run / name) == digest,
                f"Archived artifact hash mismatch: {name}")
    categories, comparisons = {}, []
    max_abs = 0.0
    all_bit_identical = True
    with np.load(archived_run / "arrays.npz", allow_pickle=False) as archived:
        def compare(name):
            require(name in arrays, f"Missing array in harness output: {name}")
            entry = compare_array(name, archived[name], arrays[name], categories)
            comparisons.append({"name": name, **entry})

        for name in DATA_ARRAY_NAMES:
            compare(name)
        for encoder in tc.ENCODERS:
            compare(f"lookup_{encoder}")
        for group, names in (("rnn", transfer.WEIGHT_NAMES), ("actor", pc.HEAD_NAMES),
                             ("critic", pc.HEAD_NAMES)):
            for name in names:
                compare(f"initial__{group}_{name}")
        for field in tc.TAPE_FIELDS:
            compare(f"uniform_{field}")
        for encoder in tc.ENCODERS:
            arm = f"{encoder}__joint"
            for field in tc.TAPE_FIELDS:
                compare(f"{arm}__training_{field}")
            for step in checkpoints:
                base = f"{arm}__checkpoint_{step}"
                for field in tc.TAPE_FIELDS:
                    compare(f"{base}_{field}")
                compare(f"{base}_probe_totals")
                for group, names in (("rnn", transfer.WEIGHT_NAMES), ("actor", pc.HEAD_NAMES),
                                     ("critic", pc.HEAD_NAMES)):
                    for name in names:
                        compare(f"{base}__{group}_{name}")
    for entry in comparisons:
        max_abs = max(max_abs, entry["max_abs_diff"] if math.isfinite(entry["max_abs_diff"]) else 1e18)
        all_bit_identical &= entry["bit_identical"]
    arm_mismatches = {}
    for encoder in tc.ENCODERS:
        arm = f"{encoder}__joint"
        arm_mismatches[arm] = compare_ledger_arm(archived_scores["arms"][arm], ledger["arms"][encoder])
    features_equal = all(archived_scores["features"][encoder] == ledger["features"][encoder]
                         for encoder in tc.ENCODERS)
    uniform_equal = archived_scores["uniform"] == ledger["uniform"]
    checks_equal = archived_scores["encoding_checks"] == ledger["encoding_checks"]
    gate_pass = (max_abs <= 1e-9 and all_bit_identical and not any(arm_mismatches.values()) and
                 features_equal and uniform_equal and checks_equal)
    by_dtype = {dtype: {"count": len(items),
                        "bit_identical": all(item[1]["bit_identical"] for item in items),
                        "max_abs_diff": max(item[1]["max_abs_diff"] for item in items)}
                for dtype, items in categories.items()}
    return {
        "version": VERSION, "archived_run": str(archived_run), "seed": seed,
        "checkpoints": list(checkpoints), "arrays_compared": len(comparisons),
        "by_dtype": by_dtype, "bit_identical_arrays": bool(all_bit_identical),
        "max_abs_diff": max_abs, "arm_ledger_mismatches": arm_mismatches,
        "features_exact": bool(features_equal), "encoding_checks_exact": bool(checks_equal),
        "uniform_exact": bool(uniform_equal), "gate_pass": bool(gate_pass),
        "gate_threshold": 1e-9,
    }


def cmd_equivalence(args):
    code_root = Path(args.code_root).resolve()
    verify_manifest(code_root)
    archived_run = Path(args.archived_run).resolve()
    manifest = json.loads((archived_run / "manifest.json").read_text())
    archived_scores = json.loads((archived_run / "scores.json").read_text())
    design, seed = manifest["design"], manifest["seed"]
    require(design in ARCHIVED_DESIGN_CHECKPOINTS, f"Unexpected archived design {design}")
    require(seed in (9900, 9910), f"Equivalence seed {seed} outside the engineering split")
    require(archived_scores["checkpoints"] == list(ARCHIVED_DESIGN_CHECKPOINTS[design]) and
            archived_scores["seed"] == seed and archived_scores["design"] == design,
            "Archived checkpoints or identity mismatch")
    checkpoints = ARCHIVED_DESIGN_CHECKPOINTS[design]
    episodes = checkpoints[-1]
    warmup = checkpoints[0]
    out = Path(args.out).resolve()
    out.mkdir(parents=True)
    for name in pc.SOURCE_FILES:
        destination = out / name
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(Path(code_root) / "archived" / name, destination)
    started = time.monotonic()
    acting, _, _ = pc.build_acting(out)
    supervised, _, compiler = transfer.build_kernel(out)
    arrays = pc.data_for(seed, episodes)
    tables, features, encoding_checks = legacy.encode_layout(
        seed, pc.PHASE, arrays["encoder_cues"], arrays["encoder_actions"], cue_length=5, pair_length=5)
    arrays.update({f"lookup_{encoder}": tables[encoder] for encoder in tc.ENCODERS})
    rnn = legacy.initialize(seed, pc.PHASE)
    actor = pc.initial_head(seed, "actor", 4)
    critic = pc.initial_head(seed, "critic", 1)
    pc.save_snapshot(arrays, "initial", rnn, actor, critic)
    uniform = pc.evaluate(acting, arrays, tables["raw"], rnn, actor, uniform=True)
    pc.store_tapes(arrays, "uniform", uniform)
    summaries = {}
    for encoder in tc.ENCODERS:
        summaries[encoder] = tc.run_tuned(
            acting, supervised, arrays, encoder, warmup, checkpoints, episodes, tables,
            rnn, actor, critic, tc.TunedConfig(), array_prefix=f"{encoder}__joint",
            store_checkpoints=True, store_training=True, store_final_tapes=False)
        print(f"equivalence seed {seed} completed {encoder}", flush=True)
    ledger = {"version": VERSION, "design": design, "seed": seed, "arms": summaries,
              "uniform": pc.metrics(uniform), "features": features,
              "encoding_checks": encoding_checks}
    dump_atomic(out / "scores.json", ledger)
    with (out / "arrays.npz").open("xb") as file:
        np.savez_compressed(file, **arrays)
    report = compare_with_archived(arrays, ledger, archived_run, checkpoints, seed)
    report.update(wall_seconds=time.monotonic() - started, compiler=compiler,
                  environment=tc.environment_fields([sys.executable, *sys.argv]),
                  manifest_sha=sha256_file(code_root / "SOURCE.sha256"))
    dump_atomic(out / "equivalence_report.json", report)
    print(json.dumps({key: report[key] for key in
                      ("seed", "arrays_compared", "bit_identical_arrays", "max_abs_diff",
                       "gate_pass")}), flush=True)
    if not report["gate_pass"]:
        raise SystemExit(2)


def cmd_compare_hosts(args):
    run_a, run_b = Path(args.run_a).resolve(), Path(args.run_b).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True)
    file_a, file_b = run_a / "arrays.npz", run_b / "arrays.npz"
    identical_file = sha256_file(file_a) == sha256_file(file_b)
    per_name, differing = [], []
    max_abs = 0.0
    all_bit = identical_file
    if not identical_file:
        with np.load(file_a, allow_pickle=False) as archive_a, \
                np.load(file_b, allow_pickle=False) as archive_b:
            require(set(archive_a.files) == set(archive_b.files), "Array name sets differ")
            for name in sorted(archive_a.files):
                first, second = archive_a[name], archive_b[name]
                require(first.dtype == second.dtype and first.shape == second.shape,
                        f"Identity mismatch {name}")
                same = bool(np.array_equal(first, second))
                if first.dtype.kind in "ui":
                    largest = 0.0 if same else None
                else:
                    difference = np.abs(first.astype(np.float64) - second.astype(np.float64))
                    largest = float(difference.max()) if difference.size else 0.0
                per_name.append({"name": name, "bit_identical": same, "max_abs_diff": largest})
                differing.extend([name] if not same else [])
                if largest is not None:
                    max_abs = max(max_abs, largest)
                all_bit &= same
    ledger_a = json.loads((run_a / "scores.json").read_text())
    ledger_b = json.loads((run_b / "scores.json").read_text())
    volatile = ("cpu_seconds", "wall_seconds", "environment")

    def strip_volatile(ledger):
        arms = {name: {key: value for key, value in arm.items() if key not in volatile}
                for name, arm in ledger["arms"].items()}
        return {key: (arms if key == "arms" else value) for key, value in ledger.items()
                if key not in volatile}

    stripped_a, stripped_b = strip_volatile(ledger_a), strip_volatile(ledger_b)
    ledger_equal = stripped_a == stripped_b
    ledger_diffs = []
    if not ledger_equal:
        for name in sorted(set(stripped_a) | set(stripped_b)):
            if stripped_a.get(name) != stripped_b.get(name):
                ledger_diffs.append(name)
    summary = {"run_a": str(run_a), "run_b": str(run_b), "arrays_file_sha_equal": identical_file,
               "bit_identical_arrays": bool(all_bit), "differing_names": differing,
               "n_compared": len(per_name) if per_name else None,
               "max_abs_diff": max_abs if per_name else (0.0 if identical_file else None),
               "ledgers_exact_equal_raw": ledger_a == ledger_b,
               "ledger_diffs_after_excluding_timing_environment": ledger_diffs,
               "ledgers_equal_excluding_timing_environment": ledger_equal,
               "bitwise_interchangeable": bool(identical_file and ledger_equal)}
    dump_atomic(out / "host_comparison.json", summary)
    print(json.dumps(summary), flush=True)


# ------------------------------------------------------------------ tuning


def search_space():
    import optuna
    return {
        "lr_head": optuna.distributions.FloatDistribution(1e-4, 1e-2, log=True),
        "lr_decay": optuna.distributions.FloatDistribution(0.90, 1.0),
        "entropy_start": optuna.distributions.FloatDistribution(0.0, 0.8),
        "entropy_floor": optuna.distributions.FloatDistribution(0.0, 0.2),
        "entropy_decay_episodes": optuna.distributions.IntDistribution(500, 4800),
        "gae_lambda": optuna.distributions.FloatDistribution(0.80, 1.0),
        "batch_episodes": optuna.distributions.CategoricalDistribution([10, 25, 50, 100]),
        "critic_lr_mult": optuna.distributions.FloatDistribution(0.25, 4.0, log=True),
        "rnn_rate_mult": optuna.distributions.FloatDistribution(0.25, 4.0, log=True),
        "window_length": optuna.distributions.CategoricalDistribution([3, 5, 9, 15, 25]),
    }


def log_line(path, message):
    with Path(path).open("a", encoding="utf-8") as file:
        file.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               "message": message}) + "\n")


def run_trial(args):
    """Worker body: one or more layouts under one configuration."""
    code_root = Path(args.code_root).resolve()
    manifest_sha = verify_manifest(code_root)
    mode = args.mode
    trial_dir = Path(args.trial_dir).resolve()
    require(trial_dir.is_dir(), f"Missing trial directory {trial_dir}")
    layouts = parse_ints(args.layouts)
    checkpoints = parse_ints(args.checkpoints)
    cfg = tc.TunedConfig.from_params(json.loads(Path(args.params_file).read_text())["params"])
    kernel_dir = Path(args.kernels_dir).resolve()
    require((kernel_dir / "prototype_control.so").exists() and
            (kernel_dir / "transfer_kernel.so").exists(), f"Missing kernels in {kernel_dir}")
    acting = pc.ActingKernel(kernel_dir / "prototype_control.so")
    supervised = transfer.Kernel(kernel_dir / "transfer_kernel.so")
    environment = tc.environment_fields([sys.executable, *sys.argv])
    per_layout, objective_parts = {}, []
    wall_total, cpu_total = 0.0, 0.0
    for seed in layouts:
        began_wall = time.monotonic()
        arrays = pc.data_for(seed, args.episodes)
        tables, _, _ = legacy.encode_layout(
            seed, pc.PHASE, arrays["encoder_cues"], arrays["encoder_actions"],
            cue_length=cfg.window_length, pair_length=cfg.window_length)
        prep_wall = time.monotonic() - began_wall
        rnn = legacy.initialize(seed, pc.PHASE)
        actor = pc.initial_head(seed, "actor", 4)
        critic = pc.initial_head(seed, "critic", 1)
        result = tc.run_tuned(acting, supervised, arrays, args.encoding, args.warmup,
                              checkpoints, args.episodes, tables, rnn, actor, critic, cfg)
        layout_record = {"mode": mode, "seed": seed, "encoding": args.encoding,
                         "config": result["config"],
                         "warmup": args.warmup, "checkpoints": result["checkpoints"],
                         "episodes": args.episodes, "scores": result["scores"],
                         "training": result["training"], "updates": result["updates"],
                         "leftover_policy_episodes": result["leftover_policy_episodes"],
                         "final_weight_hashes": result["final_weight_hashes"],
                         "cpu_seconds": result["cpu_seconds"],
                         "wall_seconds": result["wall_seconds"],
                         "prep_wall_seconds": prep_wall, "manifest_sha": manifest_sha,
                         "environment": environment}
        dump_atomic(trial_dir / f"layout_{seed}.json", layout_record)
        if args.save_tapes:
            keys = {name: arrays[name] for name in arrays
                    if name.startswith(f"{args.encoding}__final_") or name == "evaluation_starts"}
            require(keys, "No final tapes stored")
            partial = trial_dir / f"tapes_{seed}.npz.partial"
            with partial.open("xb") as file:
                np.savez_compressed(file, **keys)
            os.replace(partial, trial_dir / f"tapes_{seed}.npz")
        final_score = result["scores"][str(checkpoints[-1])]
        per_layout[str(seed)] = {"layout_json": f"layout_{seed}.json",
                                 "tapes_file": f"tapes_{seed}.npz" if args.save_tapes else None,
                                 "checkpoint": checkpoints[-1],
                                 "mean_steps": final_score["control"]["mean_steps"],
                                 "success": final_score["control"]["success"],
                                 "discounted_return": final_score["control"]["discounted_return"],
                                 "mean_collisions": final_score["control"]["mean_collisions"],
                                 "accuracy": final_score["prediction"]["accuracy"],
                                 "nll": final_score["prediction"]["nll"]}
        objective_parts.append(final_score["control"]["mean_steps"])
        wall_total += result["wall_seconds"] + prep_wall
        cpu_total += sum(result["cpu_seconds"].values())
    record = {"mode": mode, "encoding": args.encoding, "trial": args.trial, "state": "COMPLETE",
              "objective": float(np.mean(objective_parts)), "layouts": per_layout,
              "episodes": args.episodes, "warmup": args.warmup, "checkpoints": checkpoints,
              "wall_seconds": wall_total, "cpu_seconds": cpu_total,
              "manifest_sha": manifest_sha, "environment": environment}
    dump_atomic(trial_dir / "result.json", record)
    print(json.dumps({"encoding": args.encoding, "trial": args.trial, "state": "COMPLETE",
                      "objective": record["objective"]}), flush=True)


def cmd_run_trial(args):
    try:
        run_trial(args)
    except (Exception, KeyboardInterrupt):
        record = {"mode": args.mode, "encoding": args.encoding, "trial": args.trial,
                  "state": "FAIL", "error": traceback.format_exc()}
        try:
            dump_atomic(Path(args.trial_dir).resolve() / "result.json", record, overwrite=True)
        except Exception:
            pass
        raise


def run_dispatcher(encoding, run_dir, layouts, trials, workers, episodes, warmup, checkpoints,
                   code_root, save_tapes=True, min_complete=MIN_COMPLETE_TRIALS,
                   mode="scientific"):
    manifest_sha = verify_manifest(code_root)
    require(mode in ("scientific", "fixture", "smoke"), f"Unknown mode {mode}")
    enc_dir = Path(run_dir) / encoding
    require(not enc_dir.exists(), f"Refusing to reuse existing encoding directory {enc_dir}")
    enc_dir.mkdir(parents=True)
    dispatcher_log = enc_dir / "dispatcher.log"
    log_line(dispatcher_log, f"dispatcher start encoding={encoding} mode={mode} layouts={layouts} "
                             f"trials={trials} workers={workers} min_complete={min_complete}")
    kernels_dir = prepare_kernels(enc_dir / "kernels", code_root)
    import optuna
    storage = f"sqlite:///{enc_dir / 'study.sqlite'}"
    study = optuna.create_study(storage=storage, study_name=f"{VERSION}__{encoding}",
                                sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=10),
                                pruner=optuna.pruners.NopPruner(), load_if_exists=True)
    space = search_space()
    entry = Path(__file__).resolve()
    in_flight, launched, complete, failed = {}, 0, 0, 0
    failed_numbers = []
    fail_cap_hit = False
    started = time.monotonic()

    def should_launch():
        if fail_cap_hit:
            return False
        if launched < trials:
            return True
        return complete + len(in_flight) < min_complete

    while True:
        while should_launch() and len(in_flight) < workers:
            trial = study.ask(space)
            number = trial.number
            trial_dir = enc_dir / "trials" / f"trial_{number:06d}"
            trial_dir.mkdir(parents=True)
            dump_atomic(trial_dir / "params.json",
                        {"mode": mode, "encoding": encoding, "trial": number,
                         "params": trial.params})
            log_file = (trial_dir / "worker.log").open("w")
            command = [sys.executable, str(entry), "run-trial",
                       "--code-root", str(code_root), "--trial-dir", str(trial_dir),
                       "--encoding", encoding, "--trial", str(number),
                       "--layouts", ",".join(str(seed) for seed in layouts),
                       "--params-file", str(trial_dir / "params.json"),
                       "--kernels-dir", str(kernels_dir),
                       "--episodes", str(episodes), "--warmup", str(warmup),
                       "--checkpoints", ",".join(str(step) for step in checkpoints)]
            if save_tapes:
                command.append("--save-tapes")
            command += ["--mode", mode]
            process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT,
                                       cwd=str(trial_dir), env=worker_environment())
            in_flight[trial] = [number, process, log_file, trial_dir]
            launched += 1
            log_line(dispatcher_log, f"launched trial {number} pid {process.pid}")
        if not in_flight:
            break
        time.sleep(2.0)
        for trial in list(in_flight):
            number, process, log_file, trial_dir = in_flight[trial]
            if process.poll() is None:
                continue
            log_file.close()
            result_path = trial_dir / "result.json"
            ok = process.returncode == 0 and result_path.exists()
            objective = None
            if ok:
                record = json.loads(result_path.read_text())
                ok = (record.get("state") == "COMPLETE" and record.get("objective") is not None
                      and math.isfinite(record["objective"]))
                objective = record.get("objective")
            if ok:
                study.tell(trial, values=float(objective))
                complete += 1
                log_line(dispatcher_log, f"trial {number} COMPLETE objective {objective}")
            else:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                failed += 1
                failed_numbers.append(number)
                log_line(dispatcher_log, f"trial {number} FAIL returncode {process.returncode}")
                if failed > FAILURE_CAP:
                    fail_cap_hit = True
            in_flight.pop(trial)
    summary = {"version": VERSION, "mode": mode, "encoding": encoding, "layouts": layouts,
               "episodes": episodes, "warmup": warmup, "checkpoints": checkpoints,
               "trials_requested": trials, "launched": launched, "complete": complete,
               "fail": failed, "failed_trial_numbers": failed_numbers,
               "fail_cap": FAILURE_CAP, "fail_cap_hit": fail_cap_hit,
               "extended": launched > trials, "min_complete_required": min_complete,
               "workers": workers, "sampler": "TPESampler(seed=0, n_startup_trials=10)",
               "pruner": "NopPruner", "storage": storage, "manifest_sha": manifest_sha,
               "wall_seconds": time.monotonic() - started,
               "status": "fail-cap" if fail_cap_hit else
               ("complete" if complete >= min_complete else "incomplete")}
    if fail_cap_hit:
        # Amendment A4.2: a failure-cap stop marks the study as permanently stopped.
        # It is never resumed in place and never selected from (cmd_select refuses).
        dump_atomic(enc_dir / "STOPPED.json",
                    {"version": VERSION, "mode": mode, "encoding": encoding,
                     "reason": "failure cap exceeded: more than ten failed trials",
                     "fail_cap": FAILURE_CAP, "failed_trials": failed_numbers,
                     "manifest_sha": manifest_sha}, overwrite=True)
    dump_atomic(enc_dir / "tune_summary.json", summary)
    export_trials_csv(enc_dir, study, mode)
    log_line(dispatcher_log, f"dispatcher end status={summary['status']}")
    return summary


def export_trials_csv(enc_dir, study, mode):
    rows = []
    for trial in sorted(study.trials, key=lambda item: item.number):
        row = {"mode": mode, "number": trial.number, "state": trial.state.name,
               "value": trial.value}
        row.update(trial.params)
        result_path = Path(enc_dir) / "trials" / f"trial_{trial.number:06d}" / "result.json"
        if result_path.exists():
            record = json.loads(result_path.read_text())
            for seed, metrics in record.get("layouts", {}).items():
                row[f"layout_{seed}_mean_steps"] = metrics.get("mean_steps")
        rows.append(row)
    if not rows:
        return
    fields = list(rows[0])
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path = Path(enc_dir) / "trials_export.csv"
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial, path)


def cmd_tune(args):
    code_root = Path(args.code_root).resolve()
    verify_manifest(code_root)
    layouts = parse_ints(args.layouts)
    encodings = parse_encodings(args.encodings)
    checkpoints = parse_ints(args.checkpoints)
    if args.fixture:
        # Amendment A4.6: explicit engineering mode. Guards run before any directory
        # is created so a refused command leaves nothing behind.
        require_fixture_seeds(layouts)
        require_fixture_path(args.run)
        require((args.episodes, args.warmup, tuple(checkpoints)) !=
                (PROTOCOL_EPISODES, PROTOCOL_WARMUP, PROTOCOL_CHECKPOINTS),
                "Fixture mode requires a reduced budget")
    else:
        require(set(layouts) == set(DEVELOPMENT_SEEDS),
                "Scientific tune requires exactly the development layouts 59310-59317")
        require_protocol_budget(args.episodes, args.warmup, checkpoints)
    run_dir = Path(args.run).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)  # shared root; per-encoding dirs stay exclusive
    for encoding in encodings:
        # Fixture mode scales the completion requirement to the requested trials;
        # scientific tune keeps the protocol floor of 50 COMPLETE trials.
        min_complete = min(args.trials, MIN_COMPLETE_TRIALS) if args.fixture else MIN_COMPLETE_TRIALS
        summary = run_dispatcher(encoding, run_dir, layouts, args.trials, args.workers,
                                 args.episodes, args.warmup, checkpoints, code_root,
                                 save_tapes=not args.no_tapes,
                                 mode="fixture" if args.fixture else "scientific",
                                 min_complete=min_complete)
        print(json.dumps({"mode": summary["mode"], "encoding": encoding,
                          "status": summary["status"], "complete": summary["complete"],
                          "fail": summary["fail"]}), flush=True)
        if summary["status"] == "fail-cap":
            raise SystemExit(2)
    require(all(item["status"] == "complete" for item in
                [json.loads((run_dir / encoding / "tune_summary.json").read_text())
                 for encoding in encodings]),
            "Some encodings did not reach the minimum complete trials")


def cmd_select(args):
    import optuna
    code_root = Path(args.code_root).resolve()
    manifest_sha = verify_manifest(code_root)  # Amendment A4.7
    run_dir = Path(args.run).resolve()
    if args.fixture:
        require_fixture_path(run_dir)
    encodings = parse_encodings(args.encodings) if args.encodings else tuple(
        sorted(path.name for path in run_dir.iterdir() if (path / "study.sqlite").exists()))
    require(encodings, "No studies found")
    for encoding in encodings:
        enc_dir = run_dir / encoding
        # Amendment A4.2: a failure-cap-stopped study can never be selected from.
        require(not (enc_dir / "STOPPED.json").exists(),
                f"Study {encoding} stopped at the failure cap (STOPPED.json present); "
                "it is never resumed in place and never selected from (Amendment A4.2)")
        summary_path = enc_dir / "tune_summary.json"
        require(summary_path.exists(), f"Missing tune summary for {encoding}")
        summary = json.loads(summary_path.read_text())
        require(summary["status"] == "complete",
                f"Study {encoding} status is {summary['status']}; selection requires a "
                "completed study (not stopped at the failure cap)")
        storage = f"sqlite:///{enc_dir / 'study.sqlite'}"
        study = optuna.load_study(storage=storage, study_name=f"{VERSION}__{encoding}")
        completes = [trial for trial in study.trials
                     if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None]
        if args.fixture:
            require(summary.get("mode") == "fixture",
                    "Fixture selection requires a fixture-mode study")
            require(completes, f"No COMPLETE trials for {encoding}")
        else:
            require(summary.get("mode") == "scientific",
                    "Scientific selection requires a scientific-mode study")
            require(len(completes) >= MIN_COMPLETE_TRIALS,
                    f"Selection requires at least {MIN_COMPLETE_TRIALS} COMPLETE trials; "
                    f"{encoding} has {len(completes)}")
        best = min(completes, key=lambda trial: (trial.value, trial.number))
        result_path = enc_dir / "trials" / f"trial_{best.number:06d}" / "result.json"
        require(result_path.exists(), f"Missing result record for trial {best.number}")
        record = json.loads(result_path.read_text())
        require(record["state"] == "COMPLETE" and record["objective"] == best.value,
                "Trial record disagrees with the study value")
        states = {}
        for trial in study.trials:
            states[trial.state.name] = states.get(trial.state.name, 0) + 1
        selection = {"version": VERSION, "mode": "fixture" if args.fixture else "scientific",
                     "encoding": encoding,
                     "objective": "mean capped trip length at the final checkpoint over the layouts",
                     "rule": "smallest COMPLETE objective; ties to the smaller trial number",
                     "trial_number": best.number, "value": best.value, "params": best.params,
                     "trial_counts": states, "study_status": summary["status"],
                     "result_record": str(result_path),
                     "study": str(enc_dir / "study.sqlite"),
                     "manifest_sha": manifest_sha}
        dump_atomic(enc_dir / "selection.json", selection)
        print(json.dumps({"encoding": encoding, "trial": best.number, "value": best.value,
                          "selection_sha256": sha256_file(enc_dir / "selection.json")}))


# --------------------------------------------------- evaluation and analysis


def evaluation_jobs(selections_roots, heldout, dev, encodings):
    roots = [Path(part) for part in str(selections_roots).split(",") if part]
    jobs = []
    for encoding in encodings:
        selection = None
        for root in roots:
            path = root / encoding / "selection.json"
            if path.exists():
                selection = json.loads(path.read_text())
                break
        require(selection is not None, f"Missing selection for {encoding}")
        selected = tc.TunedConfig.from_params(selection["params"])
        for seed in heldout:
            jobs.append({"encoding": encoding, "setting": "selected", "seed": seed,
                         "params": selected.to_params()})
            jobs.append({"encoding": encoding, "setting": "default", "seed": seed,
                         "params": tc.TunedConfig().to_params()})
    for encoding in encodings:
        for seed in dev:
            jobs.append({"encoding": encoding, "setting": "default", "seed": seed,
                         "params": tc.TunedConfig().to_params()})
    # A job directory is addressed by (encoding, setting, seed); in fixture mode the
    # development seeds may overlap the fixture held-out set, so drop exact duplicates
    # (identical computation, identical record). The scientific sets are disjoint.
    seen, unique = set(), []
    for job in jobs:
        key = (job["encoding"], job["setting"], job["seed"])
        if key not in seen:
            seen.add(key)
            unique.append(job)
    return unique


def run_pool(jobs, out_dir, episodes, warmup, checkpoints, code_root, workers, mode="scientific"):
    """Generic worker pool: one run-trial process per job, up to workers concurrent."""
    entry = Path(__file__).resolve()
    pending = list(enumerate(jobs))
    running = {}
    failures = 0
    out_dir = Path(out_dir)
    while pending or running:
        while pending and len(running) < workers:
            index, job = pending.pop(0)
            job_dir = out_dir / job["encoding"] / job["setting"] / f"layout_{job['seed']}"
            require(not job_dir.exists(), f"Refusing to reuse existing job directory {job_dir}")
            job_dir.mkdir(parents=True)
            dump_atomic(job_dir / "params.json", job)
            log_file = (job_dir / "worker.log").open("w")
            command = [sys.executable, str(entry), "run-trial",
                       "--code-root", str(code_root), "--trial-dir", str(job_dir),
                       "--encoding", job["encoding"], "--trial", str(index),
                       "--layouts", str(job["seed"]),
                       "--params-file", str(job_dir / "params.json"),
                       "--kernels-dir", job["kernels_dir"],
                       "--episodes", str(episodes), "--warmup", str(warmup),
                       "--checkpoints", ",".join(str(step) for step in checkpoints),
                       "--save-tapes", "--mode", mode]
            process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT,
                                       cwd=str(job_dir), env=worker_environment())
            running[job_dir] = (process, log_file)
        time.sleep(1.0)
        for job_dir in list(running):
            process, log_file = running[job_dir]
            if process.poll() is None:
                continue
            log_file.close()
            ok = process.returncode == 0 and (job_dir / "result.json").exists()
            if not ok:
                failures += 1
            running.pop(job_dir)
    return failures


def cmd_evaluate(args):
    code_root = Path(args.code_root).resolve()
    manifest_sha = verify_manifest(code_root)
    out_dir = Path(args.run).resolve()
    require(not out_dir.exists(), f"Refusing to reuse existing evaluation directory {out_dir}")
    out_dir.mkdir(parents=True)
    heldout = parse_ints(args.heldout)
    dev = parse_ints(args.dev)
    checkpoints = parse_ints(args.checkpoints)
    encodings = parse_encodings(args.encodings) if args.encodings else tc.ENCODERS
    if args.fixture:
        require_fixture_seeds(heldout + dev)
        require_fixture_path(out_dir)
        require((args.episodes, args.warmup, tuple(checkpoints)) !=
                (PROTOCOL_EPISODES, PROTOCOL_WARMUP, PROTOCOL_CHECKPOINTS),
                "Fixture mode requires a reduced budget")
    else:
        require(set(heldout) == set(HELDOUT_A_SEEDS) | set(HELDOUT_B_SEEDS),
                "Scientific evaluate requires exactly the held-out layouts 9910-9925,59410-59425")
        require(set(dev) == set(DEVELOPMENT_SEEDS),
                "Scientific evaluate requires exactly the development layouts 59310-59317")
        require(tuple(encodings) == tuple(tc.ENCODERS),
                "Scientific evaluate covers all eight encodings")
        require_protocol_budget(args.episodes, args.warmup, checkpoints)
    jobs = evaluation_jobs(args.selections, heldout, dev, encodings)
    mode = "fixture" if args.fixture else "scientific"
    plan = {"version": VERSION, "mode": mode, "jobs": jobs, "heldout": heldout, "dev": dev,
            "encodings": list(encodings),
            "episodes": args.episodes, "warmup": args.warmup, "checkpoints": checkpoints,
            "workers": args.workers, "manifest_sha": manifest_sha,
            "host_policy": "protocol Section 7 requires all final evaluation fits on HOST_A"}
    dump_atomic(out_dir / "eval_plan.json", plan)
    kernels_dir = prepare_kernels(out_dir / "kernels", code_root)
    pool_jobs = [{**job, "kernels_dir": str(kernels_dir)} for job in jobs]
    failures = run_pool(pool_jobs, out_dir, args.episodes, args.warmup, checkpoints,
                        code_root, args.workers, mode=mode)
    summary = {"version": VERSION, "mode": mode, "jobs": len(jobs), "failures": failures,
               "manifest_sha": manifest_sha}
    dump_atomic(out_dir / "eval_summary.json", summary)
    print(json.dumps(summary), flush=True)
    if failures:
        raise SystemExit(2)


def cmd_dev_default(args):
    code_root = Path(args.code_root).resolve()
    manifest_sha = verify_manifest(code_root)
    out_dir = Path(args.run).resolve()
    require(not out_dir.exists(), f"Refusing to reuse existing directory {out_dir}")
    out_dir.mkdir(parents=True)
    dev = parse_ints(args.layouts)
    checkpoints = parse_ints(args.checkpoints)
    encodings = parse_encodings(args.encodings) if args.encodings else tc.ENCODERS
    if args.fixture:
        require_fixture_seeds(dev)
        require_fixture_path(out_dir)
        require((args.episodes, args.warmup, tuple(checkpoints)) !=
                (PROTOCOL_EPISODES, PROTOCOL_WARMUP, PROTOCOL_CHECKPOINTS),
                "Fixture mode requires a reduced budget")
    else:
        require(set(dev) == set(DEVELOPMENT_SEEDS),
                "Scientific dev-default requires exactly the development layouts 59310-59317")
        require(tuple(encodings) == tuple(tc.ENCODERS),
                "Scientific dev-default covers all eight encodings")
        require_protocol_budget(args.episodes, args.warmup, checkpoints)
    mode = "fixture" if args.fixture else "scientific"
    jobs = []
    for encoding in encodings:
        for seed in dev:
            jobs.append({"encoding": encoding, "setting": "default", "seed": seed,
                         "params": tc.TunedConfig().to_params()})
    dump_atomic(out_dir / "eval_plan.json",
                {"version": VERSION, "mode": mode, "jobs": jobs, "dev": dev,
                 "encodings": list(encodings), "episodes": args.episodes,
                 "warmup": args.warmup, "checkpoints": checkpoints, "workers": args.workers,
                 "manifest_sha": manifest_sha})
    kernels_dir = prepare_kernels(out_dir / "kernels", code_root)
    pool_jobs = [{**job, "kernels_dir": str(kernels_dir)} for job in jobs]
    failures = run_pool(pool_jobs, out_dir, args.episodes, args.warmup, checkpoints,
                        code_root, args.workers, mode=mode)
    summary = {"version": VERSION, "mode": mode, "jobs": len(jobs), "failures": failures,
               "manifest_sha": manifest_sha}
    dump_atomic(out_dir / "eval_summary.json", summary)
    print(json.dumps(summary), flush=True)
    if failures:
        raise SystemExit(2)


def cmd_timing(args):
    code_root = Path(args.code_root).resolve()
    verify_manifest(code_root)
    out = Path(args.out).resolve()
    out.mkdir(parents=True)
    for name in ("prototype_control.cpp", "transfer_kernel.cpp"):
        shutil.copyfile(Path(code_root) / "archived" / name, out / name)
    require(args.seed == 9900, "Timing uses engineering seed 9900")
    require(args.encoding in tc.ENCODERS, "Unknown encoding")
    checkpoints = parse_ints(args.checkpoints)
    compile_wall = time.monotonic()
    acting, acting_command, acting_seconds = pc.build_acting(out)
    supervised, kernel_command, compiler = transfer.build_kernel(out)
    compile_wall = time.monotonic() - compile_wall
    data_wall = time.monotonic()
    arrays = pc.data_for(args.seed, args.episodes)
    data_wall = time.monotonic() - data_wall
    encode_wall = time.monotonic()
    tables, _, _ = legacy.encode_layout(args.seed, pc.PHASE, arrays["encoder_cues"],
                                        arrays["encoder_actions"], cue_length=5, pair_length=5)
    encode_wall = time.monotonic() - encode_wall
    rnn = legacy.initialize(args.seed, pc.PHASE)
    actor = pc.initial_head(args.seed, "actor", 4)
    critic = pc.initial_head(args.seed, "critic", 1)
    result = tc.run_tuned(acting, supervised, arrays, args.encoding, args.warmup, checkpoints,
                          args.episodes, tables, rnn, actor, critic, tc.TunedConfig())
    run_wall = result["wall_seconds"]
    run_cpu = sum(result["cpu_seconds"].values())
    layouts_per_trial, trials, workers = len(DEVELOPMENT_SEEDS), TRIALS_PER_ENCODING, \
        TUNE_WORKERS_DEFAULT
    per_layout = run_wall + data_wall + encode_wall
    per_trial = layouts_per_trial * per_layout
    per_encoding_wall = trials / workers * per_trial
    per_encoding_cpu = trials * layouts_per_trial * (run_cpu + data_wall + encode_wall)
    summary = {
        "version": VERSION, "seed": args.seed, "encoding": args.encoding,
        "episodes": args.episodes, "warmup": args.warmup, "checkpoints": checkpoints,
        "compiler": compiler, "build_commands": [acting_command, kernel_command],
        "measured": {"run_wall_seconds": run_wall, "run_cpu_seconds": run_cpu,
                     "data_wall_seconds": data_wall, "encode_wall_seconds": encode_wall,
                     "compile_wall_seconds": compile_wall,
                     "per_layout_wall_estimate": per_layout,
                     "final_checkpoint_metrics": result["scores"][str(checkpoints[-1])]["control"]},
        "projection": {
            "note": "tuning stage: 60 trials x 8 layouts per encoding, "
                    f"{workers} workers per encoding, four encodings per host, one dispatcher each",
            "layouts_per_trial": layouts_per_trial, "trials_per_encoding": trials,
            "workers_per_encoding": workers, "encodings_per_host": 4,
            "per_trial_wall_seconds": per_trial,
            "per_encoding_wall_seconds": per_encoding_wall,
            "stage_wall_seconds_estimate": per_encoding_wall,
            "stage_wall_hours_estimate": per_encoding_wall / 3600.0,
            "per_encoding_cpu_seconds": per_encoding_cpu,
            "stage_cpu_hours_estimate": per_encoding_cpu * 4 / 3600.0,
            "exceeds_four_hours": bool(per_encoding_wall > 4 * 3600.0)},
        "environment": tc.environment_fields([sys.executable, *sys.argv]),
        "manifest_sha": sha256_file(code_root / "SOURCE.sha256"),
    }
    dump_atomic(out / "timing_summary.json", summary)
    print(json.dumps(summary["projection"]), flush=True)


# ------------------------------------------------------------------ analyze


def layout_metrics(eval_dir, encoding, setting, seed):
    path = Path(eval_dir) / encoding / setting / f"layout_{seed}" / "result.json"
    require(path.exists(), f"Missing evaluation result {path}")
    record = json.loads(path.read_text())
    require(record["state"] == "COMPLETE", f"Incomplete evaluation {path}")
    metrics = record["layouts"][str(seed)]
    return {"encoding": encoding, "setting": setting, "layout_seed": seed,
            "checkpoint": record["checkpoints"][-1],
            "mean_steps": metrics["mean_steps"], "success": metrics["success"],
            "discounted_return": metrics["discounted_return"],
            "mean_collisions": metrics["mean_collisions"],
            "accuracy_pct": 100.0 * metrics["accuracy"], "nll": metrics["nll"]}


def build_long_table(eval_dir, heldout, dev, floor, split_a, split_b, encodings):
    rows = []
    for encoding in encodings:
        for setting in ("default", "selected"):
            for seed in heldout:
                row = layout_metrics(eval_dir, encoding, setting, seed)
                row["split"] = "heldout_a" if seed in split_a else "heldout_b"
                row["floor_moves"] = floor
                rows.append(row)
        for seed in dev:
            row = layout_metrics(eval_dir, encoding, "default", seed)
            row["split"] = "dev"
            row["floor_moves"] = floor
            rows.append(row)
    return rows


def student_interval(differences):
    values = np.asarray(differences, dtype=np.float64)
    count = len(values)
    require(count >= 2, "Interval needs at least two layouts")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    t_critical = student_t_ppf(0.975, count - 1)
    half = t_critical * sd / math.sqrt(count)
    return {"mean": mean, "ci_low": mean - half, "ci_high": mean + half,
            "ci_halfwidth": half, "n": count, "t_critical": t_critical}


FAMILY_ENCODINGS = ("cue_presence", "cue_count", "pair_presence", "pair_count")


def final_estimands(eval_dir, heldout, split_a, split_b, encodings):
    missing_family = [name for name in FAMILY_ENCODINGS if name not in encodings]
    require(not missing_family,
            f"T2, T3 and the specific pair-vs-cue contrasts need {FAMILY_ENCODINGS}; "
            f"missing {missing_family}")
    values = {}
    for outcome in OUTCOMES:
        for encoding in encodings:
            for setting in ("default", "selected"):
                for seed in heldout:
                    values[(outcome, encoding, setting, seed)] = \
                        layout_metrics(eval_dir, encoding, setting, seed)[outcome]
    rows, details = [], {}
    for outcome in OUTCOMES:
        for split_name, seeds in (("heldout_a", list(split_a)),
                                  ("heldout_b", list(split_b)),
                                  ("union", list(heldout))):
            # T1 per encoding: default minus tuned (for trip length, positive means tuned faster).
            for encoding in encodings:
                differences = [values[(outcome, encoding, "default", seed)] -
                               values[(outcome, encoding, "selected", seed)] for seed in seeds]
                rows.append({"estimand": "T1", "outcome": outcome, "encoding": encoding,
                             "setting": "default_minus_selected", "split": split_name,
                             **student_interval(differences)})
                details[f"T1/{outcome}/{encoding}/{split_name}"] = differences
            # T2: pair minus cue averaged over presence and counts, per setting.
            for setting in ("default", "selected"):
                differences = []
                for seed in seeds:
                    presence = values[(outcome, "pair_presence", setting, seed)] - \
                        values[(outcome, "cue_presence", setting, seed)]
                    counts = values[(outcome, "pair_count", setting, seed)] - \
                        values[(outcome, "cue_count", setting, seed)]
                    differences.append(0.5 * (presence + counts))
                rows.append({"estimand": "T2", "outcome": outcome, "encoding": "pair_vs_cue",
                             "setting": setting, "split": split_name,
                             **student_interval(differences)})
                details[f"T2/{outcome}/{setting}/{split_name}"] = differences
            # T3: T2 under tuned minus T2 under default, paired per layout.
            differences = []
            for seed in seeds:
                tuned = 0.5 * ((values[(outcome, "pair_presence", "selected", seed)] -
                                values[(outcome, "cue_presence", "selected", seed)]) +
                               (values[(outcome, "pair_count", "selected", seed)] -
                                values[(outcome, "cue_count", "selected", seed)]))
                base = 0.5 * ((values[(outcome, "pair_presence", "default", seed)] -
                               values[(outcome, "cue_presence", "default", seed)]) +
                              (values[(outcome, "pair_count", "default", seed)] -
                               values[(outcome, "cue_count", "default", seed)]))
                differences.append(tuned - base)
            rows.append({"estimand": "T3", "outcome": outcome, "encoding": "pair_vs_cue",
                         "setting": "tuned_minus_default", "split": split_name,
                         **student_interval(differences)})
            details[f"T3/{outcome}/{split_name}"] = differences
            # Specific contrasts (Amendment A4.3 adds the presence pair): per setting.
            for setting in ("default", "selected"):
                for name, tuned_arm, cue_arm in (
                        ("pair_count_minus_cue_count", "pair_count", "cue_count"),
                        ("pair_presence_minus_cue_presence", "pair_presence", "cue_presence")):
                    outcomes = OUTCOMES if tuned_arm == "pair_count" else \
                        ("mean_steps", "accuracy_pct")
                    if outcome not in outcomes:
                        continue
                    differences = [values[(outcome, tuned_arm, setting, seed)] -
                                   values[(outcome, cue_arm, setting, seed)] for seed in seeds]
                    rows.append({"estimand": name, "outcome": outcome,
                                 "encoding": f"{tuned_arm}_vs_{cue_arm}", "setting": setting,
                                 "split": split_name, **student_interval(differences)})
                    details[f"{name}/{outcome}/{setting}/{split_name}"] = differences
    return rows, details


def write_csv(path, rows):
    require(rows, f"No rows for {path}")
    fields = list(rows[0])
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    partial = Path(str(path) + ".partial")
    with partial.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial, path)


def analyze_smoke(tune_dir, out):
    """Engineering summary of a smoke tuning run (not the final estimands)."""
    rows = []
    encodings = sorted(path.name for path in Path(tune_dir).iterdir()
                       if (path / "study.sqlite").exists())
    require(encodings, f"No studies under {tune_dir}")
    for encoding in encodings:
        result_paths = sorted((Path(tune_dir) / encoding / "trials").glob("trial_*/result.json"))
        require(result_paths, f"No trial results for {encoding}")
        for path in result_paths:
            record = json.loads(path.read_text())
            for seed, metrics in record["layouts"].items():
                rows.append({"encoding": encoding, "trial": record["trial"],
                             "layout_seed": int(seed), "objective": record["objective"],
                             "mean_steps": metrics["mean_steps"], "success": metrics["success"],
                             "discounted_return": metrics["discounted_return"],
                             "mean_collisions": metrics["mean_collisions"],
                             "accuracy_pct": 100.0 * metrics["accuracy"], "nll": metrics["nll"]})
    write_csv(out / "smoke_long_table.csv", rows)
    summary = {"version": VERSION, "note": "engineering smoke summary; not a scientific estimand",
               "tune_dir": str(tune_dir), "rows": len(rows), "per_encoding": {}}
    for encoding in encodings:
        objectives = [row["objective"] for row in rows if row["encoding"] == encoding]
        trials = sorted({row["trial"] for row in rows if row["encoding"] == encoding})
        summary["per_encoding"][encoding] = {"trials": trials, "objective_min": min(objectives),
                                             "objective_all": objectives}
    dump_atomic(out / "smoke_analysis.json", summary)
    print(json.dumps({"rows": len(rows)}), flush=True)


def cmd_analyze(args):
    out = Path(args.out).resolve()
    require(not out.exists(), f"Refusing to reuse existing analysis directory {out}")
    out.mkdir(parents=True)
    if args.smoke:
        analyze_smoke(Path(args.smoke).resolve(), out)
        return
    require(args.eval_dir is not None, "analyze needs --eval-dir or --smoke")
    code_root = Path(args.code_root).resolve()
    manifest_sha = verify_manifest(code_root)  # Amendment A4.7
    eval_dir = Path(args.eval_dir).resolve()
    heldout = parse_ints(args.heldout)
    dev = parse_ints(args.dev)
    floor = shortest_path_floor(np.ascontiguousarray(env_grid()[0], dtype=np.uint8))
    if args.fixture:
        require_fixture_seeds(heldout + dev)
        require_fixture_path(out)
        require(len(heldout) >= 4 and len(heldout) % 2 == 0,
                "Fixture analyze needs an even number of at least four held-out layouts")
        split_a, split_b = heldout[:len(heldout) // 2], heldout[len(heldout) // 2:]
    else:
        require(set(heldout) == set(HELDOUT_A_SEEDS) | set(HELDOUT_B_SEEDS),
                "Scientific analyze requires exactly the held-out layouts 9910-9925,59410-59425")
        require(set(dev) == set(DEVELOPMENT_SEEDS),
                "Scientific analyze requires exactly the development layouts 59310-59317")
        split_a, split_b = [s for s in heldout if s in HELDOUT_A_SEEDS], \
            [s for s in heldout if s in HELDOUT_B_SEEDS]
    mode = "fixture" if args.fixture else "scientific"
    if args.fixture:
        encodings = tuple(name for name in tc.ENCODERS if
                          (eval_dir / name / "default" / f"layout_{heldout[0]}" / "result.json").exists())
        require(encodings, "Fixture analyze found no evaluation results")
    else:
        encodings = tc.ENCODERS
    rows = build_long_table(eval_dir, heldout, dev, floor, split_a, split_b, encodings)
    write_csv(out / "long_table.csv", [{**row, "mode": mode} for row in rows])
    estimands, details = final_estimands(eval_dir, heldout, split_a, split_b, encodings)
    write_csv(out / "estimands.csv", [{**row, "mode": mode} for row in estimands])
    union_t2 = next(row for row in estimands if row["estimand"] == "T2" and
                    row["outcome"] == "mean_steps" and row["setting"] == "selected" and
                    row["split"] == "union")
    # Pre-registered reading of T2 on the union of 32 layouts, Amendment A4.4 wording.
    if union_t2["ci_low"] > 0:
        reading = ("interval entirely above zero: a residual cost of pair indexing is "
                   "detected under tuning (H-robust)")
    elif union_t2["ci_high"] < 0:
        reading = ("interval entirely below zero: the ordering reverses (H-tuning), "
                   "read together with T3")
    else:
        reading = ("interval contains zero: no residual cost is detected. The upper limit "
                   "of the interval is the largest residual cost compatible with the data. "
                   "This is not evidence that the cost is zero.")
    analysis = {"version": VERSION, "mode": mode, "eval_dir": str(eval_dir),
                "heldout": heldout, "split_heldout_a": split_a, "split_heldout_b": split_b,
                "n_heldout_a": len(split_a), "n_heldout_b": len(split_b),
                "encodings": list(encodings),
                "shortest_path_floor": {"mean_moves": floor, "cells": 99,
                                        "method": "breadth-first search on the destination table",
                                        "protocol_reference": "Amendment A4.5"},
                "estimands": estimands,
                "paired_differences": {key: [float(value) for value in differences]
                                       for key, differences in details.items()},
                "T2_union_mean_steps_tuned": {**union_t2, "pre_registered_reading": reading},
                "manifest_sha": manifest_sha}
    dump_atomic(out / "estimands.json", analysis)
    print(json.dumps({"rows": len(rows), "estimands": len(estimands),
                      "floor_moves": floor,
                      "T2_union_reading": reading}), flush=True)


# ----------------------------------------------------------------- readback


def readback_run(layout_json_path, destinations):
    record = json.loads(Path(layout_json_path).read_text())
    seed = record["seed"]
    checkpoint = record["checkpoints"][-1]
    budget = {"episodes": record["episodes"], "warmup": record["warmup"],
              "checkpoints": list(record["checkpoints"])}
    npz_path = Path(layout_json_path).parent / f"tapes_{seed}.npz"
    require(npz_path.exists(), f"Missing tape archive {npz_path}")
    prefix = f"{record['encoding']}__final"
    with np.load(npz_path, allow_pickle=False) as archive:
        actions = archive[f"{prefix}_actions"]
        starts = archive["evaluation_starts"]
        stored = {name: archive[f"{prefix}_{name}"] for name in tc.TAPE_FIELDS if name != "actions"}
    goal, gamma, horizon = pc.GOAL, pc.GAMMA, pc.HORIZON
    count = len(starts)
    require(actions.shape == (count, horizon), "Tape shape mismatch")
    steps = np.zeros(count, dtype=np.int64)
    hits = np.zeros(count, dtype=bool)
    collisions = np.zeros(count, dtype=np.int64)
    returns = np.zeros(count, dtype=np.float64)
    for trip in range(count):
        cell = int(starts[trip])
        require(cell != goal, "Evaluation start at the goal")
        for step in range(horizon):
            action = int(actions[trip, step])
            require(0 <= action < 4, f"Invalid action in tape {npz_path} trip {trip}")
            arrival = int(destinations[cell, action])
            wall = arrival == cell
            hit = arrival == goal
            steps[trip] += 1
            collisions[trip] += wall
            returns[trip] += gamma ** step * ((1.0 if hit else 0.0) - 0.02 - (0.10 if wall else 0.0))
            hits[trip] = hit
            cell = arrival
            if hit:
                break
        require(bool(np.all(actions[trip, steps[trip]:] == 255)),
                f"Non-padding actions after terminal in {npz_path} trip {trip}")
    control = record["scores"][str(checkpoint)]["control"]
    recomputed = {"episodes": count, "mean_steps": float(steps.mean()),
                  "success": float(hits.mean()), "discounted_return": float(returns.mean()),
                  "mean_collisions": float(collisions.mean()),
                  "hits": int(hits.sum()), "transitions": int(steps.sum())}
    exact = {"episodes": recomputed["episodes"] == control["episodes"],
             "hits": recomputed["hits"] == control["hits"],
             "transitions": recomputed["transitions"] == control["transitions"],
             "mean_steps": recomputed["mean_steps"] == control["mean_steps"],
             "success": recomputed["success"] == control["success"],
             "mean_collisions": recomputed["mean_collisions"] == control["mean_collisions"]}
    return_diff = abs(recomputed["discounted_return"] - control["discounted_return"])
    tape_checks = {"steps": bool(np.array_equal(stored["steps"].astype(np.int64), steps)),
                   "hits": bool(np.array_equal(stored["hits"].astype(bool), hits)),
                   "collisions": bool(np.array_equal(stored["collisions"].astype(np.int64),
                                                     collisions))}
    returns_diff = float(np.max(np.abs(stored["returns"] - returns)))
    passed = (all(exact.values()) and return_diff <= 1e-12 and all(tape_checks.values()) and
              returns_diff <= 1e-12)
    return {"layout_json": str(layout_json_path), "seed": seed, "encoding": record["encoding"],
            "checkpoint": checkpoint, "budget": budget,
            "recomputed": recomputed, "reported": control,
            "metric_exact_checks": {key: bool(value) for key, value in exact.items()},
            "discounted_return_abs_diff": return_diff,
            "tape_field_checks": tape_checks, "tape_returns_max_abs_diff": returns_diff,
            "pass": bool(passed)}


def cmd_readback(args):
    code_root = Path(args.code_root).resolve()
    manifest_sha = verify_manifest(code_root)  # Amendment A4.7
    out = Path(args.out).resolve()
    require(not out.exists(), f"Refusing to reuse existing readback directory {out}")
    out.mkdir(parents=True)
    if args.fixture:
        require_fixture_path(out)
    destinations = np.ascontiguousarray(env_grid()[0], dtype=np.uint8)
    paths = []
    for pattern in args.paths.split(","):
        pattern = pattern.strip()
        require(pattern, "Empty readback path pattern")
        matches = sorted(globlib.glob(pattern, recursive=True))
        require(matches, f"No match for {pattern}")
        paths.extend(match for match in matches if Path(match).name.startswith("layout_"))
    require(paths, "No layout records matched")
    results, failed = [], 0
    for layout_json in paths:
        try:
            result = readback_run(layout_json, destinations)
            if not args.fixture:
                # Amendment A4.6: scientific readback applies only to full-budget records.
                require(result["budget"]["episodes"] == PROTOCOL_EPISODES and
                        result["budget"]["warmup"] == PROTOCOL_WARMUP and
                        tuple(result["budget"]["checkpoints"]) == PROTOCOL_CHECKPOINTS,
                        f"Scientific readback requires the protocol budget, got {result['budget']}")
            results.append(result)
        except (ValueError, AssertionError, OSError, KeyError) as error:
            failed += 1
            results.append({"layout_json": str(layout_json), "pass": False, "error": str(error)})
    report = {"version": VERSION, "mode": "fixture" if args.fixture else "scientific",
              "runs": len(results), "failed": failed,
              "pass": failed == 0 and all(item["pass"] for item in results),
              "manifest_sha": manifest_sha, "results": results}
    dump_atomic(out / "readback_report.json", report)
    print(json.dumps({"runs": report["runs"], "failed": failed, "pass": report["pass"]}),
          flush=True)
    if not report["pass"]:
        raise SystemExit(1)


# -------------------------------------------------------------------- smoke


def cmd_smoke(args):
    code_root = Path(args.code_root).resolve()
    verify_manifest(code_root)
    out = Path(args.out).resolve()
    require(not out.exists(), f"Refusing to reuse existing smoke directory {out}")
    out.mkdir(parents=True)
    encodings = parse_encodings(args.encodings) if args.encodings else ("cue_count", "pair_count")
    seed = args.seed
    require(seed == 59000, "Smoke uses engineering seed 59000")
    trials, workers = args.trials, args.workers
    episodes, warmup, checkpoints = args.episodes, args.warmup, parse_ints(args.checkpoints)
    report = {"version": VERSION, "seed": seed, "encodings": encodings, "trials": trials,
              "workers": workers, "episodes": episodes, "warmup": warmup,
              "checkpoints": checkpoints, "manifest_sha": sha256_file(code_root / "SOURCE.sha256")}
    tune_dir = out / "tune"
    summaries = {}
    for encoding in encodings:
        summaries[encoding] = run_dispatcher(encoding, tune_dir, [seed], trials, workers,
                                             episodes, warmup, checkpoints, code_root,
                                             min_complete=trials, mode="smoke")
        require(summaries[encoding]["status"] == "complete",
                f"Smoke dispatcher for {encoding} ended {summaries[encoding]['status']}")
    report["tune_summaries"] = summaries
    import optuna
    selection_dir = out / "selection"
    selection_dir.mkdir()
    selections = {}
    for encoding in encodings:
        study = optuna.load_study(storage=f"sqlite:///{tune_dir / encoding / 'study.sqlite'}",
                                  study_name=f"{VERSION}__{encoding}")
        completes = [trial for trial in study.trials
                     if trial.state == optuna.trial.TrialState.COMPLETE]
        require(completes, f"No COMPLETE smoke trials for {encoding}")
        best = min(completes, key=lambda trial: (trial.value, trial.number))
        selection = {"version": VERSION, "encoding": encoding, "trial_number": best.number,
                     "value": best.value, "params": best.params,
                     "rule": "smallest COMPLETE objective; ties to the smaller trial number"}
        dump_atomic(selection_dir / f"{encoding}_selection.json", selection)
        selections[encoding] = selection
    report["selections"] = selections
    analyze_dir = out / "analyze"
    analyze_dir.mkdir()
    analyze_smoke(tune_dir, analyze_dir)
    readback_dir = out / "readback"
    readback_dir.mkdir()
    layout_jsons = sorted(tune_dir.glob("*/trials/*/layout_*.json"))
    require(layout_jsons, "No smoke layout records found")
    readback_results, readback_failures = [], 0
    for layout_json in layout_jsons:
        try:
            readback_results.append(readback_run(layout_json,
                                                 np.ascontiguousarray(env_grid()[0], dtype=np.uint8)))
        except (ValueError, AssertionError, OSError, KeyError) as error:
            readback_failures += 1
            readback_results.append({"layout_json": str(layout_json), "pass": False,
                                     "error": str(error)})
    report["readback"] = {"runs": len(readback_results), "failed": readback_failures,
                          "pass": readback_failures == 0 and
                          all(item["pass"] for item in readback_results)}
    dump_atomic(readback_dir / "readback_report.json",
                {"version": VERSION, "runs": len(readback_results),
                 "failed": readback_failures, "pass": report["readback"]["pass"],
                 "results": readback_results})
    refusal = {}
    try:
        run_dispatcher(encodings[0], tune_dir, [seed], trials, workers, episodes, warmup,
                       checkpoints, code_root, min_complete=trials, mode="smoke")
        refusal["rerun_refused"] = False
    except ValueError as error:
        refusal["rerun_refused"] = "Refusing to reuse" in str(error)
        refusal["refusal_message"] = str(error)
    report["lifecycle"] = refusal
    inventory = {}
    for encoding in encodings:
        for trial_dir in sorted((tune_dir / encoding / "trials").glob("trial_*")):
            for name in ("params.json", "result.json", "worker.log",
                         f"layout_{seed}.json", f"tapes_{seed}.npz"):
                path = trial_dir / name
                ok = path.exists()
                if ok and name.endswith(".json"):
                    try:
                        json.loads(path.read_text())
                    except json.JSONDecodeError:
                        ok = False
                inventory[f"{encoding}/{trial_dir.name}/{name}"] = ok
        for name in ("study.sqlite", "tune_summary.json", "trials_export.csv", "dispatcher.log"):
            inventory[f"{encoding}/{name}"] = (tune_dir / encoding / name).exists()
        inventory[f"selection/{encoding}_selection.json"] = \
            (selection_dir / f"{encoding}_selection.json").exists()
    inventory["analyze/smoke_long_table.csv"] = (analyze_dir / "smoke_long_table.csv").exists()
    inventory["analyze/smoke_analysis.json"] = (analyze_dir / "smoke_analysis.json").exists()
    inventory["readback/readback_report.json"] = (readback_dir / "readback_report.json").exists()
    report["inventory"] = inventory
    report["pass"] = bool(report["readback"]["pass"] and refusal.get("rerun_refused") and
                          all(inventory.values()) and
                          all(item["status"] == "complete" for item in summaries.values()))
    dump_atomic(out / "smoke_report.json", report)
    print(json.dumps({"pass": report["pass"], "readback_failures": readback_failures,
                      "rerun_refused": refusal.get("rerun_refused"),
                      "inventory_failures": [name for name, ok in inventory.items() if not ok]}),
          flush=True)
    if not report["pass"]:
        raise SystemExit(1)


# -------------------------------------------------------------------- main


def add_code_root(launch):
    # Subparser-level override; the main parser carries the default so the flag
    # is accepted both before and after the subcommand name.
    launch.add_argument("--code-root", default=argparse.SUPPRESS,
                        help="deployed snapshot root containing SOURCE.sha256")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", default=str(CODE_ROOT),
                        help="deployed snapshot root containing SOURCE.sha256")
    sub = parser.add_subparsers(dest="command", required=True)

    launch = sub.add_parser("selftest")
    add_code_root(launch)
    launch.add_argument("--out", type=Path, default=None)

    launch = sub.add_parser("equivalence")
    add_code_root(launch)
    launch.add_argument("--archived-run", type=Path, required=True)
    launch.add_argument("--out", type=Path, required=True)

    launch = sub.add_parser("compare-hosts")
    add_code_root(launch)
    launch.add_argument("--run-a", type=Path, required=True)
    launch.add_argument("--run-b", type=Path, required=True)
    launch.add_argument("--out", type=Path, required=True)

    launch = sub.add_parser("tune")
    add_code_root(launch)
    launch.add_argument("--run", type=Path, required=True)
    launch.add_argument("--encodings", required=True)
    launch.add_argument("--layouts", required=True)
    launch.add_argument("--trials", type=int, default=TRIALS_PER_ENCODING)
    launch.add_argument("--workers", type=int, default=TUNE_WORKERS_DEFAULT)
    launch.add_argument("--episodes", type=int, default=5000)
    launch.add_argument("--warmup", type=int, default=200)
    launch.add_argument("--checkpoints", default="200,500,1000,2500,5000")
    launch.add_argument("--no-tapes", action="store_true")
    launch.add_argument("--fixture", action="store_true",
                        help="engineering mode: fixture seed block and reduced budget only")

    launch = sub.add_parser("select")
    add_code_root(launch)
    launch.add_argument("--run", type=Path, required=True)
    launch.add_argument("--encodings", default=None)
    launch.add_argument("--fixture", action="store_true",
                        help="engineering mode: fixture study directory only")

    launch = sub.add_parser("dev-default")
    add_code_root(launch)
    launch.add_argument("--run", type=Path, required=True)
    launch.add_argument("--layouts", default="59310-59317")
    launch.add_argument("--encodings", default=None,
                        help="subset allowed only with --fixture")
    launch.add_argument("--workers", type=int, default=EVALUATE_WORKERS_DEFAULT)
    launch.add_argument("--episodes", type=int, default=5000)
    launch.add_argument("--warmup", type=int, default=200)
    launch.add_argument("--checkpoints", default="200,500,1000,2500,5000")
    launch.add_argument("--fixture", action="store_true",
                        help="engineering mode: fixture seed block and reduced budget only")

    launch = sub.add_parser("evaluate")
    add_code_root(launch)
    launch.add_argument("--run", type=Path, required=True)
    launch.add_argument("--selections", required=True,
                        help="comma-separated directories holding <encoding>/selection.json")
    launch.add_argument("--heldout", default="9910-9925,59410-59425")
    launch.add_argument("--dev", default="59310-59317")
    launch.add_argument("--encodings", default=None,
                        help="subset allowed only with --fixture")
    launch.add_argument("--workers", type=int, default=EVALUATE_WORKERS_DEFAULT)
    launch.add_argument("--episodes", type=int, default=5000)
    launch.add_argument("--warmup", type=int, default=200)
    launch.add_argument("--checkpoints", default="200,500,1000,2500,5000")
    launch.add_argument("--fixture", action="store_true",
                        help="engineering mode: fixture seed block and reduced budget only")

    launch = sub.add_parser("analyze")
    add_code_root(launch)
    launch.add_argument("--eval-dir", type=Path, default=None)
    launch.add_argument("--out", type=Path, required=True)
    launch.add_argument("--heldout", default="9910-9925,59410-59425")
    launch.add_argument("--dev", default="59310-59317")
    launch.add_argument("--smoke", type=Path, default=None,
                        help="smoke tune run directory: engineering summary only")
    launch.add_argument("--fixture", action="store_true",
                        help="engineering mode: fixture seed block only")

    launch = sub.add_parser("readback")
    add_code_root(launch)
    launch.add_argument("--paths", required=True,
                        help="comma-separated glob patterns of layout_*.json records")
    launch.add_argument("--out", type=Path, required=True)
    launch.add_argument("--fixture", action="store_true",
                        help="engineering mode: fixture records, reduced budgets accepted")

    launch = sub.add_parser("smoke")
    add_code_root(launch)
    launch.add_argument("--out", type=Path, required=True)
    launch.add_argument("--seed", type=int, default=59000)
    launch.add_argument("--encodings", default=None)
    launch.add_argument("--trials", type=int, default=3)
    launch.add_argument("--workers", type=int, default=2)
    launch.add_argument("--episodes", type=int, default=60)
    launch.add_argument("--warmup", type=int, default=20)
    launch.add_argument("--checkpoints", default="60")

    launch = sub.add_parser("timing")
    add_code_root(launch)
    launch.add_argument("--out", type=Path, required=True)
    launch.add_argument("--seed", type=int, default=9900)
    launch.add_argument("--encoding", default="pair_count")
    launch.add_argument("--episodes", type=int, default=5000)
    launch.add_argument("--warmup", type=int, default=200)
    launch.add_argument("--checkpoints", default="200,500,1000,2500,5000")

    launch = sub.add_parser("run-trial")
    add_code_root(launch)
    launch.add_argument("--trial-dir", type=Path, required=True)
    launch.add_argument("--encoding", required=True)
    launch.add_argument("--trial", type=int, required=True)
    launch.add_argument("--layouts", required=True)
    launch.add_argument("--params-file", type=Path, required=True)
    launch.add_argument("--kernels-dir", type=Path, required=True)
    launch.add_argument("--episodes", type=int, required=True)
    launch.add_argument("--warmup", type=int, required=True)
    launch.add_argument("--checkpoints", required=True)
    launch.add_argument("--save-tapes", action="store_true")
    launch.add_argument("--mode", default="scientific",
                        choices=("scientific", "fixture", "smoke"),
                        help="stamps every record; scientific is the default")
    return parser


def main():
    args = build_parser().parse_args()
    commands = {
        "selftest": cmd_selftest, "equivalence": cmd_equivalence,
        "compare-hosts": cmd_compare_hosts, "tune": cmd_tune, "select": cmd_select,
        "dev-default": cmd_dev_default, "evaluate": cmd_evaluate, "analyze": cmd_analyze,
        "readback": cmd_readback, "smoke": cmd_smoke, "timing": cmd_timing,
        "run-trial": cmd_run_trial,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
