#!/usr/bin/env python3
"""Frozen assay-v1. Run 'smoke', 'full', or 'report' with an output path."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


SIDE = SYMBOLS = 10
STATES = SIDE * SIDE
# Left, right, up, down, matching GridWorld.get_true_matrices().
MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0))
LAYOUTS = ("shuffled", "banded")
LENGTHS = (3, 5, 10, 20)
GAMMAS = (0.8, 0.9)
HISTORIES = (0, 1, 3)
OBSERVATIONS = 128
MAX_LAG = 64
DESIGNS = {"smoke": ((701, 702), 12), "full": (tuple(range(4100, 4116)), 200)}
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
METHODS = ("binary", "count", "population_count", "identity", "marginal", "directed")
PRIMARY = (5, 0.8)
T_CRITICAL = {2: 12.706205, 16: 2.131449}
TOL = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stochastic(matrix, name):
    require(np.isfinite(matrix).all() and (matrix >= 0).all(), f"Invalid {name}")
    np.testing.assert_allclose(matrix.sum(axis=-1), 1, atol=TOL, rtol=0, err_msg=name)


def grid():
    states = np.arange(STATES)
    row, col = np.divmod(states, SIDE)
    destinations = np.stack([
        np.clip(row + dr, 0, SIDE - 1) * SIDE + np.clip(col + dc, 0, SIDE - 1)
        for dr, dc in MOVES
    ], axis=1)
    transition = np.eye(STATES)[destinations].mean(axis=1)
    prior = np.full(STATES, 1 / STATES)
    stochastic(transition, "latent transition")
    np.testing.assert_allclose(prior @ transition, prior, atol=TOL, rtol=0)
    np.testing.assert_array_equal(transition, transition.T)
    return destinations, transition, prior


def paths_and_layouts(seed, n_paths, destinations):
    layout_seed, trajectory_seed = np.random.SeedSequence(seed).spawn(2)
    banded = np.arange(STATES) // SIDE
    shuffled = np.random.default_rng(layout_seed).permutation(banded)
    trajectory_rng = np.random.default_rng(trajectory_seed)
    paths = np.empty((n_paths, OBSERVATIONS), dtype=np.uint8)
    paths[:, 0] = trajectory_rng.integers(STATES, size=n_paths)
    actions = trajectory_rng.integers(len(MOVES), size=(n_paths, OBSERVATIONS - 1))
    for step in range(OBSERVATIONS - 1):
        paths[:, step + 1] = destinations[paths[:, step], actions[:, step]]
    return paths, np.stack((shuffled, banded))


def row_normalize(matrix, fallback):
    sums = matrix.sum(axis=1)
    missing = sums == 0
    result = np.broadcast_to(fallback, matrix.shape).copy()
    np.divide(matrix, sums[:, None], out=result, where=~missing[:, None])
    return result, missing


def population_references(layout, transition, prior, fallback):
    emission = np.eye(SYMBOLS)[layout]
    state_observation = emission.T * prior
    mass = state_observation.sum(axis=1)
    posterior = state_observation / mass[:, None]
    propagated = emission
    joint = []
    for _ in range(max(LENGTHS)):
        joint.append(state_observation @ propagated)
        propagated = transition @ propagated
    np.testing.assert_allclose(joint[0] / mass[:, None], np.eye(SYMBOLS), atol=TOL, rtol=0)

    targets = np.stack([
        (1 - gamma) * (posterior @ np.linalg.solve(np.eye(STATES) - gamma * transition, emission))
        for gamma in GAMMAS
    ])
    grams = []
    estimates = []
    misses = []
    for length in LENGTHS:
        gram = length * joint[0]
        for lag in range(1, length):
            gram += (length - lag) * (joint[lag] + joint[lag].T)
        np.testing.assert_allclose(gram.sum(axis=1), length ** 2 * mass, atol=TOL, rtol=0)
        estimate, missing = row_normalize(gram, fallback)
        grams.append(gram)
        estimates.append(estimate)
        misses.append(missing)
    return targets, np.stack(grams), np.stack(estimates), np.stack(misses), np.trace(joint[1])


def empirical_lags(symbol_paths, fallback):
    conditionals = []
    misses = []
    for lag in range(MAX_LAG + 1):
        earlier = symbol_paths[:, :OBSERVATIONS - lag]
        later = symbol_paths[:, lag:]
        pair_ids = SYMBOLS * earlier + later
        counts = np.bincount(pair_ids.ravel(), minlength=SYMBOLS ** 2).reshape(SYMBOLS, SYMBOLS)
        conditional, missing = row_normalize(counts, fallback)
        conditionals.append(conditional)
        misses.append(missing)
    conditionals = np.stack(conditionals)
    misses = np.stack(misses)
    stochastic(conditionals, "empirical lag conditionals")
    np.testing.assert_array_equal(conditionals[0, ~misses[0]], np.eye(SYMBOLS)[~misses[0]])
    np.testing.assert_array_equal(conditionals[0, misses[0]], np.tile(fallback, (misses[0].sum(), 1)))
    directed = []
    for gamma in GAMMAS:
        weights = gamma ** np.arange(MAX_LAG + 1)
        directed.append(np.einsum("l,lij->ij", weights / weights.sum(), conditionals))
    return np.stack(directed), misses


def next_symbol_entropies(layout, destinations):
    """Enumerate equiprobable (initial cell, action sequence) cases exactly."""
    entropies = []
    actions = len(MOVES)
    for history in HISTORIES:
        # Encode o_0, a_0, o_1, ..., o_h, a_h as a mixed-radix integer.
        # The next symbol supplies the last digit of the joint key.
        history_ids = []
        next_symbols = []
        for sequence in itertools.product(range(actions), repeat=history + 1):
            state = np.arange(STATES)
            key = layout[state]
            for action in sequence[:-1]:
                state = destinations[state, action]
                key = (key * actions + action) * SYMBOLS + layout[state]
            current_action = sequence[-1]
            history_ids.append(key * actions + current_action)
            next_symbols.append(layout[destinations[state, current_action]])
        keys, inverse, history_counts = np.unique(
            np.concatenate(history_ids), return_inverse=True, return_counts=True
        )
        joint_counts = np.bincount(
            inverse * SYMBOLS + np.concatenate(next_symbols),
            minlength=keys.size * SYMBOLS,
        ).reshape(-1, SYMBOLS)
        hist_idx, obs_idx = np.nonzero(joint_counts)
        frequencies = joint_counts[hist_idx, obs_idx]
        conditional = frequencies / history_counts[hist_idx]
        entropies.append(-np.dot(frequencies, np.log2(conditional)) / history_counts.sum())
    entropies = np.array(entropies)
    require(np.isfinite(entropies).all() and (entropies >= 0).all(), "Invalid entropy")
    require((np.diff(entropies) <= TOL).all(), "Conditional entropy increased with history")
    return entropies


def evaluate_layout(layout, symbol_paths, destinations, transition, prior):
    occupancy = np.bincount(symbol_paths.ravel(), minlength=SYMBOLS) / symbol_paths.size
    targets, grams, population, population_missing, same_symbol = population_references(
        layout, transition, prior, occupancy
    )
    directed, lag_missing = empirical_lags(symbol_paths, occupancy)
    estimates = np.empty((len(LENGTHS), len(GAMMAS), len(METHODS), SYMBOLS, SYMBOLS))
    missing = np.zeros(estimates.shape[:-1], dtype=bool)
    identity = np.eye(SYMBOLS)
    for idx, length in enumerate(LENGTHS):
        windows = np.lib.stride_tricks.sliding_window_view(symbol_paths, length, axis=1)
        counts = np.stack([(windows == symbol).sum(axis=-1) for symbol in range(SYMBOLS)], axis=-1)
        counts = counts.reshape(-1, SYMBOLS)
        binary = (counts > 0).astype(np.int64)
        binary_estimate, binary_missing = row_normalize(binary.T @ binary, occupancy)
        count_estimate, count_missing = row_normalize(counts.T @ counts, occupancy)
        estimates[idx, :, 0] = binary_estimate
        estimates[idx, :, 1] = count_estimate
        estimates[idx, :, 2] = population[idx]
        estimates[idx, :, 3] = identity
        estimates[idx, :, 4] = occupancy
        estimates[idx, :, 5] = directed
        missing[idx, :, 0] = binary_missing
        missing[idx, :, 1] = count_missing
        missing[idx, :, 2] = population_missing[idx]
        missing[idx, :, 5] = lag_missing.any(axis=0)
        if length == PRIMARY[0]:
            repeat_fraction = np.mean(np.any(counts > 1, axis=1))
    return {
        "targets": targets,
        "estimates": estimates,
        "population_count_grams": grams,
        "fallback_rows": missing,
        "directed_missing_by_lag": lag_missing,
        "empirical_marginal": occupancy,
        "stationary_same_symbol": same_symbol,
        "repeat_fraction_L5": repeat_fraction,
        "entropy_bits": next_symbol_entropies(layout, destinations),
    }


def evaluate(seeds, n_paths):
    destinations, transition, prior = grid()
    groups = []
    for seed in seeds:
        paths, layouts = paths_and_layouts(seed, n_paths, destinations)
        evaluated = [
            evaluate_layout(layout, layout[paths], destinations, transition, prior)
            for layout in layouts
        ]
        groups.append({
            "latent_paths": paths,
            "emission_symbols": layouts,
            **{name: np.stack([result[name] for result in evaluated]) for name in evaluated[0]},
        })
    return {
        "seeds": np.array(seeds),
        "latent_transition": transition,
        **{name: np.stack([group[name] for group in groups]) for name in groups[0]},
    }


def metric_rows(arrays):
    estimates = arrays["estimates"]
    errors = np.linalg.norm(estimates - arrays["targets"][:, :, None, :, None], axis=(-2, -1))
    count_gap = np.linalg.norm(estimates[..., 1, :, :] - estimates[..., 2, :, :], axis=(-2, -1))
    zero_rows = arrays["fallback_rows"].sum(axis=-1)
    rows = []
    for seed_idx, seed in enumerate(arrays["seeds"]):
        for layout_idx, layout in enumerate(LAYOUTS):
            layout_key = (seed_idx, layout_idx)
            for length_idx, length in enumerate(LENGTHS):
                for gamma_idx, gamma in enumerate(GAMMAS):
                    key = (*layout_key, length_idx, gamma_idx)
                    row = {"seed": int(seed), "layout": layout, "L": length, "gamma": gamma}
                    row.update({f"error_{method}": errors[key][i].item() for i, method in enumerate(METHODS)})
                    row["count_minus_binary"] = row["error_count"] - row["error_binary"]
                    row["count_to_population_count"] = count_gap[key].item()
                    row.update({f"zero_rows_{method}": int(zero_rows[key][i]) for i, method in enumerate(METHODS)})
                    row["directed_zero_coverage_lag_rows"] = int(
                        arrays["directed_missing_by_lag"][layout_key].sum()
                    )
                    for name in ("stationary_same_symbol", "repeat_fraction_L5"):
                        row[name] = arrays[name][layout_key].item()
                    for i, history in enumerate(HISTORIES):
                        row[f"entropy_bits_h{history}"] = arrays["entropy_bits"][layout_key][i].item()
                    rows.append(row)
    return rows


def publication_tables(rows, design):
    primary = []
    sensitivity = []
    diagnostics = []
    for layout in LAYOUTS:
        for length, gamma in itertools.product(LENGTHS, GAMMAS):
            group = [row for row in rows if (row["layout"], row["L"], row["gamma"]) == (layout, length, gamma)]
            diffs = np.array([row["count_minus_binary"] for row in group])
            mean = float(diffs.mean())
            sensitivity.append({
                "layout": layout, "L": length, "gamma": gamma,
                **{f"mean_error_{method}": np.mean([row[f"error_{method}"] for row in group]).item()
                   for method in METHODS},
                "mean_count_minus_binary": mean,
                "mean_count_to_population_count": np.mean([row["count_to_population_count"] for row in group]).item(),
            })
            if (length, gamma) == PRIMARY:
                n = len(group)
                half_width = T_CRITICAL[n] * diffs.std(ddof=1) / math.sqrt(n)
                primary.append({
                    "layout": layout, "L": length, "gamma": gamma, "n_seed_pairs": n,
                    "mean_count_minus_binary": mean, "ci95_low": mean - half_width,
                    "ci95_high": mean + half_width,
                })
                names = ["stationary_same_symbol", "repeat_fraction_L5",
                         *(f"entropy_bits_h{h}" for h in HISTORIES)]
                diagnostics.append({
                    "layout": layout, "n_seeds": n,
                    **{f"mean_{name}": np.mean([row[name] for row in group]).item() for name in names},
                })
    return {
        "design": design,
        "evidence_status": "engineering smoke only" if design == "smoke" else "exploratory fixed replication",
        "directed_baseline": "Uses time order and lags 0–64, a longer lag budget than every window Gram.",
        "primary": primary,
        "sensitivity": sensitivity,
        "diagnostics": diagnostics,
    }


def validate_arrays(arrays, seeds, n_paths):
    n, layouts, lengths, gammas, methods = len(seeds), len(LAYOUTS), len(LENGTHS), len(GAMMAS), len(METHODS)
    prefix = (n, layouts)
    shapes = {
        "seeds": (n,), "latent_transition": (STATES, STATES),
        "latent_paths": (n, n_paths, OBSERVATIONS), "emission_symbols": (*prefix, STATES),
        "targets": (*prefix, gammas, SYMBOLS, SYMBOLS),
        "estimates": (*prefix, lengths, gammas, methods, SYMBOLS, SYMBOLS),
        "population_count_grams": (*prefix, lengths, SYMBOLS, SYMBOLS),
        "fallback_rows": (*prefix, lengths, gammas, methods, SYMBOLS),
        "directed_missing_by_lag": (*prefix, MAX_LAG + 1, SYMBOLS),
        "empirical_marginal": (*prefix, SYMBOLS), "stationary_same_symbol": prefix,
        "repeat_fraction_L5": prefix, "entropy_bits": (*prefix, len(HISTORIES)),
    }
    require(arrays.keys() == shapes.keys(), "Unexpected NPZ keys")
    for name, shape in shapes.items():
        require(arrays[name].shape == shape, f"Unexpected shape for {name}")
        require(np.isfinite(arrays[name]).all(), f"Nonfinite entries in {name}")
    for name in ("latent_transition", "targets", "estimates", "empirical_marginal"):
        stochastic(arrays[name], name)
    np.testing.assert_array_equal(arrays["seeds"], seeds)
    destinations, transition, prior = grid()
    np.testing.assert_array_equal(arrays["latent_transition"], transition)
    np.testing.assert_allclose(prior @ arrays["latent_transition"], prior, atol=TOL, rtol=0)
    np.testing.assert_allclose(arrays["entropy_bits"][:, 1], 0, atol=TOL, rtol=0)
    for seed_idx in range(n):
        paths = arrays["latent_paths"][seed_idx]
        require(((0 <= paths) & (paths < STATES)).all(), "Latent cell out of range")
        require(np.any(destinations[paths[:, :-1]] == paths[:, 1:, None], axis=-1).all(), "Invalid path transition")
        for layout_idx, layout in enumerate(arrays["emission_symbols"][seed_idx]):
            np.testing.assert_array_equal(np.bincount(layout, minlength=SYMBOLS), np.full(SYMBOLS, SIDE))
            key = (seed_idx, layout_idx)
            marginal = arrays["empirical_marginal"][key]
            observed = layout[paths]
            np.testing.assert_array_equal(marginal, np.bincount(observed.ravel(), minlength=SYMBOLS) / observed.size)
            lag_missing = arrays["directed_missing_by_lag"][key]
            np.testing.assert_array_equal(lag_missing[0], marginal == 0)
            for length_idx, length in enumerate(LENGTHS):
                gram = arrays["population_count_grams"][key][length_idx]
                require((gram >= 0).all(), "Negative population count Gram entry")
                np.testing.assert_allclose(gram, gram.T, atol=TOL, rtol=0)
                np.testing.assert_allclose(gram.sum(axis=1), length ** 2 / SYMBOLS, atol=TOL, rtol=0)
                for gamma_idx in range(gammas):
                    estimate = arrays["estimates"][(*key, length_idx, gamma_idx)]
                    missing = arrays["fallback_rows"][(*key, length_idx, gamma_idx)]
                    np.testing.assert_array_equal(missing[5], lag_missing.any(axis=0))
                    np.testing.assert_array_equal(estimate[3], np.eye(SYMBOLS))
                    np.testing.assert_array_equal(estimate[4], np.tile(marginal, (SYMBOLS, 1)))
                    np.testing.assert_allclose(estimate[2], gram / gram.sum(axis=1, keepdims=True), atol=TOL, rtol=0)
                    for method in (0, 1, 2):
                        np.testing.assert_array_equal(
                            estimate[method, missing[method]], np.tile(marginal, (missing[method].sum(), 1))
                        )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_and_report(directory):
    """Check the stored run and regenerate the publication tables from its NPZ."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    require(manifest["protocol"] == "assay-v1", "Unexpected protocol")
    for name, digest in manifest["artifact_sha256"].items():
        require(sha256(directory / name) == digest, f"Artifact hash mismatch: {name}")
    design = manifest["design"]
    seeds, n_paths = DESIGNS[design]
    require(tuple(manifest["config"]["seeds"]) == seeds, "Manifest seeds differ from protocol")
    require(manifest["config"]["paths_per_seed"] == n_paths, "Manifest path count differs from protocol")
    with np.load(directory / "arrays.npz", allow_pickle=False) as archive:
        arrays = dict(archive)
    validate_arrays(arrays, seeds, n_paths)
    rows = metric_rows(arrays)
    with (directory / "metrics.csv").open(newline="", encoding="utf-8") as file:
        stored = list(csv.DictReader(file))
    require(stored == [{key: str(value) for key, value in row.items()} for row in rows],
            "Recomputed metrics differ from saved CSV")
    tables = publication_tables(rows, design)
    require(tables == json.loads((directory / "tables.json").read_text(encoding="utf-8")),
            "Recomputed tables differ from saved tables")
    return tables


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def run(design, output):
    require(all(os.environ.get(name) == "1" for name in THREAD_VARS),
            "Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1 before launch")
    source = Path(__file__).resolve()
    root = source.parents[1]
    protocol = source.parent / "reviews" / "assay-v1.md"
    seeds, n_paths = DESIGNS[design]
    output.mkdir(exist_ok=False)
    stage = output / ".staging"
    stage.mkdir()
    started = datetime.now(timezone.utc)
    timer = time.perf_counter()
    cpu_timer = time.process_time()
    try:
        # Preserve the exact source and protocol even if the working tree changes.
        shutil.copyfile(source, stage / "assay.py")
        shutil.copyfile(protocol, stage / "assay-v1.md")
        arrays = evaluate(seeds, n_paths)
        validate_arrays(arrays, seeds, n_paths)
        np.savez_compressed(stage / "arrays.npz", **arrays)
        rows = metric_rows(arrays)
        with (stage / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_json(stage / "tables.json", publication_tables(rows, design))
        env = {name: os.environ.get(name) for name in (*THREAD_VARS, "PYTHONPATH", "LD_LIBRARY_PATH")}
        env_args = [f"{name}={value}" for name, value in env.items() if value is not None]
        scoped_paths = [str(path.relative_to(root)) for path in (source, protocol)]
        manifest = {
            "protocol": "assay-v1", "design": design,
            "git_head": git(root, "rev-parse", "HEAD"),
            "git_scoped_status": git(root, "status", "--porcelain", "--untracked-files=all", "--", *scoped_paths),
            "command": shlex.join(["env", *env_args, *sys.orig_argv]),
            "cwd": os.getcwd(), "started_utc": started.isoformat(),
            "host": platform.node(), "platform": platform.platform(),
            "python": sys.version, "python_executable": sys.executable,
            "numpy": np.__version__, "numpy_file": np.__file__, "environment": env,
            "compute": {"workers": 1, "numerical_library_threads": 1,
                        "elapsed_seconds_before_readback": time.perf_counter() - timer,
                        "process_cpu_seconds_before_readback": time.process_time() - cpu_timer},
            "config": {
                "seeds": seeds, "independent_unit": "seed, with paired layouts on shared latent paths",
                "grid_side": SIDE, "symbols": SYMBOLS, "action_deltas_rc": MOVES,
                "policy": "uniform cardinal actions, with boundary self-loops",
                "starting_distribution": "independent uniform latent starts",
                "layout_rng": "default_rng(SeedSequence(seed).spawn(2)[0])",
                "trajectory_rng": "default_rng(SeedSequence(seed).spawn(2)[1])",
                "paths_per_seed": n_paths, "observations_per_path": OBSERVATIONS,
                "layouts": LAYOUTS, "windows": LENGTHS, "gammas": GAMMAS, "stride": 1,
                "primary_window_gamma": PRIMARY, "directed_lags_inclusive": [0, MAX_LAG],
                "completed_history_lengths": HISTORIES, "method_axis": METHODS,
                "tuning_trials": 0, "partitions": "same within-seed paths for all empirical estimators",
                "t_critical_two_sided_95": T_CRITICAL[len(seeds)],
            },
            "definitions": {
                "error": "absolute Frobenius norm versus the exact normalized discounted occupancy",
                "count_minus_binary": "paired count error minus binary error within seed/layout",
                "count_to_population_count": "Frobenius distance between sample and population normalized count Grams",
                "directed": "geometric mixture of lag-specific conditional pair counts, using eligible pairs per lag",
                "fallback_rows": "unique rows using the empirical marginal, over all lags for directed",
                "directed_zero_coverage_lag_rows": "total missing (lag, row) combinations across lags 0–64",
                "population_count_grams": "raw expected window count outer products before row normalization",
                "entropy_bits": "exact Bayes next-symbol conditional entropy under the stationary policy",
            },
            "artifact_sha256": {file.name: sha256(file) for file in sorted(stage.iterdir())},
        }
        write_json(stage / "manifest.json", manifest)
        verify_and_report(stage)
        # The output path is exclusively reserved. Publish the completion marker last.
        for name in manifest["artifact_sha256"]:
            (stage / name).rename(output / name)
        (stage / "manifest.json").rename(output / "manifest.json")
        stage.rmdir()
    except Exception as error:
        write_json(output / "failure.json", {"error_type": type(error).__name__, "message": str(error)})
        raise
    print(f"{design}: {len(seeds)} seeds, {len(rows)} metric rows, staged readback passed")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "full", "report"))
    parser.add_argument("output", type=Path, help="new run directory, or existing directory for report")
    args = parser.parse_args()
    if args.command == "report":
        print(json.dumps(verify_and_report(args.output), indent=2, allow_nan=False))
    else:
        run(args.command, args.output)


if __name__ == "__main__":
    main()
