#!/usr/bin/env python3
"""Train and audit a projected-window recurrent world model on paired grids."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from assay import MOVES, STATES, SYMBOLS, grid


WINDOW = 5
STEPLENGTH = 100
ENCODER_EPISODES = 104
WINDOW_CAP = 9984
FEATURE_DIM = 64
ACTION_DIM = len(MOVES)
HIDDEN_DIM = 128
INPUT_DIM = FEATURE_DIM + SYMBOLS + ACTION_DIM
RATES = (0.001, 0.002, 0.004)
DESIGNS = {
    "smoke": ((9200,), (1, 2, 4), 3),
    "dev": (tuple(range(9211, 9215)), (20, 80, 160), 48),
    "full": (tuple(range(9310, 9326)), (20, 80, 160), 48),
}
ARMS = (
    "zero", "dense_random", "binary", "count", "binary_action",
    "count_action", "shuffled_count", "shuffled_count_action",
)
WEIGHT_NAMES = ("Wx", "Wh", "bh", "Wy", "by")
TARGET_CONDITIONS = ("learned_frozen", "random_frozen", "norm_matched_random_frozen", "fresh_plastic")
SOURCE_FILES = ("transfer_assay.py", "transfer_kernel.cpp", "assay.py")
CODE_VERSION = "study-f-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    return sha_bytes(path.read_bytes())


def sha_array(array):
    return sha_bytes(np.ascontiguousarray(array).tobytes())


def dump(path, values):
    with path.open("x", encoding="utf-8") as file:
        json.dump(values, file, indent=2, allow_nan=False)
        file.write("\n")


def rng(seed, *stream):
    """Derive a stable named stream independent of execution order."""
    key = hashlib.sha256("/".join(stream).encode()).digest()[:16]
    words = [int.from_bytes(key[i : i + 4], "little") for i in range(0, 16, 4)]
    return np.random.default_rng(np.random.SeedSequence([seed, *words]))


def sample_layout(seed, phase):
    all_cues = np.repeat(np.arange(SYMBOLS, dtype=np.uint8), STATES // SYMBOLS)
    return rng(seed, phase, "layout").permutation(all_cues)


def sample_paths(seed, phase, split, num_episodes, layout, destinations):
    random = rng(seed, phase, split)
    latent = np.empty((num_episodes, STEPLENGTH + 1), dtype=np.uint8)
    latent[:, 0] = random.integers(STATES, size=num_episodes, dtype=np.uint8)
    actions = random.integers(ACTION_DIM, size=(num_episodes, STEPLENGTH), dtype=np.uint8)
    for t in range(STEPLENGTH):
        latent[:, t + 1] = destinations[latent[:, t], actions[:, t]]
    return latent, np.ascontiguousarray(layout[latent]), actions


def window_counts(cues, actions, action_specific):
    # Every window has one cue per executed action. The arriving final cue
    # supplies a prediction target only, since there is no outgoing action.
    require(cues.shape[1] == actions.shape[1] + 1, "Missing final observation")
    tokens = cues[:, :-1]
    columns = SYMBOLS
    if action_specific:
        tokens = tokens * ACTION_DIM + actions
        columns *= ACTION_DIM
    windows = np.lib.stride_tricks.sliding_window_view(tokens, WINDOW, axis=1)
    windows = windows.reshape(-1, WINDOW)[:WINDOW_CAP]
    counts = np.zeros((len(windows), columns), dtype=np.uint8)
    np.add.at(counts, (np.arange(len(windows))[:, None], windows), 1)
    return counts


def independent_column_shuffle(counts, random):
    shuffled = counts.copy()
    for column in range(counts.shape[1]):
        shuffled[:, column] = random.permutation(counts[:, column])
    np.testing.assert_array_equal(np.sort(counts, axis=0), np.sort(shuffled, axis=0))
    return shuffled


def unit_rows(vectors):
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    require(np.all(norm > 0) and np.isfinite(norm).all(), "Invalid nonzero feature norm")
    return vectors / norm


def feature_table(features):
    features = np.asarray(features, dtype=np.float64).reshape(SYMBOLS, ACTION_DIM, FEATURE_DIM)
    cue_one_hot = np.broadcast_to(np.eye(SYMBOLS)[:, None], (SYMBOLS, ACTION_DIM, SYMBOLS))
    action_one_hot = np.broadcast_to(np.eye(ACTION_DIM)[None], (SYMBOLS, ACTION_DIM, ACTION_DIM))
    return np.ascontiguousarray(np.concatenate((features, cue_one_hot, action_one_hot), axis=-1))


def diagnostics(features, counts=None):
    rows = features.reshape(-1, FEATURE_DIM)
    norms = np.linalg.norm(rows, axis=1)
    cosine = rows @ rows.T
    unique_rows = cosine[np.triu_indices(len(rows), k=1)]
    values = {
        "post_density": float(np.count_nonzero(rows) / rows.size),
        "post_norm_min": float(norms.min()),
        "post_norm_max": float(norms.max()),
        "post_pair_cosine_quantiles": np.quantile(unique_rows, (0, 0.1, 0.5, 0.9, 1)).tolist(),
    }
    if counts is not None:
        values["pre_density"] = float(np.count_nonzero(counts) / counts.size)
        values["pre_density_per_column"] = np.count_nonzero(counts, axis=0).tolist()
        values["window_count"] = len(counts)
    return values


def encode_layout(seed, phase, cues, actions):
    tables, checks = {}, {}
    for family, is_action in (("cue", False), ("cue_action", True)):
        counts = window_counts(cues, actions, is_action)
        require(len(counts) == WINDOW_CAP, "Incorrect number of encoder windows")
        projection = rng(seed, phase, "projection").normal(
            0, 1 / np.sqrt(FEATURE_DIM), (WINDOW_CAP, FEATURE_DIM)
        )
        shuffled = independent_column_shuffle(counts, rng(seed, phase, family, "column_shuffle"))
        suffix = "_action" if is_action else ""
        for name, matrix in (
            (f"binary{suffix}", counts > 0),
            (f"count{suffix}", counts),
            (f"shuffled_count{suffix}", shuffled),
        ):
            features = unit_rows(matrix.T @ projection)
            if not is_action:
                features = np.repeat(features, ACTION_DIM, axis=0)
            tables[name] = feature_table(features)
            checks[name] = diagnostics(features, matrix)
            if name.startswith("shuffled"):
                checks[name]["counts_per_column_exact"] = True

    dense = unit_rows(rng(seed, phase, "dense_random").normal(
        size=(SYMBOLS, ACTION_DIM, FEATURE_DIM)
    ))
    zero = np.zeros_like(dense)
    for name, features in (("dense_random", dense), ("zero", zero)):
        tables[name] = feature_table(features)
        checks[name] = diagnostics(features)
    return tables, checks


def initialize(seed, phase):
    random = rng(seed, phase, "rnn_initialization")
    return {
        "Wx": random.normal(0, np.sqrt(2 / (INPUT_DIM + HIDDEN_DIM)), (HIDDEN_DIM, INPUT_DIM)),
        "Wh": random.normal(0, np.sqrt(2 / (2 * HIDDEN_DIM)), (HIDDEN_DIM, HIDDEN_DIM)),
        "bh": np.zeros(HIDDEN_DIM),
        "Wy": random.normal(0, np.sqrt(2 / (HIDDEN_DIM + SYMBOLS)), (SYMBOLS, HIDDEN_DIM)),
        "by": np.zeros(SYMBOLS),
    }


def copy_weights(weights):
    return {name: values.copy() for name, values in weights.items()}


def build_kernel(out):
    compiler = os.environ.get("CXX", "g++")
    command = [compiler, "-std=c++17", "-O3", "-march=native", "-fopenmp-simd", "-shared", "-fPIC",
               "transfer_kernel.cpp", "-o", "transfer_kernel.so"]
    subprocess.run(command, cwd=out, check=True)
    version = subprocess.run([compiler, "--version"], check=True, capture_output=True, text=True)
    return Kernel(out / "transfer_kernel.so"), command, version.stdout.splitlines()[0]


class Kernel:
    def __init__(self, path):
        library = ctypes.CDLL(str(path.resolve()))
        self.episode = library.transfer_episode
        indices = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS")
        doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.episode.argtypes = (
            ctypes.c_int, indices, indices, doubles, *([doubles] * 5),
            ctypes.c_double, ctypes.c_bool, doubles, ctypes.c_void_p,
        )
        self.episode.restype = None

    def __call__(self, cue, action, table, weights, rate=0.0, freeze=False, predict=False):
        result = np.empty(2)
        predictions = np.empty((len(action), SYMBOLS)) if predict else None
        self.episode(
            len(action), cue, action, table, *(weights[name] for name in WEIGHT_NAMES),
            rate, freeze, result, predictions.ctypes.data if predict else None,
        )
        require(np.isfinite(result).all(), "Nonfinite episode metrics")
        return predictions if predict else result


def scores_from_totals(totals, transitions):
    return {
        "nll": float(totals[0]) / transitions,
        "accuracy": float(totals[1]) / transitions,
        "transitions": transitions,
    }


def evaluate(kernel, paths, table, weights):
    cues, actions = paths
    per_path = np.array([kernel(cue, action, table, weights) for cue, action in zip(cues, actions)])
    return scores_from_totals(per_path.sum(axis=0), actions.size), per_path


def train(kernel, train_paths, eval_paths, table, weights, rate, checkpoints, freeze=False):
    initial_core = sha_array(weights["Wh"])
    initial_norm = float(np.linalg.norm(weights["Wh"]))
    curve = {}
    paths_by_checkpoint = {}
    train_nll = 0.0
    cues, actions = train_paths
    for index, (cue, action) in enumerate(zip(cues, actions), start=1):
        episode_rate = rate * 0.975 ** ((index - 1) // 25)
        episode_scores = kernel(cue, action, table, weights, episode_rate, freeze)
        train_nll += float(episode_scores[0])
        if index in checkpoints:
            eval_scores, paths_by_checkpoint[str(index)] = evaluate(kernel, eval_paths, table, weights)
            curve[str(index)] = {
                **eval_scores,
                "train_prequential_nll": train_nll / (index * STEPLENGTH),
            }
    final_core = sha_array(weights["Wh"])
    if freeze:
        require(initial_core == final_core, "Frozen recurrent matrix changed")
    else:
        require(initial_core != final_core, "Plastic recurrent matrix failed to update")
    require(all(np.isfinite(weight).all() for weight in weights.values()), "Nonfinite weights")
    return {
        "checkpoints": curve,
        "initial_core": initial_core,
        "final_core": final_core,
        "initial_core_frobenius_norm": initial_norm,
        "final_core_frobenius_norm": float(np.linalg.norm(weights["Wh"])),
    }, paths_by_checkpoint


def first_order(train_paths, eval_paths, checkpoints):
    """Empirical next-cue distribution conditional on current cue and action."""
    train_cues, train_actions = train_paths
    eval_cues, eval_actions = eval_paths
    curve = {}
    paths_by_checkpoint = {}
    counts = np.full((SYMBOLS, ACTION_DIM, SYMBOLS), 0.5)
    for index, (cues, actions) in enumerate(zip(train_cues, train_actions), start=1):
        np.add.at(counts, (cues[:-1], actions, cues[1:]), 1)
        if index in checkpoints:
            probs = counts[eval_cues[:, :-1], eval_actions]
            probs /= probs.sum(axis=-1, keepdims=True)
            correct_probabilities = np.take_along_axis(probs, eval_cues[:, 1:, None], axis=-1)
            per_path = np.column_stack((
                -np.log(correct_probabilities).sum(axis=(1, 2)),
                (probs.argmax(-1) == eval_cues[:, 1:]).sum(axis=1),
            ))
            curve[str(index)] = scores_from_totals(per_path.sum(axis=0), eval_actions.size)
            paths_by_checkpoint[str(index)] = per_path
    return curve, paths_by_checkpoint


def hidden_step(table, weights, cue, action, previous):
    """Advance the trained source RNN without learning.

    Cue and action can be scalars or matching broadcastable integer arrays.
    The preceding hidden state has final axis HIDDEN_DIM and starts at zero
    for each episode. The final input axis is [embedding, one-hot cue,
    one-hot executed action]. Wx and Wh use (output, input) orientation.
    """
    inputs = table[cue, action]
    return np.tanh(inputs @ weights["Wx"].T + previous @ weights["Wh"].T + weights["bh"])


def reference_episode(cue, action, table, weights, rate):
    """Small NumPy reference used only to check the compiled optimizer."""
    previous = np.zeros(HIDDEN_DIM)
    trace_x = np.zeros_like(weights["Wx"])
    trace_h = np.zeros_like(weights["Wh"])
    probabilities = []
    for obs, act, target in zip(cue[:-1], action, cue[1:]):
        x = table[obs, act]
        h = np.tanh(weights["Wx"] @ x + weights["Wh"] @ previous + weights["bh"])
        logits = weights["Wy"] @ h + weights["by"]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        probabilities.append(probs.copy())
        probs[target] -= 1
        delta_h = (weights["Wy"].T @ probs) * (1 - h * h)
        trace_x = 0.9 * trace_x + np.outer(delta_h, x)
        trace_h = 0.9 * trace_h + np.outer(delta_h, previous)
        weights["Wx"] -= rate * trace_x
        weights["Wh"] -= rate * trace_h
        weights["bh"] -= rate * delta_h
        weights["Wy"] -= rate * np.outer(probs, h)
        weights["by"] -= rate * probs
        previous = h
    return np.array(probabilities)


def check_pipeline(kernel, seed, table, source, target, weights, destinations):
    for layout, splits in (source, target):
        np.testing.assert_array_equal(np.bincount(layout), np.full(SYMBOLS, STATES // SYMBOLS))
        for latent, cues, actions in splits.values():
            np.testing.assert_array_equal(cues, layout[latent])
            np.testing.assert_array_equal(latent[:, 1:], destinations[latent[:, :-1], actions])
    require(not np.array_equal(source[0], target[0]), "Duplicate source and target grids")

    # A two-window case includes a distinct arriving final observation. The
    # latter must appear only in the RNN target, never in the encoder windows.
    toy_cue = np.array([[0, 1, 2, 3, 4, 5, 6], [1, 3, 5, 7, 9, 0, 2]])
    toy_act = np.array([[0, 1, 2, 3, 0, 1], [3, 2, 1, 0, 1, 2]])
    expected = np.zeros((4, SYMBOLS * ACTION_DIM), dtype=np.uint8)
    for row in range(2):
        for start in range(2):
            for t in range(start, start + WINDOW):
                expected[row * 2 + start, toy_cue[row, t] * ACTION_DIM + toy_act[row, t]] += 1
    np.testing.assert_array_equal(window_counts(toy_cue, toy_act, True), expected)

    cues = np.array([3, 1, 7, 5, 8, 2], dtype=np.uint8)
    actions = np.array([1, 2, 3, 0, 2], dtype=np.uint8)
    expected_weights = copy_weights(weights)
    actual_weights = copy_weights(weights)
    expected_predictions = reference_episode(cues, actions, table, expected_weights, RATES[-1])
    actual_predictions = kernel(cues, actions, table, actual_weights, RATES[-1], predict=True)
    np.testing.assert_allclose(actual_predictions, expected_predictions, rtol=0, atol=1e-14)
    for name in WEIGHT_NAMES:
        np.testing.assert_allclose(actual_weights[name], expected_weights[name], rtol=0, atol=1e-14)

    replacements = rng(seed, "causality_test")
    perturbed_cues = cues.copy()
    perturbed_actions = actions.copy()
    prefix = 3
    perturbed_cues[prefix:] = (cues[prefix:] + replacements.integers(1, SYMBOLS)) % SYMBOLS
    perturbed_actions[prefix:] = (actions[prefix:] + replacements.integers(1, ACTION_DIM)) % ACTION_DIM
    before = {name: sha_array(weight) for name, weight in weights.items()}
    prediction = kernel(cues, actions, table, weights, predict=True)
    perturbation = kernel(perturbed_cues, perturbed_actions, table, weights, predict=True)
    np.testing.assert_array_equal(prediction[:prefix], perturbation[:prefix])
    np.testing.assert_array_equal(kernel(cues, actions, table, weights, predict=True), prediction)
    after = {name: sha_array(weight) for name, weight in weights.items()}
    require(before == after, "Evaluation mutated weights")
    return {
        "aligned_current_cue_action_and_next_target": True,
        "windows_do_not_cross_resets_or_use_final_arrival": True,
        "compiled_update_matches_numpy": True,
        "prefix_future_perturbation_and_reset": True,
        "read_only_evaluation": True,
    }


def run_condition(kernel, source, target, source_initial, target_initial, rate, checkpoints):
    source_train, source_eval, source_table = source
    target_train, target_eval, target_table = target
    source_weights = copy_weights(source_initial)
    results, per_path = {}, {}
    results["source"], per_path["source"] = train(
        kernel, source_train, source_eval, source_table, source_weights, rate, checkpoints
    )
    scale = np.linalg.norm(source_weights["Wh"]) / np.linalg.norm(target_initial["Wh"])
    for condition in TARGET_CONDITIONS:
        weights = copy_weights(target_initial)
        if condition == "learned_frozen":
            weights["Wh"][:] = source_weights["Wh"]
        elif condition == "norm_matched_random_frozen":
            weights["Wh"] *= scale
            np.testing.assert_allclose(
                np.linalg.norm(weights["Wh"]), np.linalg.norm(source_weights["Wh"]), rtol=1e-14
            )
        freeze = condition != "fresh_plastic"
        results[condition], per_path[condition] = train(
            kernel, target_train, target_eval, target_table, weights, rate, checkpoints, freeze
        )
    require(results["source"]["final_core"] == results["learned_frozen"]["initial_core"],
            "Learned target core differs from the source result")
    require(results["random_frozen"]["initial_core"] == results["fresh_plastic"]["initial_core"],
            "Random target core differs from the fresh-plastic initialization")
    return results, source_weights, per_path


def make_data(seed, checkpoints, n_eval, destinations):
    data = {}
    for phase in ("source", "target"):
        sizes = {"encoder": ENCODER_EPISODES, "train": checkpoints[-1], "evaluation": n_eval}
        layout = sample_layout(seed, phase)
        paths = {
            split: sample_paths(seed, phase, split, size, layout, destinations)
            for split, size in sizes.items()
        }
        data[phase] = layout, paths
    return data


def prepare_tables(seed, data, arrays):
    diagnostic, tables = {}, {}
    for phase, (layout, paths) in data.items():
        arrays[f"{phase}_layout"] = layout
        for split, (latent, cues, actions) in paths.items():
            arrays[f"{phase}_{split}_latent"] = latent
            arrays[f"{phase}_{split}_cues"] = cues
            arrays[f"{phase}_{split}_actions"] = actions
        tables[phase], diagnostic[phase] = encode_layout(seed, phase, *paths["encoder"][1:])
        for arm, table in tables[phase].items():
            arrays[f"{phase}_{arm}_table"] = table
    return tables, diagnostic


def weights_at_rate(arm, rate):
    return f"{arm}_{rate:.3f}"


def final_metric(results, checkpoint, condition, metric):
    return results[condition]["checkpoints"][str(checkpoint)][metric]


def summarize(results, rates, checkpoint):
    if any(len(values) != 1 for values in rates.values()):
        return {}
    final = {}
    for arm, values in rates.items():
        result = results[weights_at_rate(arm, values[0])]
        final[arm] = {
            condition: result[condition]["checkpoints"][str(checkpoint)]
            for condition in ("source", *TARGET_CONDITIONS)
        }
    for metric in ("accuracy", "nll"):
        effects = {
            arm: final[arm]["learned_frozen"][metric] - final[arm]["random_frozen"][metric]
            for arm in ("count_action", "shuffled_count_action")
        }
        final[f"primary_{metric}_difference_in_differences"] = (
            effects["count_action"] - effects["shuffled_count_action"]
        )
    return final


def source_hashes(directory):
    return {name: sha_file(directory / name) for name in SOURCE_FILES}


def run(design, seed, out, rates_path):
    started = time.monotonic()
    cpu_started = time.process_time()
    seeds, checkpoints, n_eval = DESIGNS[design]
    require(seed in seeds, f"Seed {seed} is outside the frozen {design} split")
    require((design == "full") == (rates_path is not None), "--rates is required only for full")
    if design == "full":
        selection = json.loads(rates_path.read_text())
        require(selection["code_version"] == CODE_VERSION, "Incompatible rate selection")
        require(selection["source_hashes"] == source_hashes(Path(__file__).parent),
                "Rate selection was generated with a different source snapshot")
        require(set(selection["rates"]) == set(ARMS), "Incomplete rate selection")
        require(sorted(selection["development_seeds"]) == list(DESIGNS["dev"][0]),
                "Wrong rate selection seed split")
        rates = {arm: (selection["rates"][arm],) for arm in ARMS}
        require(all(value[0] in RATES for value in rates.values()), "Rate outside candidate set")
    elif design == "dev":
        rates = dict.fromkeys(ARMS, RATES)
    else:
        rates = dict.fromkeys(ARMS, (RATES[-1],))

    out.mkdir(parents=True)
    for name in SOURCE_FILES:
        shutil.copyfile(Path(__file__).with_name(name), out / name)
    if rates_path is not None:
        shutil.copyfile(rates_path, out / "rates.json")
    kernel, build_command, compiler = build_kernel(out)
    arrays = {}
    seeds_manifest = {"pair_seed": seed, "rng": "SHA-256 partitioned SeedSequence and PCG64"}
    destinations, _, _ = grid()
    data = make_data(seed, checkpoints, n_eval, destinations)
    tables, feature_diagnostics = prepare_tables(seed, data, arrays)
    source_initial = initialize(seed, "source")
    target_initial = initialize(seed, "target")
    checks = check_pipeline(
        kernel, seed, tables["source"]["count_action"], data["source"], data["target"],
        source_initial, destinations,
    )
    weight_hashes = {
        phase: {name: sha_array(weight) for name, weight in params.items()}
        for phase, params in (("source", source_initial), ("target", target_initial))
    }
    results = {}
    for arm in ARMS:
        source = (*[data["source"][1][split][1:] for split in ("train", "evaluation")],
                  tables["source"][arm])
        target = (*[data["target"][1][split][1:] for split in ("train", "evaluation")],
                  tables["target"][arm])
        for rate in rates[arm]:
            key = weights_at_rate(arm, rate)
            results[key], params, per_path = run_condition(
                kernel, source, target, source_initial, target_initial, rate, checkpoints
            )
            for name, weight in params.items():
                arrays[f"{key}_source_{name}"] = weight
            for condition, curves in per_path.items():
                for step, totals in curves.items():
                    arrays[f"{key}_{condition}_path_scores_{step}"] = totals
            print(f"{design} seed {seed} complete {key}", flush=True)

    fop = {}
    for phase in ("source", "target"):
        fop[phase], per_path = first_order(
            data[phase][1]["train"][1:], data[phase][1]["evaluation"][1:], checkpoints
        )
        for step, totals in per_path.items():
            arrays[f"{phase}_first_order_path_scores_{step}"] = totals
    scores = {
        "code_version": CODE_VERSION,
        "design": design,
        "seed": seed,
        "rates": rates,
        "checkpoints": checkpoints,
        "core_and_input_initialization": weight_hashes,
        "features": feature_diagnostics,
        "checks": checks,
        "scores": results,
        "summary": summarize(results, rates, checkpoints[-1]),
        "source_first_order": fop["source"],
        "target_first_order": fop["target"],
    }
    with (out / "arrays.npz").open("xb") as file:
        np.savez_compressed(file, **arrays)
    dump(out / "scores.json", scores)
    names = (*SOURCE_FILES, "transfer_kernel.so", "arrays.npz", "scores.json")
    if rates_path is not None:
        names += ("rates.json",)
    dump(out / "manifest.json", {
        "code_version": CODE_VERSION,
        "design": design,
        "seed": seeds_manifest,
        "invocation": [sys.executable, *sys.argv],
        "build_command": build_command,
        "compiler_version": compiler,
        "host": platform.node(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas_threads": 1,
        "elapsed_seconds": time.monotonic() - started,
        "cpu_seconds_excluding_compiler": time.process_time() - cpu_started,
        "parameters": {
            "layout": "10 x 10 reflecting grid, 10 balanced shuffled cues",
            "policy": "uniform action and initial latent cell, four cardinal moves",
            "moves": MOVES,
            "hidden_size": HIDDEN_DIM,
            "activation": "tanh",
            "biases": "zero initialized, immediate local-gradient updates",
            "recurrent_state_and_traces": "zeroed at episode boundary",
            "window": WINDOW,
            "stride": 1,
            "max_windows": WINDOW_CAP,
            "steps_per_episode": STEPLENGTH,
            "encoder_episodes_per_layout": ENCODER_EPISODES,
            "train_episodes_per_layout": checkpoints[-1],
            "evaluation_episodes_per_layout": n_eval,
            "lr_candidates": RATES if design == "dev" else None,
            "lr_decay": 0.975,
            "lr_decay_step_episodes": 25,
            "gradient_trace_decay": 0.9,
            "projection": "64 fixed iid Gaussian features, followed by unit-L2 vector scaling",
            "fop_pseudocount_per_outcome": 0.5,
            "norm_matched_control": "target random core scaled to fitted source Frobenius norm",
        },
        "files": {name: sha_file(out / name) for name in names},
    })
    report(out)
    return scores


def verify_curve(arrays, prefix, curve):
    for step, values in curve.items():
        path_totals = arrays[f"{prefix}_path_scores_{step}"]
        require(path_totals.ndim == 2 and path_totals.shape[1] == 2, "Invalid path scores")
        actual = scores_from_totals(path_totals.sum(axis=0), len(path_totals) * STEPLENGTH)
        require(all(actual[key] == values[key] for key in actual), f"Score mismatch: {prefix}")


def report(out, emit=True):
    manifest = json.loads((out / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        require(sha_file(out / name) == expected, f"Checksum mismatch: {name}")
    scores = json.loads((out / "scores.json").read_text())
    require(scores["design"] == manifest["design"], "Design mismatch")
    require(scores["seed"] == manifest["seed"]["pair_seed"], "Seed mismatch")
    require(all(scores["checks"].values()), "Failed diagnostic")
    with np.load(out / "arrays.npz", allow_pickle=False) as arrays:
        for name, result in scores["scores"].items():
            require(sha_array(arrays[f"{name}_source_Wh"]) == result["source"]["final_core"],
                    f"Source-core readback mismatch: {name}")
            for condition, metrics in result.items():
                verify_curve(arrays, f"{name}_{condition}", metrics["checkpoints"])
            for condition in TARGET_CONDITIONS[:-1]:
                frozen = result[condition]
                require(frozen["initial_core"] == frozen["final_core"], f"Core mismatch: {name}")
                require(frozen["initial_core_frobenius_norm"] == frozen["final_core_frobenius_norm"],
                        f"Frozen-core norm mismatch: {name}")
            np.testing.assert_allclose(
                result["norm_matched_random_frozen"]["initial_core_frobenius_norm"],
                result["learned_frozen"]["initial_core_frobenius_norm"], rtol=1e-14,
            )
            require(result["source"]["final_core"] == result["learned_frozen"]["initial_core"],
                    f"Learned target core mismatch: {name}")
            random_core = scores["core_and_input_initialization"]["target"]["Wh"]
            require(result["random_frozen"]["initial_core"] == random_core ==
                    result["fresh_plastic"]["initial_core"], f"Random target core mismatch: {name}")
        for phase in ("source", "target"):
            verify_curve(arrays, f"{phase}_first_order", scores[f"{phase}_first_order"])
    expected = summarize(scores["scores"], scores["rates"], scores["checkpoints"][-1])
    require(scores["summary"] == expected, "Summary mismatch")
    if emit:
        summary = scores["summary"]
        print(json.dumps({
            "design": scores["design"],
            "seed": scores["seed"],
            "elapsed_seconds": manifest["elapsed_seconds"],
            "primary_accuracy_difference_in_differences":
                summary.get("primary_accuracy_difference_in_differences"),
        }))
    return scores


def select_rates(runs, out):
    dev = [report(path, emit=False) for path in runs]
    require(all(run["design"] == "dev" and run["code_version"] == CODE_VERSION for run in dev),
            "Only compatible development runs may choose learning rates")
    require(sorted(run["seed"] for run in dev) == list(DESIGNS["dev"][0]),
            "Exactly one run per frozen development seed is required")
    hashes = source_hashes(Path(__file__).parent)
    require(all(source_hashes(path) == hashes for path in runs),
            "Development runs must share the current source snapshot")
    checkpoint = DESIGNS["dev"][1][-1]
    scores = {}
    chosen = {}
    for arm in ARMS:
        # All paths have the same length. Comparing integer totals also
        # preserves an exact tie when the hits are distributed differently.
        n = DESIGNS["dev"][2] * STEPLENGTH
        hits = {}
        for rate in RATES:
            key = weights_at_rate(arm, rate)
            hits[rate] = sum(
                round(n * final_metric(run["scores"][key], checkpoint, condition, "accuracy"))
                for run in dev for condition in ("learned_frozen", "random_frozen")
            )
        scores[arm] = {f"{rate:.3f}": total / (2 * n * len(dev)) for rate, total in hits.items()}
        chosen[arm] = max(RATES, key=hits.get)
    dump(out, {
        "code_version": CODE_VERSION,
        "development_seeds": sorted(run["seed"] for run in dev),
        "objective": "mean terminal target accuracy over paired seeds and both frozen cores",
        "tie_break": "lowest candidate learning rate",
        "development_manifest_hashes": {str(run["seed"]): sha_file(path / "manifest.json")
                                         for path, run in zip(runs, dev)},
        "development_scores": scores,
        "source_hashes": hashes,
        "rates": chosen,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for design, (seeds, _, _) in DESIGNS.items():
        sub = commands.add_parser(design)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--seed", type=int, choices=seeds, default=seeds[0],
                         required=design != "smoke")
        if design == "full":
            sub.add_argument("--rates", type=Path, required=True)
    commands.add_parser("report").add_argument("out", type=Path)
    selector = commands.add_parser("select")
    selector.add_argument("runs", type=Path, nargs="+")
    selector.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "report":
        report(args.out)
    elif args.command == "select":
        select_rates(args.runs, args.out)
    else:
        run(args.command, args.seed, args.out, getattr(args, "rates", None))


if __name__ == "__main__":
    main()
