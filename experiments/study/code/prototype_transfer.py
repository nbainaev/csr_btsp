#!/usr/bin/env python3
"""Reconstruct the prototype's long-trained frozen-core comparison."""

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time

THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
for variable in THREADS:
    os.environ[variable] = "1"

import numpy as np

from assay import MOVES, STATES, SYMBOLS, grid
import transfer_assay as transfer


VERSION = "prototype-transfer-v1"
RATE = 0.004
WIDTH = transfer.FEATURE_DIM
ACTION_DIM = transfer.ACTION_DIM
HIDDEN = transfer.HIDDEN_DIM
INPUT = transfer.INPUT_DIM
PAIR_COUNT = SYMBOLS * ACTION_DIM
CAP = 10_000
ENCODER_PATHS = 132
CUE_LENGTH, PAIR_LENGTH = 5, 25
SMALL_REC_SD, LARGE_REC_SD = 1 / HIDDEN, 1 / np.sqrt(HIDDEN)
DESIGNS = {
    "smoke": ((9800,), (1, 2, 4, 6, 8), 3),
    "timing": ((9800,), (20, 160, 500, 1250, 2500), 48),
    "full": (tuple(range(9810, 9826)), (20, 160, 500, 1250, 2500), 48),
}
ARMS = (
    "raw", "cue_presence", "cue_count", "pair_presence", "pair_count", "shuffled_pair_count",
    "bernoulli_half", "gaussian_norm_matched", "pair_count_unit", "pair_count_large",
    "pair_count_unit_large",
)
CONDITIONS = (
    "source", *transfer.TARGET_CONDITIONS, "learned_frozen_short", "norm_matched_random_frozen_short",
)
SHORT_CONDITIONS = CONDITIONS[-2:]
PHASES = ("source", "target")
SPLITS = ("encoder", "train", "evaluation")
FILES = (*transfer.SOURCE_FILES, "prototype_transfer.py", "prototype_transfer_analysis.py",
         "reviews/prototype-transfer-v1.md")
SEED_STREAMS = {
    "layout": "transfer.rng(seed, phase, 'layout')",
    "encoder_paths": "transfer.rng(seed, phase, 'encoder')",
    "train_paths": "transfer.rng(seed, phase, 'train')",
    "evaluation_paths": "transfer.rng(seed, phase, 'evaluation')",
    "projection": "transfer.rng(seed, phase, 'prototype_transfer', 'projection')",
    "shuffle": "transfer.rng(seed, phase, 'prototype_transfer', 'shuffle')",
    "bernoulli_half": "transfer.rng(seed, phase, 'prototype_transfer', 'bernoulli_half')",
    "gaussian_direction": "transfer.rng(seed, phase, 'prototype_transfer', 'gaussian_direction')",
    "base_normal_draws": "transfer.rng(seed, phase, 'prototype_transfer', 'rnn_initialization')",
}


def specification(design):
    seeds, checkpoints, n_eval = DESIGNS[design]
    return {
        "arms": list(ARMS if design != "timing" else ("pair_count",)),
        "conditions": list(CONDITIONS if design != "timing" else ("source", "learned_frozen")),
        "allowed_seeds": list(seeds), "checkpoints": list(checkpoints), "short_checkpoint": checkpoints[1],
        "train_paths": checkpoints[-1], "evaluation_paths": n_eval, "encoder_paths": ENCODER_PATHS,
        "cue_window_length": CUE_LENGTH, "pair_window_length": PAIR_LENGTH, "window_cap": CAP,
        "window_stride": 1, "token_order": "pre-action cue, executed action; chronological path-major",
        "projection": "reduced QR of seeded iid standard normal cap by 64 matrix; unit columns",
        "input_size": INPUT, "hidden_size": HIDDEN, "feature_width": WIDTH,
        "small_recurrent_sd": SMALL_REC_SD, "large_recurrent_sd": LARGE_REC_SD,
        "input_sd": 2 / (INPUT + HIDDEN), "output_sd": 2 / (HIDDEN + SYMBOLS),
        "learning_rate": RATE, "learning_rate_decay": .975, "learning_rate_period": 25,
        "trace_decay": .9, "softmax_temperature": 1.0, "first_order_pseudocount": .5,
        "rng_streams": SEED_STREAMS,
        "moves": [list(move) for move in MOVES], "steps_per_path": transfer.STEPLENGTH,
    }


def prototype_rng(seed, phase, stream):
    return transfer.rng(seed, phase, "prototype_transfer", stream)


def window_table(cues, actions, *, length, cap=CAP, action_specific=False):
    """Fixed-cap counts from complete windows of pre-action tokens.

    The output has one column per cue (or cue-action pair) and one row
    per complete retained path-major window. The final arriving cue alone
    cannot start or enter a window.
    """
    cues, actions = np.asarray(cues), np.asarray(actions)
    transfer.require(actions.ndim == 2 and cues.shape == (len(actions), actions.shape[1] + 1),
                     "Expected aligned paths with one final arrival cue")
    transfer.require(isinstance(length, int) and 1 <= length <= actions.shape[1] and cap > 0,
                     "Invalid window length or cap")
    transfer.require(np.issubdtype(cues.dtype, np.integer) and np.issubdtype(actions.dtype, np.integer) and
                     ((cues >= 0) & (cues < SYMBOLS)).all() and ((actions >= 0) & (actions < ACTION_DIM)).all(),
                     "Invalid cue or action labels")
    tokens = cues[:, :-1] * ACTION_DIM + actions if action_specific else cues[:, :-1]
    starts = actions.shape[1] - length + 1
    transfer.require(len(cues) * starts >= cap, "Incomplete encoder bank for cap")
    windows = np.lib.stride_tricks.sliding_window_view(tokens, length, axis=1).reshape(-1, length)[:cap]
    # Index independently over the actual paths and times, including the
    # final partial path and all path boundaries.
    row = np.arange(cap)
    paths, offset = np.divmod(row, starts)
    times = offset[:, None] + np.arange(length)
    expected = cues[paths[:, None], times]
    if action_specific:
        expected = expected * ACTION_DIM + actions[paths[:, None], times]
    np.testing.assert_array_equal(windows, expected)
    columns = PAIR_COUNT if action_specific else SYMBOLS
    counts = np.zeros((cap, columns), dtype=np.int64)
    np.add.at(counts, (row[:, None], windows), 1)
    np.testing.assert_array_equal(counts.sum(axis=-1), np.full(cap, length))
    for index in {0, min(starts - 1, cap - 1), min(starts, cap - 1), cap - 1}:
        np.testing.assert_array_equal(counts[index], np.bincount(expected[index], minlength=columns))
    return counts


def make_projection(seed, phase, *, cap=CAP, width=WIDTH):
    transfer.require(cap >= width > 0, "Reduced QR needs at least as many rows as columns")
    matrix = prototype_rng(seed, phase, "projection").normal(size=(cap, width))
    projection, _ = np.linalg.qr(matrix, mode="reduced")
    np.testing.assert_allclose(projection.T @ projection, np.eye(width), atol=1e-12, rtol=0)
    return projection


def base_draws(seed, phase):
    random = prototype_rng(seed, phase, "rnn_initialization")
    return {"Wx": random.normal(size=(HIDDEN, INPUT)), "Wh": random.normal(size=(HIDDEN, HIDDEN)),
            "Wy": random.normal(size=(SYMBOLS, HIDDEN))}


def initialize(seed, phase, *, recurrent_sd=SMALL_REC_SD, draws=None):
    """Legacy standard deviations with an optional shared base normal draw."""
    draws = base_draws(seed, phase) if draws is None else draws
    return {"Wx": draws["Wx"] * (2 / (INPUT + HIDDEN)), "Wh": draws["Wh"] * recurrent_sd,
            "bh": np.zeros(HIDDEN), "Wy": draws["Wy"] * (2 / (HIDDEN + SYMBOLS)),
            "by": np.zeros(SYMBOLS)}


def uniform_cue_rows(vectors):
    return np.repeat(vectors, ACTION_DIM, axis=0)


def record_feature(vectors, raw):
    norms = np.linalg.norm(vectors, axis=-1)
    raw_norms = None if raw is None else np.linalg.norm(raw, axis=0)
    if raw_norms is not None and len(raw_norms) == SYMBOLS:
        raw_norms = np.repeat(raw_norms, ACTION_DIM)
    return {
        "pre_norm_by_token": None if raw_norms is None else raw_norms.tolist(),
        "pre_density": None if raw is None else float(np.count_nonzero(raw) / raw.size),
        "post_density": float(np.count_nonzero(vectors) / vectors.size),
        "post_norm_mean": float(norms.mean()), "post_norm_min": float(norms.min()),
        "post_norm_max": float(norms.max()), "post_norm_by_token": norms.tolist(),
    }


def encode_layout(seed, phase, cues, actions, *, cue_length=CUE_LENGTH, pair_length=PAIR_LENGTH, cap=CAP):
    """Return all legacy encoder tables together with deterministic diagnostics."""
    projection = make_projection(seed, phase, cap=cap)
    cue = window_table(cues, actions, length=cue_length, cap=cap)
    pair = window_table(cues, actions, length=pair_length, cap=cap, action_specific=True)
    cue_presence, pair_presence = cue > 0, pair > 0
    transfer.require(all(np.all(counts.sum(axis=0) > 0) for counts in (cue, pair)),
                     "Missing cue/action column in the encoder bank")
    shuffled = transfer.independent_column_shuffle(pair, prototype_rng(seed, phase, "shuffle"))
    np.testing.assert_array_equal(np.square(pair).sum(axis=0), np.square(shuffled).sum(axis=0))
    bernoulli = prototype_rng(seed, phase, "bernoulli_half").integers(0, 2, size=pair.shape, dtype=np.uint8)
    pair_projected = pair.T @ projection
    pair_norms = np.linalg.norm(pair_projected, axis=1)
    transfer.require((pair_norms > 0).all() and np.isfinite(pair_norms).all(), "Degenerate pair count projection")
    gaussian = prototype_rng(seed, phase, "gaussian_direction").normal(size=pair_projected.shape)
    gaussian = transfer.unit_rows(gaussian) * pair_norms[:, None]
    unit = transfer.unit_rows(pair_projected)
    np.testing.assert_allclose(np.linalg.norm(gaussian, axis=1), pair_norms, rtol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(unit, axis=1), 1.0, atol=1e-14, rtol=0)
    features = {
        "raw": (np.zeros_like(pair_projected), None),
        "cue_presence": (uniform_cue_rows(cue_presence.T @ projection), cue_presence),
        "cue_count": (uniform_cue_rows(cue.T @ projection), cue),
        "pair_presence": (pair_presence.T @ projection, pair_presence),
        "pair_count": (pair_projected, pair),
        "shuffled_pair_count": (shuffled.T @ projection, shuffled),
        "bernoulli_half": (bernoulli.T @ projection, bernoulli),
        "gaussian_norm_matched": (gaussian, None),
        "pair_count_unit": (unit, pair),
        "pair_count_large": (pair_projected, pair),
        "pair_count_unit_large": (unit, pair),
    }
    tables = {arm: transfer.feature_table(vectors) for arm, (vectors, _) in features.items()}
    for arm, table in tables.items():
        transfer.require(np.isfinite(table).all(), f"Nonfinite lookup for {arm}")
        np.testing.assert_array_equal(table[..., WIDTH:], tables["raw"][..., WIDTH:])
    diagnostics = {arm: record_feature(vectors, raw) for arm, (vectors, raw) in features.items()}
    checks = {
        "projector_sha256": transfer.sha_array(projection), "orthonormal_columns": True,
        "encoder_rows_per_table": cap, "aligned_preaction_windows": True, "shuffled_histograms_match": True,
        "gaussian_norms_preserved": True, "unit_pair_rows": True,
        "cue_count_sha256": transfer.sha_array(cue), "pair_count_sha256": transfer.sha_array(pair),
    }
    return tables, diagnostics, checks


def make_data(seed, checkpoints, n_eval, destinations):
    data = {}
    seen = set()
    for phase in PHASES:
        layout = transfer.sample_layout(seed, phase)
        np.testing.assert_array_equal(np.bincount(layout), np.full(SYMBOLS, STATES // SYMBOLS))
        sizes = {"encoder": ENCODER_PATHS, "train": checkpoints[-1], "evaluation": n_eval}
        samples = {
            split: transfer.sample_paths(seed, phase, split, size, layout, destinations)
            for split, size in sizes.items()
        }
        for states, cues, actions in samples.values():
            np.testing.assert_array_equal(cues, layout[states])
            np.testing.assert_array_equal(states[:, 1:], destinations[states[:, :-1], actions])
            for s, a in zip(states, actions, strict=True):
                key = (s.tobytes(), a.tobytes())
                transfer.require(key not in seen, "Duplicate path across phases or banks")
                seen.add(key)
        data[phase] = layout, samples
    transfer.require(not np.array_equal(data["source"][0], data["target"][0]), "Duplicate layouts")
    return data


def prepare(seed, design, data):
    tables, features, checks, arrays = {}, {}, {}, {}
    for phase, (layout, samples) in data.items():
        tables[phase], features[phase], checks[phase] = encode_layout(seed, phase, *samples["encoder"][1:])
        arrays[f"{phase}_layout"] = layout
        for split, paths in samples.items():
            arrays.update({f"{phase}_{split}_{name}": val for name, val in
                           zip(("latent", "cues", "actions"), paths, strict=True)})
        arrays.update({f"{phase}_{arm}_table": table for arm, table in tables[phase].items()
                       if design != "timing" or arm == "pair_count"})
    return tables, features, checks, arrays


def fit_rate(episode):
    transfer.require(episode >= 1, "Learning schedule starts with episode one")
    return RATE * .975 ** ((episode - 1) // 25)


def check_rate():
    expected = {1: RATE, 25: RATE, 26: RATE * .975, 50: RATE * .975,
                51: RATE * .975 ** 2, 2500: RATE * .975 ** 99}
    for path, target in expected.items():
        transfer.require(fit_rate(path) == target, f"Incorrect episode schedule at {path}")
    return {str(path): target for path, target in expected.items()}


def weights_hash(weights):
    return {name: transfer.sha_array(weight) for name, weight in weights.items()}


def fit(kernel, paths, evaluation, table, initial, checkpoints, *, freeze=False, short_at=None):
    weights = transfer.copy_weights(initial)
    initial_hashes = weights_hash(weights)
    initial_norm = float(np.linalg.norm(weights["Wh"]))
    began, cpu_began = time.monotonic(), time.process_time()
    cues, actions = paths
    transfer.require(len(cues) >= checkpoints[-1] and len(cues) == len(actions), "Incomplete fit paths")
    curve, outcomes, short = {}, {}, None
    train_nll = 0.0
    for episode, (cue, action) in enumerate(zip(cues[:checkpoints[-1]], actions[:checkpoints[-1]], strict=True), start=1):
        loss, _ = kernel(cue, action, table, weights, fit_rate(episode), freeze)
        train_nll += float(loss)
        if episode == short_at:
            short = weights["Wh"].copy()
        if episode in checkpoints:
            eval_score, totals = transfer.evaluate(kernel, evaluation, table, weights)
            curve[str(episode)] = {
                **eval_score, "train_prequential_nll": train_nll / (episode * transfer.STEPLENGTH),
            }
            outcomes[str(episode)] = totals
    final_hashes = weights_hash(weights)
    transfer.require(all(np.isfinite(value).all() for value in weights.values()), "Nonfinite learnt weights")
    transfer.require((initial_hashes["Wh"] == final_hashes["Wh"]) == freeze, "Core update gate mismatch")
    if short_at is not None:
        transfer.require(short is not None and np.isfinite(short).all(), "Missing short source checkpoint")
    metadata = {
        "checkpoints": curve, "initial_parameter_hashes": initial_hashes, "final_parameter_hashes": final_hashes,
        "initial_core_norm": initial_norm, "final_core_norm": float(np.linalg.norm(weights["Wh"])),
        "elapsed_seconds": time.monotonic() - began, "cpu_seconds": time.process_time() - cpu_began,
    }
    return metadata, weights, outcomes, short


def owned_paths(data, phase, split):
    return data[phase][1][split][1:]


def first_order(train, test, *, uses_action):
    train_cues, train_actions = train
    cues, actions = test
    counts = np.full((SYMBOLS, ACTION_DIM, SYMBOLS) if uses_action else (SYMBOLS, SYMBOLS), .5)
    if uses_action:
        np.add.at(counts, (train_cues[:, :-1], train_actions, train_cues[:, 1:]), 1)
        prob = counts[cues[:, :-1], actions]
    else:
        np.add.at(counts, (train_cues[:, :-1], train_cues[:, 1:]), 1)
        prob = counts[cues[:, :-1]]
    prob /= prob.sum(axis=-1, keepdims=True)
    truth = cues[:, 1:]
    selected = np.take_along_axis(prob, truth[..., None], axis=-1)[..., 0]
    totals = np.column_stack((-np.log(selected).sum(axis=1), (prob.argmax(axis=-1) == truth).sum(axis=1)))
    return transfer.scores_from_totals(totals.sum(axis=0), truth.size), totals


def get_baselines(data):
    summary, arrays = {}, {}
    for phase in PHASES:
        train, test = (owned_paths(data, phase, split) for split in ("train", "evaluation"))
        summary[phase] = {}
        for use_actions in (False, True):
            name = "cue_action" if use_actions else "cue_only"
            summary[phase][name], arrays[f"{phase}_{name}_path_scores"] = first_order(
                train, test, uses_action=use_actions
            )
    return summary, arrays


def matched_core(fresh, source):
    fresh_norm, source_norm = np.linalg.norm(fresh), np.linalg.norm(source)
    transfer.require(np.isfinite(fresh_norm) and fresh_norm > 0 and
                     np.isfinite(source_norm) and source_norm > 0, "Invalid source/fresh core norm")
    matched = fresh * (source_norm / fresh_norm)
    np.testing.assert_allclose(np.linalg.norm(matched), source_norm, rtol=1e-14)
    return matched


def initial_for(arm, phases):
    scale = LARGE_REC_SD if arm in ("pair_count_large", "pair_count_unit_large") else SMALL_REC_SD
    return {phase: initialize(0, phase, recurrent_sd=scale, draws=draws) for phase, draws in phases.items()}


def archive_fit(arm, condition, arrays, fitted, outcomes, *, freeze):
    arrays.update({f"{arm}_{condition}_{name}": val for name, val in fitted.items()
                   if not (freeze and name == "Wh")})
    arrays.update({f"{arm}_{condition}_path_scores_{step}": values for step, values in outcomes.items()})


def run_arm(kernel, data, tables, draws, arm, checkpoints, design, arrays):
    initial = initial_for(arm, draws)
    results, source, paths, short = fit(
        kernel, owned_paths(data, "source", "train"), owned_paths(data, "source", "evaluation"),
        tables["source"][arm], initial["source"], checkpoints, short_at=checkpoints[1]
    )
    archive_fit(arm, "source", arrays, source, paths, freeze=False)
    arrays[f"{arm}_source_Wh_short"] = short
    results["short_core"] = {"norm": float(np.linalg.norm(short)), "sha256": transfer.sha_array(short)}
    scores = {"source": results}
    fresh = initial["target"]
    # Fixed cores are reconstructible from the two donor checkpoints and
    # the fresh draw. Only non-core terminal arrays are stored for them.
    cores = {
        "learned_frozen": source["Wh"],
        "random_frozen": fresh["Wh"],
        "norm_matched_random_frozen": matched_core(fresh["Wh"], source["Wh"]),
        "learned_frozen_short": short,
        "norm_matched_random_frozen_short": matched_core(fresh["Wh"], short),
    }
    targets = ("learned_frozen",) if design == "timing" else CONDITIONS[1:]
    target_hashes = weights_hash(fresh)
    for condition in targets:
        target = transfer.copy_weights(fresh)
        freeze = condition != "fresh_plastic"
        if freeze:
            target["Wh"][:] = cores[condition]
        stop = checkpoints[:2] if condition in SHORT_CONDITIONS else checkpoints
        outcome, fitted, raw, _ = fit(
            kernel, owned_paths(data, "target", "train"), owned_paths(data, "target", "evaluation"),
            tables["target"][arm], target, stop, freeze=freeze,
        )
        require_reset = outcome["initial_parameter_hashes"]
        transfer.require(all(require_reset[name] == target_hashes[name] for name in target_hashes if name != "Wh"),
                         "Target non-core reset differs")
        scores[condition] = outcome
        archive_fit(arm, condition, arrays, fitted, raw, freeze=freeze)
    return scores


def source_paths(base=Path(__file__).resolve().parent):
    return {name: base / name for name in FILES}


def source_hashes(base=Path(__file__).resolve().parent):
    return {name: transfer.sha_file(path) for name, path in source_paths(base).items()}


def log_event(out, state, **values):
    with (out / "run.log").open("a", encoding="utf-8") as file:
        file.write(json.dumps({"state": state, **values}, allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def run(design, seed, out):
    seeds, checkpoints, n_eval = DESIGNS[design]
    transfer.require(seed in seeds, "Wrong seed split")
    spec = specification(design)
    root = Path(__file__).resolve().parent
    started, cpu_started = time.monotonic(), time.process_time()
    hashes = source_hashes()
    out.mkdir(parents=True)
    for name in FILES:
        destination = out / name
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(root / name, destination)
    log_event(out, "started", design=design, seed=seed, sources=hashes)
    arrays, scores = {}, {}
    try:
        kernel, build_command, compiler = transfer.build_kernel(out)
        destinations, _, _ = grid()
        data = make_data(seed, checkpoints, n_eval, destinations)
        tables, features, encoding_checks, arrays = prepare(seed, design, data)
        draws = {phase: base_draws(seed, phase) for phase in PHASES}
        initial = initial_for("pair_count", draws)
        checks = transfer.check_pipeline(kernel, seed, tables["source"]["pair_count"],
                                         data["source"], data["target"], initial["source"], destinations)
        checks["schedule_anchors"] = check_rate()
        for arm in spec["arms"]:
            scores[arm] = run_arm(kernel, data, tables, draws, arm, checkpoints, design, arrays)
            log_event(out, "arm_complete", arm=arm,
                      fit_cpu_seconds={name: vals["cpu_seconds"] for name, vals in scores[arm].items()})
            print(f"{design} prototype transfer seed {seed} completed {arm}", flush=True)
        baselines, baseline_arrays = get_baselines(data)
        arrays.update(baseline_arrays)
    except (Exception, KeyboardInterrupt) as error:
        log_event(out, "failed", error_type=type(error).__name__, error=str(error), completed_arms=list(scores))
        if arrays:
            with (out / "partial.npz").open("xb") as file:
                np.savez_compressed(file, **arrays)
        raise
    ledger = {
        "version": VERSION, "design": design, "seed": seed, "checkpoints": list(checkpoints),
        "scores": scores, "features": features, "encoding_checks": encoding_checks,
        "checks": checks, "baselines": baselines,
    }
    transfer.dump(out / "scores.json", ledger)
    with (out / "arrays.npz").open("xb") as file:
        np.savez_compressed(file, **arrays)
    transfer.require(hashes == source_hashes() == source_hashes(out), "Frozen source snapshot changed")
    manifest = {
        "version": VERSION, "design": design, "seed": seed, "config": spec,
        "source_hashes": hashes, "artifact_hashes": {name: transfer.sha_file(out / name)
                                                     for name in ("scores.json", "arrays.npz", "transfer_kernel.so")},
        "invocation": [sys.executable, *sys.argv], "build_command": build_command, "compiler_version": compiler,
        "wall_seconds": time.monotonic() - started, "cpu_seconds_excluding_compiler": time.process_time() - cpu_started,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
                        "machine": platform.machine(), "threads": {key: os.environ[key] for key in THREADS}},
    }
    try:
        check_archive(out, manifest)
    except (Exception, KeyboardInterrupt) as error:
        log_event(out, "failed_readback", error_type=type(error).__name__, error=str(error))
        raise
    log_event(out, "verified", design=design, seed=seed)
    transfer.dump(out / "manifest.partial.json", manifest)
    (out / "manifest.partial.json").rename(out / "manifest.json")
    print(json.dumps({"design": design, "seed": seed, "wall_seconds": manifest["wall_seconds"],
                      "verified": True}), flush=True)


def check_scores(archive, arm, condition, metrics, n_eval, checkpoints, data, tables, kernel, weights):
    steps = [str(step) for step in checkpoints]
    transfer.require(list(metrics["checkpoints"]) == steps, "Wrong fit checkpoints")
    transfer.verify_curve(archive, f"{arm}_{condition}", metrics["checkpoints"])
    for step in steps:
        raw = archive[f"{arm}_{condition}_path_scores_{step}"]
        transfer.require(raw.shape == (n_eval, 2) and np.isfinite(raw).all(), "Malformed path scores")
        loss, hits = raw.T
        transfer.require(np.all(loss >= 0) and np.all(hits == np.rint(hits)) and
                         np.all((hits >= 0) & (hits <= transfer.STEPLENGTH)), "Out-of-range per-path scores")
    phase = "source" if condition == "source" else "target"
    _, totals = transfer.evaluate(kernel, owned_paths(data, phase, "evaluation"), tables[phase][arm], weights)
    np.testing.assert_array_equal(totals, archive[f"{arm}_{condition}_path_scores_{steps[-1]}"])


def restored(archive, arm, condition, core=None):
    weights = {name: archive[f"{arm}_{condition}_{name}"] for name in transfer.WEIGHT_NAMES
               if not (core is not None and name == "Wh")}
    if core is not None:
        weights["Wh"] = core
    return weights


def verify_arm(archive, arm, ledger, data, tables, draws, kernel, design):
    _, checkpoints, n_eval = DESIGNS[design]
    spec = specification(design)
    transfer.require(set(ledger) == set(spec["conditions"]), "Incomplete recurrence conditions")
    weights = restored(archive, arm, "source")
    earlier = archive[f"{arm}_source_Wh_short"]
    earlier_meta = ledger["source"]["short_core"]
    transfer.require(earlier.shape == (HIDDEN, HIDDEN) and
                     transfer.sha_array(earlier) == earlier_meta["sha256"] and
                     float(np.linalg.norm(earlier)) == earlier_meta["norm"], "Wrong source handoff checkpoint")
    init = initial_for(arm, draws)
    fresh = init["target"]["Wh"]
    fixed = {
        "learned_frozen": weights["Wh"], "random_frozen": fresh,
        "norm_matched_random_frozen": matched_core(fresh, weights["Wh"]),
        "learned_frozen_short": earlier, "norm_matched_random_frozen_short": matched_core(fresh, earlier),
    }
    for condition, metadata in ledger.items():
        phase = "source" if condition == "source" else "target"
        expected = transfer.copy_weights(init[phase])
        core = fixed.get(condition)
        if core is not None:
            expected["Wh"][:] = core
        restored_weights = weights if condition == "source" else restored(archive, arm, condition, core)
        actual_start, actual_end = metadata["initial_parameter_hashes"], metadata["final_parameter_hashes"]
        transfer.require(weights_hash(expected) == actual_start and weights_hash(restored_weights) == actual_end,
                         f"Parameter archive mismatch for {arm} {condition}")
        transfer.require((actual_start["Wh"] == actual_end["Wh"]) == (core is not None),
                         f"Frozen-core equality mismatch for {arm} {condition}")
        np.testing.assert_allclose(metadata["initial_core_norm"], np.linalg.norm(expected["Wh"]), rtol=1e-14)
        np.testing.assert_allclose(metadata["final_core_norm"], np.linalg.norm(restored_weights["Wh"]), rtol=1e-14)
        steps = checkpoints[:2] if condition in SHORT_CONDITIONS else checkpoints
        check_scores(archive, arm, condition, metadata, n_eval, steps, data, tables, kernel, restored_weights)


def check_archive(out, manifest):
    transfer.require(manifest["version"] == VERSION, "Incompatible prototype transfer archive")
    design, seed = manifest["design"], manifest["seed"]
    seeds, checkpoints, n_eval = DESIGNS[design]
    spec = specification(design)
    transfer.require(seed in seeds and manifest["config"] == spec, "Unexpected frozen transfer configuration")
    transfer.require(manifest["source_hashes"] == source_hashes(out) == source_hashes(),
                     "Use the intact archived runner and protocol")
    artifact = manifest["artifact_hashes"]
    transfer.require(set(artifact) == {"scores.json", "arrays.npz", "transfer_kernel.so"}, "Missing archive artifact")
    for filename, digest in artifact.items():
        transfer.require(transfer.sha_file(out / filename) == digest, f"Corrupted archive file {filename}")
    ledger = json.loads((out / "scores.json").read_text())
    transfer.require((ledger["version"], ledger["design"], ledger["seed"]) == (VERSION, design, seed) and
                     ledger["checkpoints"] == list(checkpoints), "Score ledger identity differs")
    transfer.require(set(ledger["scores"]) == set(spec["arms"]), "Wrong arm set")
    destinations, _, _ = grid()
    data = make_data(seed, checkpoints, n_eval, destinations)
    tables, features, encoding_checks, arrays = prepare(seed, design, data)
    transfer.require(features == ledger["features"] and encoding_checks == ledger["encoding_checks"],
                     "Reconstructed features changed")
    bases, derived = get_baselines(data)
    transfer.require(bases == ledger["baselines"], "First-order baseline readback differs")
    arrays.update(derived)
    kernel = transfer.Kernel(out / "transfer_kernel.so")
    draws = {phase: base_draws(seed, phase) for phase in PHASES}
    init = initial_for("pair_count", draws)
    checks = transfer.check_pipeline(kernel, seed, tables["source"]["pair_count"],
                                     data["source"], data["target"], init["source"], destinations)
    checks["schedule_anchors"] = check_rate()
    transfer.require(checks == ledger["checks"], "Numerical audits differ")
    with np.load(out / "arrays.npz", allow_pickle=False) as archive:
        for name, value in arrays.items():
            np.testing.assert_array_equal(archive[name], value, err_msg=name)
        for arm in spec["arms"]:
            verify_arm(archive, arm, ledger["scores"][arm], data, tables, draws, kernel, design)
    return ledger


def report(out, emit=True):
    manifest = json.loads((out / "manifest.json").read_text())
    scores = check_archive(out, manifest)
    if emit:
        print(json.dumps({"design": manifest["design"], "seed": manifest["seed"], "verified": True,
                          "wall_seconds": manifest["wall_seconds"]}), flush=True)
    return scores, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for design, (seeds, _, _) in DESIGNS.items():
        command = commands.add_parser(design)
        command.add_argument("--seed", type=int, choices=seeds, default=seeds[0], required=design == "full")
        command.add_argument("--out", type=Path, required=True, help="new immutable output directory")
    commands.add_parser("report").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "report":
        report(args.out)
    else:
        run(args.command, args.seed, args.out)


if __name__ == "__main__":
    main()
