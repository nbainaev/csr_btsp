#!/usr/bin/env python3
"""Locked CSR navigation and frozen-recurrence transfer on independent roots."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from datetime import datetime, timezone

# Set by the invoker before importing NumPy or spawning any worker.
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
if any(os.environ.get(key) != "1" for key in THREADS):
    raise SystemExit("Set all three numerical thread limits to 1 before launch")

import numpy as np
import tuned_control as tc
from tuned_control import legacy, pc, transfer
from assay import grid

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "archived"
SELECTION_ROOT = ROOT / "selections"
CONFIRMATION = "CSR-20270101-FROZEN"
ARCHIVED_MANIFEST_SHA = "9385620904fde6998fdb381e8d5fce8fc8bfbdc5874d40af3827870c0db68042"
ENCODINGS = tuple(tc.ENCODERS)
MATCHED_ARMS = {
    "shuffled_pair_count_matched": "shuffled_pair_count",
    "gaussian_norm_matched_pair_settings": "gaussian_norm_matched",
}
TRANSFER_ARMS = ("transfer_learned_frozen", "transfer_matched_random_frozen")
PRODUCTION_ROOTS = [("grid", seed) for seed in range(67100, 67116)] + [
    ("graph", seed) for seed in range(67200, 67216)]
FIXTURE_ROOTS = [("grid", 67001), ("graph", 67002)]
PRODUCTION_CHECKPOINTS = (200, 500, 1000, 2500, 5000)
FIXTURE_CHECKPOINTS = (4, 29)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_manifest():
    path = ROOT / "SOURCE.sha256"
    entries = {}
    for line in path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(file_sha(ROOT / name) == digest, f"Snapshot mismatch: {name}")
        entries[name] = digest
    return {"sha256": file_sha(path), "files": entries}


def write_json(path, record):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")


def array_hashes(arrays):
    return {name: transfer.sha_array(value) for name, value in arrays.items()}


def save_arrays(path, arrays):
    """Immutable compressed receipt with exact array readback."""
    hashes = array_hashes(arrays)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(path, allow_pickle=False) as readback:
        require(set(readback.files) == set(arrays), f"Missing arrays in {path}")
        require(array_hashes(readback) == hashes, f"Array readback failed: {path}")
    return {"file": path.name, "sha256": file_sha(path), "array_hashes": hashes}


def selections():
    result = {}
    for name in ENCODINGS:
        path = SELECTION_ROOT / name / "selection.json"
        selected = json.loads(path.read_text())
        require(selected["encoding"] == name and selected["mode"] == "scientific" and
                selected["manifest_sha"] == ARCHIVED_MANIFEST_SHA and
                selected["trial_counts"]["COMPLETE"] == 60 and
                selected["study_status"] == "complete", f"Unexpected archived selection: {name}")
        result[name] = tc.TunedConfig.from_params(selected["params"])
    return result


def graph_destinations(seed):
    """Two undirected edge-disjoint random Hamiltonian cycles with inverse actions."""
    random = np.random.default_rng(np.random.SeedSequence([seed, 20270101, 2]))
    first = random.permutation(100)
    forward_first = np.empty(100, dtype=np.uint8)
    inverse_first = np.empty(100, dtype=np.uint8)
    forward_first[first] = np.roll(first, -1)
    inverse_first[first] = np.roll(first, 1)
    attempts = 0
    while True:
        attempts += 1
        second = random.permutation(100)
        following = np.roll(second, -1)
        if not np.any((following == forward_first[second]) | (following == inverse_first[second])):
            break
    forward_second = np.empty(100, dtype=np.uint8)
    inverse_second = np.empty(100, dtype=np.uint8)
    forward_second[second] = np.roll(second, -1)
    inverse_second[second] = np.roll(second, 1)
    destinations = np.ascontiguousarray(np.column_stack((forward_first, inverse_first,
                                                        forward_second, inverse_second)))
    states = np.arange(100)
    np.testing.assert_array_equal(destinations[destinations[:, 0], 1], states)
    np.testing.assert_array_equal(destinations[destinations[:, 2], 3], states)
    require(np.all(np.diff(np.sort(destinations, axis=1), axis=1) > 0) and
            np.all(destinations != states[:, None]), "Graph edge or self-loop violation")
    return destinations, {"cycle_1": first.tolist(), "cycle_2": second.tolist(),
                          "cycle_2_draws": attempts}


def data_for(task, seed, episodes):
    if task == "grid":
        return pc.data_for(seed, episodes), {}
    require(task == "graph", f"Unknown task: {task}")
    destinations, topology = graph_destinations(seed)
    layout = transfer.sample_layout(seed, pc.PHASE)
    arrays = {"layout": layout, "destinations": destinations}
    for split, stream, paths in (("encoder", "encoder", legacy.ENCODER_PATHS),
                                 ("probe", "prediction_probe", pc.PROBES)):
        latent, cues, actions = transfer.sample_paths(seed, pc.PHASE, stream,
                                                      paths, layout, destinations)
        arrays.update({f"{split}_states": latent, f"{split}_cues": cues,
                       f"{split}_actions": actions})
    non_goal = np.delete(np.arange(100, dtype=np.uint8), pc.GOAL)
    arrays.update(
        training_starts=pc.rng(seed, "training_starts").choice(non_goal, size=episodes),
        training_uniforms=pc.rng(seed, "training_uniforms").random((episodes, pc.HORIZON)),
        evaluation_starts=pc.rng(seed, "evaluation_starts").permutation(np.repeat(non_goal, 2)),
        evaluation_uniforms=pc.rng(seed, "evaluation_uniforms").random((pc.EVALUATIONS, pc.HORIZON)),
    )
    return arrays, topology


def validate_data(arrays):
    destinations, layout = arrays["destinations"], arrays["layout"]
    np.testing.assert_array_equal(np.bincount(layout), np.full(10, 10))
    for split in ("encoder", "probe"):
        states, cues, actions = (arrays[f"{split}_{key}"] for key in ("states", "cues", "actions"))
        np.testing.assert_array_equal(states[:, 1:], destinations[states[:, :-1], actions])
        np.testing.assert_array_equal(cues, layout[states])
    require(np.all(arrays["training_starts"] != pc.GOAL), "Training starts at goal")
    np.testing.assert_array_equal(np.sort(arrays["evaluation_starts"]),
                                  np.repeat(np.delete(np.arange(100), pc.GOAL), 2))


class FrozenSupervised:
    """Same kernel, with recurrent updates disabled on every call, even warm-up."""
    def __init__(self, kernel):
        self.kernel = kernel

    def __call__(self, cues, actions, table, recurrent, rate=0.0, freeze=False, predict=False):
        return self.kernel(cues, actions, table, recurrent, rate=rate, freeze=True, predict=predict)


def donor_for(seed, supervised, config, fixture):
    donor_seed = seed + 30000
    phase = "source"
    destinations = np.ascontiguousarray(grid()[0], dtype=np.uint8)
    layout = transfer.sample_layout(donor_seed, phase)
    count = 8 if fixture else 2500
    encoder = transfer.sample_paths(donor_seed, phase, "encoder", legacy.ENCODER_PATHS,
                                    layout, destinations)
    train = transfer.sample_paths(donor_seed, phase, "train", count, layout, destinations)
    evaluation = transfer.sample_paths(donor_seed, phase, "evaluation", 3 if fixture else 48,
                                       layout, destinations)
    tables, _, checks = legacy.encode_layout(donor_seed, phase, *encoder[1:],
                                             cue_length=config.window_length,
                                             pair_length=config.window_length)
    initial = legacy.initialize(donor_seed, phase)
    checkpoints = (1, 2, 4, 6, 8) if fixture else (20, 160, 500, 1250, 2500)
    metadata, weights, outcomes, _ = legacy.fit(supervised, train[1:], evaluation[1:],
                                                tables["pair_count"], initial, checkpoints)
    metadata.update({"seed": donor_seed, "phase": phase, "paths": count,
                     "window_length": config.window_length, "encoder_checks": checks,
                     "layout_hash": transfer.sha_array(layout),
                     "training_path_hashes": array_hashes(dict(zip(("states", "cues", "actions"), train))),
                     "encoder_path_hashes": array_hashes(dict(zip(("states", "cues", "actions"), encoder))),
                     "evaluation_path_hashes": array_hashes(dict(zip(("states", "cues", "actions"), evaluation))),
                     "checkpoint_probe_totals": {key: value.tolist() for key, value in outcomes.items()}})
    return weights["Wh"].copy(), metadata


def run_fit(arm, encoding, config, arrays, table, root, acting, supervised, initial,
            actor, critic, checkpoints, frozen):
    out = root / arm
    out.mkdir()
    prefix = "fit"
    # The archived loop writes checkpoint weights and training tapes into its
    # argument dictionary. These are transient; only their exact hashes survive.
    work = dict(arrays)
    begin = time.monotonic()
    initial_hashes = {"rnn": array_hashes(initial), "actor": array_hashes(actor),
                      "critic": array_hashes(critic)}
    result = tc.run_tuned(acting, FrozenSupervised(supervised) if frozen else supervised,
                          work, encoding, checkpoints[0], checkpoints, checkpoints[-1],
                          {encoding: table}, initial, actor, critic, config,
                          array_prefix=prefix, store_checkpoints=True,
                          store_training=True, store_final_tapes=True)
    checkpoint_hashes = {}
    receipt_arrays = {"feature_table": table}
    for checkpoint in checkpoints:
        key = f"{prefix}__checkpoint_{checkpoint}"
        checkpoint_hashes[str(checkpoint)] = {
            name: array_hashes(pc.restore(work, key, name)) for name in ("rnn", "actor", "critic")}
        if frozen:
            require(checkpoint_hashes[str(checkpoint)]["rnn"]["Wh"] == initial_hashes["rnn"]["Wh"],
                    f"Frozen R changed: {arm}/{checkpoint}")
        for field in pc.TAPE_FIELDS:
            receipt_arrays[f"checkpoint_{checkpoint}_{field}"] = work[f"{key}_{field}"]
        receipt_arrays[f"checkpoint_{checkpoint}_probe_totals"] = work[f"{key}_probe_totals"]
    for field in pc.TAPE_FIELDS:
        np.testing.assert_array_equal(receipt_arrays[f"checkpoint_{checkpoints[-1]}_{field}"],
                                      work[f"{prefix}__final_{field}"])
    final_hashes = checkpoint_hashes[str(checkpoints[-1])]
    require(final_hashes == result["final_weight_hashes"], "Final checkpoint weights differ")
    if not frozen:
        require(final_hashes["rnn"]["Wh"] != initial_hashes["rnn"]["Wh"], "Trainable R did not change")
    result.update({"arm": arm, "frozen_recurrent": frozen,
                   "initial_weight_hashes": initial_hashes,
                   "checkpoint_weight_hashes": checkpoint_hashes,
                   "initial_recurrent_norm": float(np.linalg.norm(initial["Wh"])),
                   "final_recurrent_norm": float(np.linalg.norm(pc.restore(work, f"{prefix}__checkpoint_{checkpoints[-1]}", "rnn")["Wh"])),
                   "training_tape_hashes": array_hashes(pc.get_tapes(work, f"{prefix}__training")),
                   "evaluation_receipt": save_arrays(out / "evaluation.npz", receipt_arrays),
                   "wall_with_receipt_seconds": time.monotonic() - begin})
    write_json(out / "result.json", result)
    return result


def run_root(task, seed, output, kernel_directory, fixture):
    root = output / task / f"seed_{seed}"
    root.mkdir(parents=True)
    began = time.monotonic()
    checkpoints = FIXTURE_CHECKPOINTS if fixture else PRODUCTION_CHECKPOINTS
    standard = selections()
    acting = pc.ActingKernel(kernel_directory / "prototype_control.so")
    supervised = transfer.Kernel(kernel_directory / "transfer_kernel.so")
    arrays, topology = data_for(task, seed, checkpoints[-1])
    validate_data(arrays)
    data_hashes = array_hashes(arrays)
    persistent_data = {key: value for key, value in arrays.items() if not key.startswith("training_")}
    write_json(root / "data.json", {"task": task, "seed": seed, "topology": topology,
                                    "all_array_hashes": data_hashes,
                                    "data_receipt": save_arrays(root / "data.npz", persistent_data)})
    initial = legacy.initialize(seed, pc.PHASE)
    actor, critic = pc.initial_head(seed, "actor", 4), pc.initial_head(seed, "critic", 1)
    feature_cache = {}
    arms = [(name, name, name) for name in ENCODINGS]
    arms += [(name, encoding, "pair_count") for name, encoding in MATCHED_ARMS.items()]
    for arm, encoding, config_name in arms:
        config = standard[config_name]
        if config.window_length not in feature_cache:
            feature_cache[config.window_length] = legacy.encode_layout(
                seed, pc.PHASE, arrays["encoder_cues"], arrays["encoder_actions"],
                cue_length=config.window_length, pair_length=config.window_length)
        tables, _, _ = feature_cache[config.window_length]
        run_fit(arm, encoding, config, arrays, tables[encoding], root, acting, supervised,
                initial, actor, critic, checkpoints, False)
    transfer_checks = None
    if task == "grid":
        config = standard["pair_count"]
        donor, donor_record = donor_for(seed, supervised, config, fixture)
        write_json(root / "donor.json", donor_record)
        matched = legacy.matched_core(initial["Wh"], donor)
        table = feature_cache[config.window_length][0]["pair_count"]
        transferred = []
        for arm, core in zip(TRANSFER_ARMS, (donor, matched), strict=True):
            target = transfer.copy_weights(initial)
            target["Wh"] = core.copy()
            result = run_fit(arm, "pair_count", config, arrays, table, root, acting, supervised,
                             target, actor, critic, checkpoints, True)
            transferred.append(result)
        learned, random = transferred
        for record in transferred:
            for name in ("Wx", "bh", "Wy", "by"):
                require(record["initial_weight_hashes"]["rnn"][name] == transfer.sha_array(initial[name]),
                        "Transferred a non-recurrent parameter")
            require(record["initial_weight_hashes"]["actor"] == array_hashes(actor) and
                    record["initial_weight_hashes"]["critic"] == array_hashes(critic), "Transferred a policy")
        # Shared random warm-up is independent of the hidden and recurrent state.
        require(learned["initial_weight_hashes"]["rnn"]["Wh"] ==
                donor_record["final_parameter_hashes"]["Wh"], "Wrong donor recurrent matrix")
        require(learned["initial_weight_hashes"]["rnn"]["Wh"] !=
                random["initial_weight_hashes"]["rnn"]["Wh"], "Transfer arms have identical R")
        np.testing.assert_allclose(learned["initial_recurrent_norm"], random["initial_recurrent_norm"], rtol=1e-14)
        transfer_checks = {"donor_seed": seed + 30000, "norm_matched": True,
                           "other_initial_parameters_identical_to_fresh_target": True,
                           "frozen_at_every_checkpoint": True,
                           "learned_R_equals_donor": True}
    require(array_hashes(arrays) == data_hashes, "Base data changed across fits")
    write_json(root / "finished.json", {"task": task, "seed": seed,
                                       "arms": [name for name, _, _ in arms] + (list(TRANSFER_ARMS) if task == "grid" else []),
                                       "encoder_checks": {str(w): entry[2] for w, entry in feature_cache.items()},
                                       "transfer_checks": transfer_checks,
                                       "wall_seconds": time.monotonic() - began,
                                       "pid": os.getpid()})
    return {"task": task, "seed": seed, "wall_seconds": time.monotonic() - began}


def prepare_kernels(out):
    out.mkdir()
    for source in ("prototype_control.cpp", "transfer_kernel.cpp"):
        shutil.copyfile(ARCHIVE / source, out / source)
    _, acting_command, acting_seconds = pc.build_acting(out)
    _, supervised_command, compiler = transfer.build_kernel(out)
    write_json(out / "build.json", {"commands": [acting_command, supervised_command],
                                   "compiler": compiler, "acting_compile_seconds": acting_seconds,
                                   "hashes": {name: file_sha(out / name) for name in
                                              ("prototype_control.cpp", "transfer_kernel.cpp",
                                               "prototype_control.so", "transfer_kernel.so")}})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fixture", "production"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--confirm-production")
    args = parser.parse_args()
    fixture = args.mode == "fixture"
    require(1 <= args.workers <= 12, "Worker limit is 12")
    require(not fixture or args.workers == 1, "Fixture is single-process")
    require(fixture or args.confirm_production == CONFIRMATION, "Production must be explicitly released")
    require(not fixture or args.confirm_production is None, "Fixture refuses production release")
    snapshot = source_manifest()
    standard = selections()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    roots = FIXTURE_ROOTS if fixture else PRODUCTION_ROOTS
    checkpoints = FIXTURE_CHECKPOINTS if fixture else PRODUCTION_CHECKPOINTS
    write_json(out / "manifest.json", {"mode": args.mode, "source_manifest": snapshot,
                                       "roots": roots, "workers": args.workers,
                                       "checkpoints": checkpoints,
                                       "selected_configs": {name: config.to_params() for name, config in standard.items()},
                                       "matched_arms": MATCHED_ARMS, "transfer_arms": TRANSFER_ARMS,
                                       "donor_paths": 8 if fixture else 2500,
                                       "created_utc": datetime.now(timezone.utc).isoformat(),
                                       "environment": tc.environment_fields([sys.executable, *sys.argv]),
                                       "pid": os.getpid()})
    kernels = prepare_kernels(out / "kernels")
    completed = []
    if args.workers == 1:
        for task, seed in roots:
            completed.append(run_root(task, seed, out, kernels, fixture))
            print(json.dumps(completed[-1]), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(run_root, task, seed, out, kernels, fixture): (task, seed)
                       for task, seed in roots}
            try:
                for future in as_completed(futures):
                    completed.append(future.result())
                    print(json.dumps(completed[-1]), flush=True)
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise
    require(source_manifest() == snapshot, "Source changed during run")
    require(len(completed) == len(roots), "Incomplete roots")
    write_json(out / "finished.json", {"completed": completed, "source_manifest_sha": snapshot["sha256"],
                                      "finished_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
