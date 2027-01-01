#!/usr/bin/env python3
"""Matched-width current-cue access intervention using the frozen learner."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PROTOCOL = "CSR-TIMING-20270101-v1"
ENCODINGS = ("cue_count", "cue_presence", "pair_count", "pair_presence")
CONDITIONS = ("delayed", "current")
ARMS = tuple(f"{encoding}__{condition}" for encoding in ENCODINGS for condition in CONDITIONS)
FIXTURE_ROOTS = (("grid", 69001), ("graph", 69002))
PRODUCTION_ROOTS = tuple(("grid", seed) for seed in range(69100, 69116)) + tuple(
    ("graph", seed) for seed in range(69200, 69216))
HIDDEN, CUES, INPUT = 128, 10, 138


def load_harness(source):
    source = source.resolve()
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    import study as sol
    sol.require(Path(sol.__file__).resolve() == source / "study.py", "Unexpected harness import")
    return sol


def extended_head(sol, head):
    result = sol.pc.copy_head(head)
    result["W1"] = sol.np.concatenate((head["W1"], sol.np.zeros((HIDDEN, CUES))), axis=1)
    sol.np.testing.assert_array_equal(result["W1"][:, :HIDDEN], head["W1"])
    sol.require(not result["W1"][:, HIDDEN:].any(), "Nonzero initial cue weights")
    return result


class TimingKernel:
    def __init__(self, sol, path, current, fixture):
        self.sol, self.current, self.fixture = sol, current, fixture
        np = sol.np
        library = ctypes.CDLL(str(path.resolve()))
        self.episode = library.timing_episode
        indices = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
        doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.episode.argtypes = (
            ctypes.c_int, indices, indices, doubles, ctypes.c_bool, ctypes.c_bool,
            *([doubles] * 10), doubles, indices, indices, doubles, indices, doubles,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        )
        self.episode.restype = ctypes.c_int
        self.checks = {"episodes": 0, "steps": 0, "policy_steps": 0,
                       "max_hidden_error": 0.0, "max_logit_error": 0.0}

    def __call__(self, start, layout, destinations, uniforms, table, recurrent, actor,
                 *, uniform=False, audit=False):
        sol, np = self.sol, self.sol.np
        horizon = sol.pc.HORIZON
        states = np.empty((horizon, INPUT))
        obs = np.empty(horizon + 1, dtype=np.uint8)
        actions = np.empty(horizon, dtype=np.uint8)
        rewards = np.empty(horizon)
        collisions = np.empty(horizon, dtype=np.uint8)
        totals = np.empty(2)
        probabilities = np.empty((horizon, 4)) if audit else None
        forecast = np.empty((horizon, CUES)) if audit else None
        logits = np.empty((horizon, 4)) if not uniform else None
        steps = self.episode(
            int(start), layout, destinations, uniforms, uniform, self.current, table,
            *(recurrent[name] for name in sol.transfer.WEIGHT_NAMES),
            *(actor[name] for name in sol.pc.HEAD_NAMES),
            states, obs, actions, rewards, collisions, totals,
            probabilities.ctypes.data if audit else None,
            forecast.ctypes.data if audit else None,
            logits.ctypes.data if logits is not None else None,
        )
        sol.require(1 <= steps <= horizon and np.isfinite(totals).all() and
                    np.isfinite(states[:steps]).all(), "Invalid acting episode")
        sol.require(not states[0, :HIDDEN].any(), "Nonzero initial hidden state")
        suffix = np.eye(CUES)[obs[:steps]] if self.current else np.zeros((steps, CUES))
        np.testing.assert_array_equal(states[:steps, HIDDEN:], suffix)
        episode = {"states": states[:steps], "obs": obs[:steps + 1], "actions": actions[:steps],
                   "rewards": rewards[:steps], "collisions": collisions[:steps], "prediction": totals}
        if logits is not None:
            episode["logits"] = logits[:steps]
        if audit:
            episode.update(actor_probabilities=probabilities[:steps], cue_probabilities=forecast[:steps])
        self.checks["episodes"] += 1
        self.checks["steps"] += steps
        if self.fixture:
            # Independently re-evaluate every recurrent pre-action hidden state,
            # using the stored pre-action cue, executed action and previous saved state.
            # Checking each recurrence locally avoids accumulated floating-point drift.
            expected = np.empty((steps, HIDDEN))
            hidden = np.zeros(HIDDEN)
            cell = int(start)
            for index in range(steps):
                expected[index] = hidden
                cue, action = int(obs[index]), int(actions[index])
                sol.require(cue == int(layout[cell]), "Pre-action cue timing mismatch")
                hidden = np.tanh(recurrent["Wx"] @ table[cue, action] +
                                 recurrent["Wh"] @ states[index, :HIDDEN] + recurrent["bh"])
                cell = int(destinations[cell, action])
            sol.require(int(obs[steps]) == int(layout[cell]), "Final cue timing mismatch")
            np.testing.assert_allclose(states[:steps, :HIDDEN], expected, atol=1e-10, rtol=0.)
            self.checks["max_hidden_error"] = max(self.checks["max_hidden_error"],
                                                 float(np.max(np.abs(states[:steps, :HIDDEN] - expected))))
            if logits is not None:
                expected_logits = sol.pc.forward(states[:steps], actor)[0]
                np.testing.assert_allclose(expected_logits, logits[:steps], atol=1e-10, rtol=0.)
                self.checks["max_logit_error"] = max(self.checks["max_logit_error"],
                                                   float(np.max(np.abs(expected_logits - logits[:steps]))))
                self.checks["policy_steps"] += steps
        return episode


def initial_equivalence(sol, kernel_path, kernels, arrays, table, recurrent, old_actor, old_critic,
                        actor, critic):
    np = sol.np
    old_kernel = sol.pc.ActingKernel(kernels / "prototype_control.so")
    delayed = TimingKernel(sol, kernel_path, False, True)
    current = TimingKernel(sol, kernel_path, True, True)
    args = (arrays["evaluation_starts"][0], arrays["layout"], arrays["destinations"],
            arrays["evaluation_uniforms"][0], table, recurrent)
    old = old_kernel(*args, old_actor, audit=True)
    first = delayed(*args, actor, audit=True)
    second = current(*args, actor, audit=True)
    for result in (first, second):
        for name in ("obs", "actions", "rewards", "collisions"):
            np.testing.assert_array_equal(result[name], old[name])
        np.testing.assert_allclose(result["states"][:, :HIDDEN], old["states"], atol=1e-10, rtol=0.)
        for name in ("logits", "prediction", "actor_probabilities", "cue_probabilities"):
            np.testing.assert_allclose(result[name], old[name], atol=1e-10, rtol=0.)
        np.testing.assert_allclose(sol.pc.forward(result["states"], critic)[0],
                                   sol.pc.forward(old["states"], old_critic)[0], atol=1e-10, rtol=0.)
    # A controlled nonzero cue weight must change the first decision's logits
    # and critic value only for the current-cue condition, with h initially zero.
    cue = int(first["obs"][0])
    synthetic_actor = {name: np.zeros_like(value) for name, value in actor.items()}
    synthetic_critic = {name: np.zeros_like(value) for name, value in critic.items()}
    for head in (synthetic_actor, synthetic_critic):
        head["W1"][0, HIDDEN + cue] = 1.
        head["W2"][0, 0] = 1.
    synthetic_delayed = delayed(*args, synthetic_actor)
    synthetic_current = current(*args, synthetic_actor)
    np.testing.assert_array_equal(synthetic_delayed["logits"][0], [0., 0., 0., 0.])
    np.testing.assert_array_equal(synthetic_current["logits"][0], [1., 0., 0., 0.])
    np.testing.assert_array_equal(sol.pc.forward(synthetic_delayed["states"][:1], synthetic_critic)[0], [[0.]])
    np.testing.assert_array_equal(sol.pc.forward(synthetic_current["states"][:1], synthetic_critic)[0], [[1.]])
    return {"initial_old_and_both_augmented_episodes_agree": True,
            "actor_and_critic_initial_outputs_agree": True, "synthetic_cue_weight_sensitivity": True}


def run_fit(sol, root, encoding, condition, config, arrays, table, kernel_path, supervised,
            initial, actor, critic, checkpoints, fixture):
    np = sol.np
    acting = TimingKernel(sol, kernel_path, condition == "current", fixture)
    arm = f"{encoding}__{condition}"
    checks = {name: {"updates": 0, "max_cue_gradient": 0., "max_cue_weight": 0.}
              for name in ("actor", "critic")}
    original_update = sol.pc.Adam.update

    def observe_update(optimizer, head, grads, step, learning_rate):
        name = "actor" if head["W2"].shape[0] == 4 else "critic"
        cue_gradient = float(np.max(np.abs(grads["W1"][:, HIDDEN:])))
        returned = original_update(optimizer, head, grads, step, learning_rate)
        cue_weight = float(np.max(np.abs(head["W1"][:, HIDDEN:])))
        if condition == "delayed":
            sol.require(cue_gradient == 0. and cue_weight == 0., "Delayed head received current-cue gradient")
        record = checks[name]
        record["updates"] += 1
        record["max_cue_gradient"] = max(record["max_cue_gradient"], cue_gradient)
        record["max_cue_weight"] = max(record["max_cue_weight"], cue_weight)
        return returned

    # Observe the actual inherited optimizer call without changing its inputs,
    # returned values, update order, or numerical operations in either arm.
    sol.pc.Adam.update = observe_update
    try:
        result = sol.run_fit(arm, encoding, config, arrays, table, root, acting, supervised,
                             initial, actor, critic, checkpoints, False)
    finally:
        sol.pc.Adam.update = original_update
    for record in checks.values():
        sol.require(record["updates"] == len(result["updates"]), "Missing optimizer observations")
        if fixture and condition == "current":
            sol.require(record["max_cue_gradient"] > 0. and record["max_cue_weight"] > 0.,
                        "Current-cue suffix did not learn in fixture")
    sol.write_json(root / arm / "timing_checks.json", {"condition": condition, "head_input": INPUT,
                                                       "acting_checks": acting.checks, "optimizer_checks": checks,
                                                       "fixture_hidden_replay": fixture})
    return result


def run_root(task, seed, out, kernels, fixture, source):
    sol = load_harness(source)
    began = time.monotonic()
    root = out / task / f"seed_{seed}"
    root.mkdir(parents=True)
    checkpoints = sol.FIXTURE_CHECKPOINTS if fixture else sol.PRODUCTION_CHECKPOINTS
    standard = sol.selections()
    arrays, topology = sol.data_for(task, seed, checkpoints[-1])
    sol.validate_data(arrays)
    data_hashes = sol.array_hashes(arrays)
    persistent = {name: arr for name, arr in arrays.items() if not name.startswith("training_")}
    sol.write_json(root / "data.json", {"task": task, "seed": seed, "topology": topology,
                                        "all_array_hashes": data_hashes,
                                        "data_receipt": sol.save_arrays(root / "data.npz", persistent)})
    kernel_path = kernels / "timing_kernel.so"
    supervised = sol.transfer.Kernel(kernels / "transfer_kernel.so")
    initial = sol.legacy.initialize(seed, sol.pc.PHASE)
    old_actor = sol.pc.initial_head(seed, "actor", 4)
    old_critic = sol.pc.initial_head(seed, "critic", 1)
    actor, critic = extended_head(sol, old_actor), extended_head(sol, old_critic)
    initial_hashes = {"rnn": sol.array_hashes(initial), "actor": sol.array_hashes(actor),
                      "critic": sol.array_hashes(critic)}
    feature_cache, complete, initial_checks = {}, {}, {}
    for encoding in ENCODINGS:
        config = standard[encoding]
        window = config.window_length
        if window not in feature_cache:
            feature_cache[window] = sol.legacy.encode_layout(
                seed, sol.pc.PHASE, arrays["encoder_cues"], arrays["encoder_actions"],
                cue_length=window, pair_length=window)
        table = feature_cache[window][0][encoding]
        if fixture:
            initial_checks[encoding] = initial_equivalence(sol, kernel_path, kernels, arrays, table,
                                                           initial, old_actor, old_critic, actor, critic)
        paired_results = {}
        for condition in CONDITIONS:
            arm = f"{encoding}__{condition}"
            result = run_fit(sol, root, encoding, condition, config, arrays, table, kernel_path,
                             supervised, initial, actor, critic, checkpoints, fixture)
            sol.require(result["arm"] == arm and result["encoder"] == encoding and
                        result["config"] == config.to_params(), "Wrong configuration")
            sol.require(result["initial_weight_hashes"] == initial_hashes and
                        not result["frozen_recurrent"], "Wrong initial parameters or recurrent mode")
            sol.require(result["warmup"] == checkpoints[0] and result["episodes"] == checkpoints[-1] and
                        result["checkpoints"] == list(checkpoints), "Wrong budget")
            table_hash = sol.transfer.sha_array(table)
            sol.require(result["evaluation_receipt"]["array_hashes"]["feature_table"] == table_hash,
                        "Wrong lookup")
            sol.require(sol.array_hashes(arrays) == data_hashes, "Shared data changed")
            paired_results[condition] = result
            complete[arm] = {"encoding": encoding, "condition": condition, "window_length": window,
                             "feature_table_sha256": table_hash,
                             "result_sha256": sol.file_sha(root / arm / "result.json"),
                             "timing_checks_sha256": sol.file_sha(root / arm / "timing_checks.json")}
        delayed, current = (paired_results[name] for name in CONDITIONS)
        warmup = str(checkpoints[0])
        sol.require(delayed["checkpoint_weight_hashes"][warmup] == current["checkpoint_weight_hashes"][warmup] and
                    delayed["scores"][warmup] == current["scores"][warmup] and
                    delayed["training"]["warmup"] == current["training"]["warmup"],
                    "Information arms differ before first policy update")
        for field in (*sol.pc.TAPE_FIELDS, "probe_totals"):
            key = f"checkpoint_{warmup}_{field}"
            sol.require(delayed["evaluation_receipt"]["array_hashes"][key] ==
                        current["evaluation_receipt"]["array_hashes"][key], "Warm-up tapes differ")
    sol.require(set(complete) == set(ARMS), "Incomplete timing comparison")
    sol.write_json(root / "finished.json", {"task": task, "seed": seed, "arms": list(complete),
                                            "arm_checks": complete, "shared_initial_weight_hashes": initial_hashes,
                                            "archived_head_hashes": {"actor": sol.array_hashes(old_actor),
                                                                     "critic": sol.array_hashes(old_critic)},
                                            "initial_zero_suffix": True,
                                            "paired_warmup_identical": True,
                                            "initial_equivalence_checks": initial_checks,
                                            "encoder_checks": {str(w): entry[2] for w, entry in feature_cache.items()},
                                            "wall_seconds": time.monotonic() - began,
                                            "pid": os.getpid()})
    return {"task": task, "seed": seed, "fits": len(complete), "wall_seconds": time.monotonic() - began}


def source_identity(sol):
    return {"source_manifest": sol.source_manifest(),
            "timing_sha256": sol.file_sha(ROOT / "timing.py"),
            "timing_kernel_sha256": sol.file_sha(ROOT / "timing_kernel.cpp"),
            "protocol_sha256": sol.file_sha(ROOT / "protocol.md")}


def prepare_kernels(sol, out):
    sol.prepare_kernels(out)
    source = ROOT / "timing_kernel.cpp"
    shutil.copyfile(source, out / source.name)
    compiler = os.environ.get("CXX", "g++")
    command = [compiler, "-std=c++17", "-O3", "-march=native", "-fopenmp-simd", "-shared", "-fPIC",
               source.name, "-o", "timing_kernel.so"]
    subprocess.run(command, cwd=out, check=True)
    sol.write_json(out / "timing_build.json", {"command": command,
                                               "source_sha256": sol.file_sha(out / source.name),
                                               "library_sha256": sol.file_sha(out / "timing_kernel.so")})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fixture", "production"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--sol-source", type=Path, default=ROOT.parent / "sol")
    parser.add_argument("--confirm-production")
    args = parser.parse_args()
    source = args.sol_source.resolve()
    sol = load_harness(source)
    fixture = args.mode == "fixture"
    sol.require(1 <= args.workers <= 10, "Worker limit is ten")
    sol.require(not fixture or args.workers == 1, "Fixture is single-process")
    sol.require(fixture or args.confirm_production == PROTOCOL, "Production must be explicitly released")
    sol.require(not fixture or args.confirm_production is None, "Fixture refuses production release")
    identity = source_identity(sol)
    standard = sol.selections()
    roots = FIXTURE_ROOTS if fixture else PRODUCTION_ROOTS
    checkpoints = sol.FIXTURE_CHECKPOINTS if fixture else sol.PRODUCTION_CHECKPOINTS
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sol.write_json(out / "manifest.json", {"protocol": PROTOCOL, "mode": args.mode, **identity,
                                           "roots": roots, "workers": args.workers,
                                           "total_fits": len(roots) * len(ARMS), "arms": ARMS,
                                           "checkpoints": checkpoints, "head_input": INPUT,
                                           "selected_configs": {name: standard[name].to_params() for name in ENCODINGS},
                                           "created_utc": datetime.now(timezone.utc).isoformat(),
                                           "environment": sol.tc.environment_fields([sys.executable, *sys.argv]),
                                           "pid": os.getpid()})
    kernels = prepare_kernels(sol, out / "kernels")
    completed = []
    if args.workers == 1:
        for task, seed in roots:
            completed.append(run_root(task, seed, out, kernels, fixture, source))
            print(json.dumps(completed[-1]), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(run_root, task, seed, out, kernels, fixture, source): (task, seed)
                       for task, seed in roots}
            try:
                for future in as_completed(futures):
                    completed.append(future.result())
                    print(json.dumps(completed[-1]), flush=True)
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise
    sol.require(source_identity(sol) == identity, "Source or protocol changed during run")
    sol.require(len(completed) == len(roots) and all(record["fits"] == len(ARMS) for record in completed) and
                {(record["task"], record["seed"]) for record in completed} == set(roots), "Incomplete study")
    sol.write_json(out / "finished.json", {"completed": completed, **identity,
                                          "finished_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
