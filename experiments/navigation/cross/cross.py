#!/usr/bin/env python3
"""Fully cross four encodings and four previously selected settings on new roots."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
PROTOCOL = "CSR-CROSS-20270101-v1"
ENCODINGS = ("cue_count", "cue_presence", "pair_count", "pair_presence")
ARMS = tuple((f"{encoding}__{setting}", encoding, setting)
             for setting in ENCODINGS for encoding in ENCODINGS)
FIXTURE_ROOTS = (("grid", 68001), ("graph", 68002))
PRODUCTION_ROOTS = tuple(("grid", seed) for seed in range(68100, 68116)) + tuple(
    ("graph", seed) for seed in range(68200, 68216))


def load_harness(source):
    """Use the preceding immutable study without changing its working directory."""
    source = source.resolve()
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    import study as sol
    sol.require(Path(sol.__file__).resolve() == source / "study.py", "Unexpected harness import")
    return sol


def run_root(task, seed, out, kernels, fixture, sol_source):
    sol = load_harness(sol_source)
    sol.source_manifest()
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
    acting = sol.pc.ActingKernel(kernels / "prototype_control.so")
    supervised = sol.transfer.Kernel(kernels / "transfer_kernel.so")
    initial = sol.legacy.initialize(seed, sol.pc.PHASE)
    actor = sol.pc.initial_head(seed, "actor", 4)
    critic = sol.pc.initial_head(seed, "critic", 1)
    initial_hashes = {"rnn": sol.array_hashes(initial), "actor": sol.array_hashes(actor),
                      "critic": sol.array_hashes(critic)}
    feature_cache = {}
    complete = {}
    for arm, encoding, setting in ARMS:
        config = standard[setting]
        window = config.window_length
        if window not in feature_cache:
            feature_cache[window] = sol.legacy.encode_layout(
                seed, sol.pc.PHASE, arrays["encoder_cues"], arrays["encoder_actions"],
                cue_length=window, pair_length=window)
        tables, _, _ = feature_cache[window]
        table = tables[encoding]
        table_hash = sol.transfer.sha_array(table)
        result = sol.run_fit(arm, encoding, config, arrays, table, root, acting, supervised,
                             initial, actor, critic, checkpoints, False)
        sol.require(result["arm"] == arm and result["encoder"] == encoding and
                    result["config"] == config.to_params(), f"Incorrect configuration for {arm}")
        sol.require(result["initial_weight_hashes"] == initial_hashes and
                    not result["frozen_recurrent"], f"Incorrect initialization or mode for {arm}")
        sol.require(result["warmup"] == checkpoints[0] and result["episodes"] == checkpoints[-1] and
                    result["checkpoints"] == list(checkpoints), f"Incorrect budget for {arm}")
        sol.require(result["evaluation_receipt"]["array_hashes"]["feature_table"] == table_hash,
                    f"Feature table changed for {arm}")
        sol.require(sol.array_hashes(arrays) == data_hashes, f"Shared data changed after {arm}")
        complete[arm] = {"encoding": encoding, "settings_source": setting, "window_length": window,
                         "feature_table_sha256": table_hash,
                         "result_sha256": sol.file_sha(root / arm / "result.json")}
    encoder_checks = {str(window): entry[2] for window, entry in feature_cache.items()}
    sol.require(len({checks["projector_sha256"] for checks in encoder_checks.values()}) == 1,
                "Projection changed between window lengths")
    sol.require(set(complete) == {arm for arm, _, _ in ARMS}, "Incomplete crossing")
    sol.require({path.name for path in root.iterdir() if path.is_dir()} == set(complete),
                "Unexpected arm directory")
    sol.write_json(root / "finished.json", {"task": task, "seed": seed,
                                            "arms": list(complete), "arm_checks": complete,
                                            "shared_initial_weight_hashes": initial_hashes,
                                            "encoder_checks": encoder_checks,
                                            "shared_data_unchanged": True,
                                            "wall_seconds": time.monotonic() - began,
                                            "pid": os.getpid()})
    return {"task": task, "seed": seed, "fits": len(complete),
            "wall_seconds": time.monotonic() - began}


def source_identity(sol):
    return {"source_manifest": sol.source_manifest(),
            "cross_sha256": sol.file_sha(ROOT / "cross.py"),
            "protocol_sha256": sol.file_sha(ROOT / "protocol.md")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fixture", "production"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--sol-source", type=Path, default=ROOT.parent / "sol")
    parser.add_argument("--confirm-production")
    args = parser.parse_args()
    sol_source = args.sol_source.resolve()
    sol = load_harness(sol_source)
    fixture = args.mode == "fixture"
    sol.require(1 <= args.workers <= 12, "Worker limit is 12")
    sol.require(not fixture or args.workers == 1, "Fixture is single-process")
    sol.require(fixture or args.confirm_production == PROTOCOL, "Production must be explicitly released")
    sol.require(not fixture or args.confirm_production is None, "Fixture refuses production release")
    identity = source_identity(sol)
    standard = sol.selections()
    roots = FIXTURE_ROOTS if fixture else PRODUCTION_ROOTS
    checkpoints = sol.FIXTURE_CHECKPOINTS if fixture else sol.PRODUCTION_CHECKPOINTS
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sol.write_json(out / "manifest.json", {"protocol": PROTOCOL, "mode": args.mode,
                                           **identity, "roots": roots,
                                           "workers": args.workers, "total_fits": len(roots) * len(ARMS),
                                           "checkpoints": checkpoints,
                                           "selected_configs": {name: standard[name].to_params() for name in ENCODINGS},
                                           "arms": {arm: {"encoding": encoding, "settings_source": setting}
                                                    for arm, encoding, setting in ARMS},
                                           "created_utc": datetime.now(timezone.utc).isoformat(),
                                           "environment": sol.tc.environment_fields([sys.executable, *sys.argv]),
                                           "pid": os.getpid()})
    kernels = sol.prepare_kernels(out / "kernels")
    completed = []
    if args.workers == 1:
        for task, seed in roots:
            completed.append(run_root(task, seed, out, kernels, fixture, sol_source))
            print(json.dumps(completed[-1]), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(run_root, task, seed, out, kernels, fixture, sol_source): (task, seed)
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
    sol.require({(record["task"], record["seed"]) for record in completed} == set(roots) and
                len(completed) == len(roots) and all(record["fits"] == len(ARMS) for record in completed),
                "Incomplete run")
    sol.write_json(out / "finished.json", {"completed": completed, **identity,
                                          "finished_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
