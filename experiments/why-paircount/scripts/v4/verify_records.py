"""Post-run record verification for protocol why-paircount-v1.

Reads Part W records only. No training, no accuracy analysis.

  1. Integrity of every record: manifest hash, the ten settings (archived defaults with the
     cell's window), the full budget, the checkpoint list, COMPLETE state, finite metrics,
     accuracy an integer multiple of 1/4800 at every checkpoint, final weight hashes present.
  2. Check 6.3 (amendment A5): the seven window-5 cells (112 records) against the archived
     default records of Experiment 4 on the same layouts. Exact string equality is expected
     for the serialized settings, scores, training summary, update ledger, final weight
     hashes and per-layout result metrics. Every difference is listed.
  3. Determinism: bernoulli_half does not depend on the window (its table is an independent
     draw of fixed shape), so its five cells per layout repeat one computation. The five
     records are compared field by field and their saved trip tapes array by array; the
     spread of the trip length across the five repeats states the same-platform
     repeatability.

Usage:
  verify_records.py --code-root <deployed tree> --window-root <Part W output root>
                    --archived-eval <previous study eval directory> --out-dir <new directory>
"""
import argparse
import csv
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

ENCODINGS = ("cue_count", "cue_presence", "pair_count", "pair_presence",
             "shuffled_pair_count", "bernoulli_half", "gaussian_norm_matched")
WINDOWS = (3, 5, 9, 15, 25)
SEEDS = tuple(range(9910, 9926))
PROTOCOL_BUDGET = (5000, 200, [200, 500, 1000, 2500, 5000])
TRANSCRIPTIONS = 48 * 100
CHECK_63_FIELDS = ("mode", "seed", "encoding", "config", "warmup", "checkpoints", "episodes",
                   "scores", "training", "updates", "leftover_policy_episodes",
                   "final_weight_hashes", "manifest_sha")
REPEAT_FIELDS = ("mode", "seed", "encoding", "warmup", "checkpoints", "episodes", "scores",
                 "training", "updates", "leftover_policy_episodes", "final_weight_hashes",
                 "manifest_sha")
TAPE_FIELDS = ("actions", "steps", "hits", "returns", "collisions")


def write_csv(path, rows, fields):
    with Path(path).open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def leaf_differences(mine, archived, path="", limit=400):
    """Every leaf where two JSON values differ; values are kept as their text."""
    if len(path) > 200:
        return []
    if isinstance(mine, dict) and isinstance(archived, dict):
        rows = []
        for key in sorted(set(mine) | set(archived), key=str):
            if key not in mine or key not in archived:
                rows.append((f"{path}/{key}", "<absent>" if key not in mine else mine[key],
                             "<absent>" if key not in archived else archived[key]))
            else:
                rows.extend(leaf_differences(mine[key], archived[key], f"{path}/{key}", limit))
        return rows[:limit]
    if isinstance(mine, list) and isinstance(archived, list):
        if len(mine) != len(archived):
            return [(f"{path}/length", len(mine), len(archived))]
        rows = []
        for index, (first, second) in enumerate(zip(mine, archived)):
            rows.extend(leaf_differences(first, second, f"{path}/{index}", limit))
        return rows[:limit]
    if mine == archived and repr(mine) == repr(archived):
        return []
    return [(path, mine, archived)]


def text(value):
    return repr(value)[:80]


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code-root", required=True, type=Path)
    parser.add_argument("--window-root", required=True, type=Path)
    parser.add_argument("--archived-eval", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    code_root = args.code_root.resolve()
    sys.path.insert(0, str(code_root))
    import tuned_study as ts                      # the deployed entry point, unchanged
    manifest_sha = ts.verify_manifest(code_root)
    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        raise SystemExit(f"Refusing to reuse existing directory {out_dir}")
    root, archived_root = args.window_root.resolve(), args.archived_eval.resolve()
    defaults = ts.tc.TunedConfig().to_params()
    records, integrity = {}, []
    for encoding in ENCODINGS:
        for window in WINDOWS:
            for seed in SEEDS:
                folder = root / encoding / f"w{window:02d}" / f"layout_{seed}"
                layout_path = folder / f"layout_{seed}.json"
                tag = {"encoding": encoding, "window": window, "layout_seed": seed}
                if not layout_path.exists() or not (folder / "result.json").exists():
                    integrity.append({**tag, "ok": False, "problem": "missing record"})
                    continue
                record, result = load(layout_path), load(folder / "result.json")
                records[(encoding, window, seed)] = (record, result, folder)
                expected = dict(defaults, window_length=window)
                problems = []
                if record["manifest_sha"] != manifest_sha or result.get("manifest_sha") != manifest_sha:
                    problems.append("manifest hash")
                if record["config"] != expected:
                    problems.append("settings")
                if (record["episodes"], record["warmup"], record["checkpoints"]) != PROTOCOL_BUDGET:
                    problems.append("budget")
                if list(record["scores"]) != [str(step) for step in PROTOCOL_BUDGET[2]]:
                    problems.append("checkpoint list")
                if (record["mode"], result.get("state"), result.get("mode")) != \
                        ("scientific", "COMPLETE", "scientific"):
                    problems.append("mode or state")
                final = record["scores"]["5000"]
                metrics = result["layouts"][str(seed)]
                if not (metrics["mean_steps"] == final["control"]["mean_steps"] and
                        metrics["accuracy"] == final["prediction"]["accuracy"]):
                    problems.append("result file disagrees with the record")
                if set(record["final_weight_hashes"]) != {"rnn", "actor", "critic"}:
                    problems.append("final weight hashes")
                for step, score in record["scores"].items():
                    hits = score["prediction"]["accuracy"] * TRANSCRIPTIONS
                    if abs(hits - round(hits)) > 1e-6:
                        problems.append(f"accuracy x {TRANSCRIPTIONS} not an integer at {step}")
                    if not all(math.isfinite(value) for value in (
                            score["control"]["mean_steps"], score["control"]["success"],
                            score["control"]["discounted_return"], score["prediction"]["nll"])):
                        problems.append(f"nonfinite value at {step}")
                integrity.append({**tag, "ok": not problems, "problem": "; ".join(sorted(set(problems)))})

    # ---- check 6.3: seven window-5 cells against the archived default records -----------
    check_rows, differences = [], []
    for encoding in ENCODINGS:
        for seed in SEEDS:
            mine = records.get((encoding, 5, seed))
            old_path = archived_root / encoding / "default" / f"layout_{seed}" / f"layout_{seed}.json"
            row = {"encoding": encoding, "layout_seed": seed, "compared": False,
                   "exactly_equal": None, "differing_fields": None}
            if mine is None or not old_path.exists():
                row["differing_fields"] = "record missing on one side"
                check_rows.append(row)
                continue
            record, result, folder = mine
            old, old_result = load(old_path), load(old_path.parent / "result.json")
            differing = [field for field in CHECK_63_FIELDS
                         if json.dumps(record[field], sort_keys=True) != json.dumps(old[field], sort_keys=True)]
            if json.dumps(result["layouts"][str(seed)], sort_keys=True) != \
                    json.dumps(old_result["layouts"][str(seed)], sort_keys=True):
                differing.append("result/layouts")
            if json.loads((old_path.parent / "params.json").read_text())["params"] != defaults:
                differing.append("archived params are not the defaults")
            for field in differing:
                if field == "result/layouts":
                    pairs = [(f"result/layouts/{key}", result["layouts"][str(seed)][key],
                              old_result["layouts"][str(seed)][key])
                             for key in sorted(set(result["layouts"][str(seed)]) |
                                               set(old_result["layouts"][str(seed)]))]
                elif field in record and field in old:
                    pairs = leaf_differences(record[field], old[field], field)
                else:
                    pairs = [(field, "<unavailable>", "<unavailable>")]
                for path_, first, second in pairs:
                    differences.append({"encoding": encoding, "layout_seed": seed, "field": path_,
                                        "window_run": text(first), "archived_default": text(second)})
            row.update({"compared": True, "exactly_equal": not differing,
                        "differing_fields": ";".join(differing) or None})
            check_rows.append(row)
    per_encoding = {}
    for encoding in ENCODINGS:
        rows = [row for row in check_rows if row["encoding"] == encoding]
        per_encoding[encoding] = {
            "records_compared": sum(1 for row in rows if row["compared"]),
            "records_exactly_equal": sum(1 for row in rows if row["exactly_equal"]),
            "records_with_differences": sum(1 for row in rows if row["compared"] and
                                            not row["exactly_equal"])}

    # ---- determinism of bernoulli_half: five cells per layout repeat one computation ----
    repeat_rows, all_identical, spreads = [], 0, []
    for seed in SEEDS:
        group = {window: records.get(("bernoulli_half", window, seed)) for window in WINDOWS}
        row = {"layout_seed": seed, "records_present": sum(item is not None for item in group.values())}
        if row["records_present"] == len(WINDOWS):
            base = group[5][0]
            differing = sorted({f"{field}@w{window}" for window in WINDOWS for field in REPEAT_FIELDS
                                if json.dumps(group[window][0][field], sort_keys=True) !=
                                json.dumps(base[field], sort_keys=True)})
            tapes = {}
            for window in WINDOWS:
                with np.load(group[window][2] / f"tapes_{seed}.npz", allow_pickle=False) as archive:
                    tapes[window] = {name: archive[f"bernoulli_half__final_{name}"] for name in TAPE_FIELDS}
                    tapes[window]["evaluation_starts"] = archive["evaluation_starts"]
            tape_equal = all(np.array_equal(tapes[5][name], tapes[window][name])
                             for window in WINDOWS for name in tapes[5])
            steps = {window: group[window][0]["scores"]["5000"]["control"]["mean_steps"] for window in WINDOWS}
            curve_spread = max(
                max(group[a][0]["scores"][str(step)]["control"]["mean_steps"] for a in WINDOWS) -
                min(group[a][0]["scores"][str(step)]["control"]["mean_steps"] for a in WINDOWS)
                for step in PROTOCOL_BUDGET[2])
            row.update({"all_recorded_scores_identical": not differing,
                        "differing_fields": ";".join(differing) or None,
                        "tapes_identical": bool(tape_equal),
                        **{f"mean_steps_w{window}": steps[window] for window in WINDOWS},
                        "spread_final_moves": max(steps.values()) - min(steps.values()),
                        "max_spread_any_checkpoint_moves": curve_spread})
            spreads.append((max(steps.values()) - min(steps.values()), curve_spread))
            all_identical += int(not differing and tape_equal)
        repeat_rows.append(row)

    out_dir.mkdir(parents=True)
    write_csv(out_dir / "record_integrity.csv", integrity,
              ["encoding", "window", "layout_seed", "ok", "problem"])
    write_csv(out_dir / "check_63.csv", check_rows,
              ["encoding", "layout_seed", "compared", "exactly_equal", "differing_fields"])
    fields_63 = ["encoding", "layout_seed", "field", "window_run", "archived_default"]
    write_csv(out_dir / "check_63_differences.csv", differences or [dict.fromkeys(fields_63)], fields_63)
    write_csv(out_dir / "determinism.csv", repeat_rows,
              ["layout_seed", "records_present", "all_recorded_scores_identical", "differing_fields",
               "tapes_identical", *[f"mean_steps_w{window}" for window in WINDOWS],
               "spread_final_moves", "max_spread_any_checkpoint_moves"])
    report = {
        "protocol": "why-paircount-v1 post-run record verification", "manifest_sha": manifest_sha,
        "python": platform.python_version(), "numpy": np.__version__,
        "records_expected": len(ENCODINGS) * len(WINDOWS) * len(SEEDS),
        "records_found": len(records),
        "records_with_integrity_problems": [row for row in integrity if not row["ok"]],
        "check_6_3": {"fields_compared": list(CHECK_63_FIELDS) + ["result/layouts", "archived params"],
                      "records_compared": sum(1 for row in check_rows if row["compared"]),
                      "records_exactly_equal": sum(1 for row in check_rows if row["exactly_equal"]),
                      "leaf_differences_listed": len(differences), "per_encoding": per_encoding,
                      "all_exactly_equal": bool(all(row["exactly_equal"] for row in check_rows))},
        "determinism_bernoulli_half": {
            "layouts_with_five_records": sum(1 for row in repeat_rows if row["records_present"] == 5),
            "layouts_identical_in_every_recorded_score_and_tape": all_identical,
            "max_spread_final_moves": max((item[0] for item in spreads), default=None),
            "max_spread_any_checkpoint_moves": max((item[1] for item in spreads), default=None),
            "layouts_not_identical": [row for row in repeat_rows if row["records_present"] == 5 and
                                      not (row["all_recorded_scores_identical"] and row["tapes_identical"])]},
    }
    with (out_dir / "record_checks.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({"records_found": len(records),
                      "integrity_problems": len(report["records_with_integrity_problems"]),
                      "check_6_3": report["check_6_3"],
                      "determinism": report["determinism_bernoulli_half"]}), flush=True)


if __name__ == "__main__":
    main()
