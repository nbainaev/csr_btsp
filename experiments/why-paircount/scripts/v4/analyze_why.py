"""Analysis of protocol why-paircount-v1 (amendments A1 to A7): why pair counts does not
reach the goal faster than cue counts.

Outcome analysed: trip length (mean capped moves of the 198 evaluation trips, failures
counted as 100). Prediction accuracy is recorded but not analysed (A7).

Reads the Part W records written by ``launch_window.py`` (through the unchanged
``tuned_study.py run-trial`` entry point) and, if given, the Part R2 table written by
``navigation_references.py``. Writes

  cells.csv       one row per layout, encoding and window: mean steps, success, timeouts,
                  accuracy, negative log-likelihood, discounted return (final checkpoint),
                  the same at every checkpoint, and the navigation references of the layout,
  contrasts.csv  paired within layout, marginal 95 % Student intervals (the deployed
                  ``student_interval``), no multiplicity adjustment,
  curves.csv      learning curves (E6): mean and 95 % interval over layouts of the trip
                  length at every checkpoint, every encoding, windows 5 and 25,
  norms.csv       A4 (iii): projected column norms per layout and window,
  summary.json    descriptive means, check 6.3, record checks, E1 reading.

Estimands (differences per layout, left minus right, trip length in moves):
  E1    pair_count(w25) - cue_count(w25). The only confirmatory test.
  E2    (pair - cue at w25) - (pair - cue at w5), counts and presence.
  E3    pair_count(w25) - cue_count(w5).
  E5    pair_count minus each pair-indexed control, at each window.
  A4i   encoding at window w minus the same encoding at window 5, w in {3, 9, 15, 25}.
  A4ii  (pair_count - control at w) - (pair_count - control at w5).
  E6    pair_count minus cue_count at each checkpoint, at windows 5 and 25.
Secondary outcomes per cell: success, timeouts, discounted return (recorded, no contrasts).

Record checks: budget and settings equal the protocol values; the metrics in
``layout_<seed>.json`` equal the values in ``result.json`` (A1 a); timeouts equal
``episodes - hits`` and are recounted from the saved trip tapes; the deployed
``readback_run`` reproduces trip length, success, discounted return and collisions.
Check 6.3 (A5): the seven window-5 cells (112 records) against the archived default
records; exact equality is expected on the same host.

Usage:
  analyze_why.py --code-root <deployed tree> --window-root <Part W output root>
                 --out-dir <new directory> [--archived-eval <previous eval directory>]
                 [--navigation <navigation_references.csv>] [--fixture]
                 [--episodes 5000 --warmup 200 --checkpoints 200,500,1000,2500,5000]
"""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ENCODINGS = ("cue_count", "cue_presence", "pair_count", "pair_presence",
             "shuffled_pair_count", "bernoulli_half", "gaussian_norm_matched")
CUE_INDEXED = ("cue_count", "cue_presence")
WINDOWS = (3, 5, 9, 15, 25)
OTHER_WINDOWS = (3, 9, 15, 25)
CURVE_WINDOWS = (5, 25)
SEEDS = tuple(range(9910, 9926))
FIXTURE_SEEDS = (9900,)
CONTROLS = ("shuffled_pair_count", "bernoulli_half", "gaussian_norm_matched")
NAVIGATION = ("T0", "S0", "T1", "S1", "T2", "S2", "T3", "S3", "Tinf", "Sinf")
TOLERANCE_MOVES, TOLERANCE_POINTS = 0.2, 1.0
STEPS, SUCCESS = "mean_steps", "success"


def write_csv(path, rows):
    fields = list(rows[0])
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with Path(path).open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean_or_none(values):
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if present else None


def interval(ts, differences):
    """Marginal 95 % Student interval of the paired differences (deployed function)."""
    values = [float(value) for value in differences]
    if len(values) < 2:
        return {"n": len(values), "mean": values[0] if values else None, "sd": None,
                "ci_low": None, "ci_high": None, "ci_halfwidth": None, "t_critical": None,
                "min": values[0] if values else None, "max": values[0] if values else None}
    result = ts.student_interval(values)
    result["sd"] = float(np.std(values, ddof=1))
    result["min"], result["max"] = min(values), max(values)
    return result


def load_cells(ts, window_root, seeds, episodes, warmup, checkpoints, manifest_sha, mode):
    """Per-layout rows with every record check; problems are collected, not hidden."""
    cells, problems = [], []
    destinations = np.ascontiguousarray(ts.env_grid()[0], dtype=np.uint8)
    horizon, goal, trips = ts.pc.HORIZON, ts.pc.GOAL, ts.pc.EVALUATIONS
    for encoding in ENCODINGS:
        for window in WINDOWS:
            for seed in seeds:
                folder = window_root / encoding / f"w{window:02d}" / f"layout_{seed}"
                paths = {"layout": folder / f"layout_{seed}.json", "result": folder / "result.json",
                         "tape": folder / f"tapes_{seed}.npz"}
                missing = sorted(name for name, path in paths.items() if not path.exists())
                tag = {"encoding": encoding, "window": window, "seed": seed}
                if missing:
                    problems.append({**tag, "kind": "missing files", "detail": missing})
                    continue
                record = json.loads(paths["layout"].read_text())
                result = json.loads(paths["result"].read_text())
                expected = ts.tc.TunedConfig().to_params()
                expected["window_length"] = window
                final = record["scores"][str(checkpoints[-1])]
                control, prediction = final["control"], final["prediction"]
                metrics = result["layouts"][str(seed)]
                consistent = (
                    record["mode"] == mode and record["encoding"] == encoding and
                    record["seed"] == seed and record["config"] == expected and
                    record["episodes"] == episodes and record["warmup"] == warmup and
                    record["checkpoints"] == checkpoints and record["manifest_sha"] == manifest_sha and
                    list(record["scores"]) == [str(step) for step in checkpoints] and
                    result["state"] == "COMPLETE" and result["mode"] == mode and
                    result["encoding"] == encoding and result["episodes"] == episodes and
                    result["warmup"] == warmup and result["checkpoints"] == checkpoints and
                    set(result["layouts"]) == {str(seed)} and
                    all(metrics[key] == control[key] for key in
                        ("mean_steps", "success", "discounted_return", "mean_collisions")) and
                    metrics["accuracy"] == prediction["accuracy"] and metrics["nll"] == prediction["nll"] and
                    prediction["transitions"] == 48 * horizon and control["episodes"] == trips and
                    all(np.isfinite(value) for value in (
                        control["mean_steps"], control["success"], prediction["accuracy"],
                        prediction["nll"], control["discounted_return"])))
                if not consistent:
                    problems.append({**tag, "kind": "inconsistent or nonfinite record"})
                with np.load(paths["tape"], allow_pickle=False) as archive:
                    steps = archive[f"{encoding}__final_steps"].astype(np.int64)
                    hits = archive[f"{encoding}__final_hits"]
                    starts = archive["evaluation_starts"]
                    tape_timeouts = int(np.count_nonzero((steps == horizon) & ~hits))
                    tape_ok = bool(len(starts) == trips and not (starts == goal).any() and
                                   int(hits.sum()) == control["hits"] and
                                   float(steps.mean()) == control["mean_steps"] and
                                   tape_timeouts == control["episodes"] - control["hits"])
                if not tape_ok:
                    problems.append({**tag, "kind": "tape recount disagrees with the record"})
                try:
                    readback_pass = bool(ts.readback_run(paths["layout"], destinations)["pass"])
                except (ValueError, AssertionError, OSError, KeyError):
                    readback_pass = False
                if not readback_pass:
                    problems.append({**tag, "kind": "deployed readback failed"})
                row = {"layout_seed": seed, "encoding": encoding, "window": window,
                       "timeouts": control["episodes"] - control["hits"], "tape_timeouts": tape_timeouts,
                       "hits": control["hits"], "mean_collisions": control["mean_collisions"],
                       "record_consistent": bool(consistent),
                       "tape_recount_ok": tape_ok, "readback_pass": readback_pass, "mode": mode,
                       "cpu_seconds": sum(record["cpu_seconds"].values()) +
                       record.get("prep_wall_seconds", 0.0),
                       "wall_seconds": record["wall_seconds"] + record.get("prep_wall_seconds", 0.0)}
                for step in checkpoints:                       # every checkpoint, suffixed
                    score = record["scores"][str(step)]
                    row[f"mean_steps_{step}"] = score["control"]["mean_steps"]
                    row[f"success_{step}"] = score["control"]["success"]
                    row[f"timeouts_{step}"] = score["control"]["episodes"] - score["control"]["hits"]
                    row[f"discounted_return_{step}"] = score["control"]["discounted_return"]
                    row[f"accuracy_pct_{step}"] = 100.0 * score["prediction"]["accuracy"]
                    row[f"nll_{step}"] = score["prediction"]["nll"]
                final_step = checkpoints[-1]                   # the final checkpoint, plain names
                row["mean_steps"] = row[f"mean_steps_{final_step}"]
                row["success"] = row[f"success_{final_step}"]
                row["timeouts"] = row[f"timeouts_{final_step}"]
                row["discounted_return"] = row[f"discounted_return_{final_step}"]
                row["accuracy_pct"] = row[f"accuracy_pct_{final_step}"]
                row["nll"] = row[f"nll_{final_step}"]
                row["hits"] = final["control"]["hits"]
                cells.append(row)
    return cells, problems


def projected_norms(ts, seeds, episodes):
    """Amendment A4 (iii): projected column norms of every table, per layout and window.

    The tables are rebuilt by the deployed ``encode_layout`` from the same encoder paths
    and seed; ``run-trial`` does not store them. The encoder hashes are kept so the
    rebuild can be compared with any other rebuild.
    """
    legacy, pc = ts.legacy, ts.pc
    rows, hashes = [], {}
    for seed in seeds:
        arrays = pc.data_for(seed, episodes)
        for window in WINDOWS:
            tables, _, checks = legacy.encode_layout(
                seed, pc.PHASE, arrays["encoder_cues"], arrays["encoder_actions"],
                cue_length=window, pair_length=window)
            hashes[f"{seed}/w{window:02d}"] = {
                name: checks[name] for name in ("projector_sha256", "cue_count_sha256",
                                                "pair_count_sha256")}
            for encoding in ENCODINGS:
                projected = tables[encoding][..., :legacy.WIDTH]
                if encoding in CUE_INDEXED:
                    if not all(np.array_equal(projected[:, 0], projected[:, action])
                               for action in range(1, projected.shape[1])):
                        raise ValueError(f"Cue-indexed table {encoding} differs across actions")
                    vectors, tokens = projected[:, 0], "10 cue tokens"
                else:
                    vectors, tokens = projected.reshape(-1, legacy.WIDTH), "40 pair tokens"
                norms = np.linalg.norm(vectors, axis=1)
                rows.append({"layout_seed": seed, "window": window, "encoding": encoding,
                             "tokens": tokens, "token_count": len(vectors),
                             "norm_min": float(norms.min()), "norm_median": float(np.median(norms)),
                             "norm_max": float(norms.max()), "norm_mean": float(norms.mean())})
    return rows, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code-root", required=True, type=Path)
    parser.add_argument("--window-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--archived-eval", type=Path, default=None)
    parser.add_argument("--navigation", type=Path, default=None)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--checkpoints", default="200,500,1000,2500,5000")
    args = parser.parse_args()
    code_root = args.code_root.resolve()
    sys.path.insert(0, str(code_root))
    import tuned_study as ts                      # the deployed entry point, unchanged
    manifest_sha = ts.verify_manifest(code_root)
    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        raise SystemExit(f"Refusing to reuse existing directory {out_dir}")
    started, cpu_started = time.time(), time.process_time()
    mode = "smoke" if args.fixture else "scientific"
    seeds = list(FIXTURE_SEEDS if args.fixture else SEEDS)
    checkpoints = ts.parse_ints(args.checkpoints)
    if args.fixture:
        if not any("fixture" in part for part in out_dir.parts):
            raise SystemExit("Fixture analysis output must live under a fixture* path")
    else:
        ts.require_protocol_budget(args.episodes, args.warmup, checkpoints)
    navigation = {}
    if args.navigation is not None:
        with args.navigation.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                navigation[int(row["seed"])] = {name: float(row[name]) for name in NAVIGATION}
    cells, problems = load_cells(ts, args.window_root, seeds, args.episodes, args.warmup,
                                 checkpoints, manifest_sha, mode)
    if len(cells) != len(ENCODINGS) * len(WINDOWS) * len(seeds):
        problems.append({"kind": "incomplete matrix", "rows": len(cells)})
    value = {(row["encoding"], row["window"], row["layout_seed"]): row for row in cells}
    for row in cells:
        for name in NAVIGATION:
            row[name] = navigation.get(row["layout_seed"], {}).get(name)
    steps = "mean_steps"

    def cell(encoding, window, outcome):
        def read(seed):
            if (encoding, window, seed) in value:
                return value[(encoding, window, seed)][outcome]
            return None
        return read

    def minus(first, second):
        return lambda seed: (None if first(seed) is None or second(seed) is None
                             else first(seed) - second(seed))

    def paired(left, right):
        differences = []
        for seed in seeds:
            first, second = left(seed), right(seed)
            if first is None or second is None:
                return None
            differences.append(first - second)
        return differences

    rows = []
    empty = {"n": 0, "mean": None, "sd": None, "ci_low": None, "ci_high": None, "ci_halfwidth": None,
             "t_critical": None, "min": None, "max": None}

    def add(estimand, outcome, contrast, differences, window_a=None, window_b=None,
            checkpoint=None, reading=None, confirmatory=False):
        result = interval(ts, differences) if differences is not None else dict(empty)
        rows.append({"estimand": estimand, "outcome": outcome, "contrast": contrast,
                     "window_a": window_a, "window_b": window_b, "checkpoint": checkpoint, **result,
                     "reading": reading(result) if reading else None, "confirmatory": confirmatory})

    def e1_reading(result):
        if result["ci_high"] is None:
            return None
        if result["ci_high"] < 0:
            return "interval entirely below 0: pair counts is faster with 25 observations"
        if result["ci_low"] > 0:
            return "interval entirely above 0: the cost persists at window 25"
        return "interval contains 0: no difference detected; both limits are reported"

    add("E1", steps, "pair_count(w25) - cue_count(w25)",
        paired(cell("pair_count", 25, steps), cell("cue_count", 25, steps)), 25, None,
        reading=e1_reading, confirmatory=True)
    for pair, cue in (("pair_count", "cue_count"), ("pair_presence", "cue_presence")):
        add("E2", steps, f"({pair}(w25) - {cue}(w25)) - ({pair}(w5) - {cue}(w5))",
            paired(minus(cell(pair, 25, steps), cell(cue, 25, steps)),
                   minus(cell(pair, 5, steps), cell(cue, 5, steps))), 25, 5)
    add("E3", steps, "pair_count(w25) - cue_count(w5)",
        paired(cell("pair_count", 25, steps), cell("cue_count", 5, steps)), 25, 5)
    for window in WINDOWS:
        for control in CONTROLS:
            add("E5", steps, f"pair_count(w{window}) - {control}(w{window})",
                paired(cell("pair_count", window, steps), cell(control, window, steps)), window, None)
    for encoding in ENCODINGS:
        for window in OTHER_WINDOWS:
            add("A4i", steps, f"{encoding}(w{window}) - {encoding}(w5)",
                paired(cell(encoding, window, steps), cell(encoding, 5, steps)), window, 5)
    for control in CONTROLS:
        for window in OTHER_WINDOWS:
            add("A4ii", steps, f"(pair_count - {control})(w{window}) - (pair_count - {control})(w5)",
                paired(minus(cell("pair_count", window, steps), cell(control, window, steps)),
                       minus(cell("pair_count", 5, steps), cell(control, 5, steps))), window, 5)
    for window in CURVE_WINDOWS:
        for step in checkpoints:
            add("E6", steps, f"pair_count(w{window}) - cue_count(w{window})",
                paired(cell("pair_count", window, f"mean_steps_{step}"),
                       cell("cue_count", window, f"mean_steps_{step}")), window, None, checkpoint=step)

    descriptive = []
    for encoding in ENCODINGS:
        for window in WINDOWS:
            group = [value[(encoding, window, seed)] for seed in seeds if (encoding, window, seed) in value]
            if not group:
                continue
            entry = {"encoding": encoding, "window": window, "n": len(group)}
            for outcome in (steps, SUCCESS, "accuracy_pct", "nll", "timeouts", "discounted_return",
                            "mean_collisions"):
                entry[outcome] = float(np.mean([item[outcome] for item in group]))
            entry["mean_steps_sd"] = (float(np.std([item[steps] for item in group], ddof=1))
                                      if len(group) > 1 else None)
            descriptive.append(entry)

    curves = []
    for encoding in ENCODINGS:
        for window in CURVE_WINDOWS:
            for step in checkpoints:
                values_ = [cell(encoding, window, f"mean_steps_{step}")(seed) for seed in seeds]
                values_ = [item for item in values_ if item is not None]
                if not values_:
                    continue
                spread = interval(ts, values_)
                curves.append({"encoding": encoding, "window": window, "checkpoint": step,
                               "mean_steps": spread["mean"], "ci_low": spread["ci_low"],
                               "ci_high": spread["ci_high"], "sd": spread["sd"], "n": spread["n"],
                               "mean_steps_min": spread["min"], "mean_steps_max": spread["max"],
                               **{name: mean_or_none([cell(encoding, window, f"{name}_{step}")(seed)
                                                      for seed in seeds])
                                  for name in ("success", "timeouts")}})

    check_63 = {"status": "not applicable in fixture mode" if args.fixture else "not run",
                "records_expected": len(ENCODINGS) * len(seeds)}
    if args.archived_eval is not None and not args.fixture:
        per_encoding, above, largest_moves, largest_points = {}, [], 0.0, 0.0
        equal_count, compared_all = 0, 0
        for encoding in ENCODINGS:
            moves, points, compared, equal = [], [], 0, 0
            for seed in seeds:
                if (encoding, 5, seed) not in value:
                    continue
                path = args.archived_eval / encoding / "default" / f"layout_{seed}" / "result.json"
                if not path.exists():
                    problems.append({"encoding": encoding, "seed": seed, "kind": "archived record missing"})
                    continue
                old_record = json.loads(path.read_text())
                old = old_record["layouts"][str(seed)]
                params = json.loads((path.parent / "params.json").read_text())["params"]
                if (old_record["state"] != "COMPLETE" or
                        params != ts.tc.TunedConfig().to_params()):
                    problems.append({"encoding": encoding, "seed": seed,
                                     "kind": "archived record is not the default setting"})
                mine = value[(encoding, 5, seed)]
                moves.append(abs(mine[steps] - old["mean_steps"]))
                points.append(abs(mine["accuracy_pct"] - 100.0 * old["accuracy"]))
                same = (repr(mine[steps]) == repr(old["mean_steps"]) and
                        repr(mine["accuracy_pct"]) == repr(100.0 * old["accuracy"]))
                equal += int(same)
                compared += 1
            per_encoding[encoding] = {
                "layouts_compared": compared, "records_exactly_equal": equal,
                "max_abs_diff_mean_steps": max(moves) if moves else None,
                "max_abs_diff_accuracy_points": max(points) if points else None,
                "above_tolerance": bool(moves and (max(moves) > TOLERANCE_MOVES or
                                                   max(points) > TOLERANCE_POINTS))}
            if moves:
                largest_moves = max(largest_moves, max(moves))
                largest_points = max(largest_points, max(points))
                equal_count += equal
                compared_all += compared
            if per_encoding[encoding]["above_tolerance"]:
                above.append(encoding)
        check_63.update({
            "status": "done", "tolerance_moves": TOLERANCE_MOVES, "tolerance_points": TOLERANCE_POINTS,
            "records_compared": compared_all, "records_exactly_equal": equal_count,
            "largest_abs_diff_mean_steps": largest_moves if compared_all else None,
            "largest_abs_diff_accuracy_points": largest_points if compared_all else None,
            "encodings_above_tolerance": above, "per_encoding": per_encoding,
            "note": "seven window-5 cells against the archived default records on the same layouts; "
                    "a reproduction check of the runs, not an analysis of accuracy; exact equality "
                    "means identical float representations of both values"})

    norms, encoder_hashes = projected_norms(ts, seeds, args.episodes)
    out_dir.mkdir(parents=True)
    write_csv(out_dir / "cells.csv", cells)
    write_csv(out_dir / "contrasts.csv", rows)
    write_csv(out_dir / "curves.csv", curves)
    write_csv(out_dir / "norms.csv", norms)
    navigation_summary = None
    if navigation:
        navigation_summary = {name: float(np.mean([navigation[seed][name] for seed in seeds
                                                   if seed in navigation])) for name in NAVIGATION}
    summary = {
        "protocol": "why-paircount-v1 (amendments A1 to A7)", "mode": mode, "manifest_sha": manifest_sha,
        "python": platform.python_version(), "numpy": np.__version__,
        "seeds": seeds, "n_layouts": len(seeds), "encodings": list(ENCODINGS), "windows": list(WINDOWS),
        "episodes": args.episodes, "warmup": args.warmup, "checkpoints": checkpoints,
        "outcome": "trip length: mean capped moves of 198 evaluation trips, failures count as 100",
        "interval": "marginal 95% Student interval of paired within-layout differences, "
                    "t(0.975, n-1), no multiplicity adjustment; E1 is the only confirmatory test",
        "cells": len(cells), "cells_expected": len(ENCODINGS) * len(WINDOWS) * len(seeds),
        "problems": problems,
        "navigation_reference_means": navigation_summary,
        "navigation_per_layout": {str(seed): navigation[seed] for seed in seeds if seed in navigation},
        "descriptive": descriptive, "estimands": rows,
        "E1_primary": next((row for row in rows if row["estimand"] == "E1"), None),
        "check_6_3": check_63,
        "norms": {"rows": len(norms), "rule": "projected column norm (first 64 values of a table "
                  "row) over the ten cue tokens or the forty pair tokens; tables rebuilt by the "
                  "deployed encode_layout from the same encoder paths", "encoder_hashes": encoder_hashes},
        "compute": {"cpu_seconds_sum": float(sum(row["cpu_seconds"] for row in cells)),
                    "wall_seconds_sum": float(sum(row["wall_seconds"] for row in cells)),
                    "analysis_cpu_seconds": time.process_time() - cpu_started,
                    "analysis_wall_seconds": time.time() - started},
    }
    with (out_dir / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({"cells": len(cells), "problems": len(problems), "contrasts": len(rows),
                      "curves": len(curves), "E1": summary["E1_primary"],
                      "check_6_3": check_63["status"]}), flush=True)


if __name__ == "__main__":
    main()
