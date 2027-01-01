#!/usr/bin/env python3
"""Aggregate paired roots of the long-training prototype reconstruction."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import prototype_transfer as study
from transfer_assay import dump, require, sha_file


METRICS = ("accuracy", "nll")
EFFECTS = ("D", "Dn", "D_minus_Dn", "learned_frozen")
REFERENCES = ("shuffled_pair_count", "bernoulli_half", "gaussian_norm_matched", "raw")
T_CRITICAL_16 = 2.131449545559323


def paired(values, infer):
    series = np.asarray(values, dtype=float)
    require(series.ndim == 1 and np.isfinite(series).all(), "Invalid paired root vector")
    if infer:
        require(len(series) == 16, "Paired inference requires all 16 independent roots")
    mean = float(series.mean())
    radius = None if not infer else float(T_CRITICAL_16 * series.std(ddof=1) / np.sqrt(len(series)))
    return {"values": series.tolist(), "mean": mean,
            "ci95": None if radius is None else [mean - radius, mean + radius],
            "direction": "positive" if mean > 0 else "negative" if mean < 0 else "zero"}


def transfer_effects(learned, frozen, norm_matched):
    d = learned - frozen
    dn = learned - norm_matched
    return {"D": d, "Dn": dn, "D_minus_Dn": d - dn, "learned_frozen": learned}


def factorial(original_small, original_large, unit_small, unit_large):
    original_scale = original_large - original_small
    unit_scale = unit_large - unit_small
    return {
        "large_minus_small_original_amplitude": original_scale,
        "large_minus_small_unit_amplitude": unit_scale,
        "unit_minus_original_small_sd": unit_small - original_small,
        "unit_minus_original_large_sd": unit_large - original_large,
        "unit_minus_original_difference_of_scale_effects": unit_scale - original_scale,
    }


def check_signs():
    e = transfer_effects(.70, .31, .54)
    np.testing.assert_allclose([e["D"], e["Dn"], e["D_minus_Dn"]], [.39, .16, .23], rtol=0, atol=1e-14)
    f = factorial(.10, .27, .45, .90)
    np.testing.assert_allclose(list(f.values()), [.17, .45, .35, .63, .28], rtol=0, atol=1e-14)


def effects_at(scores, step, metric, *, short_source=False):
    first = "learned_frozen_short" if short_source else "learned_frozen"
    matched = "norm_matched_random_frozen_short" if short_source else "norm_matched_random_frozen"

    def read(condition):
        return scores[condition]["checkpoints"][str(step)][metric]

    return transfer_effects(read(first), read("random_frozen"), read(matched))


def compute_root(record):
    short, final = record["checkpoints"][1], record["checkpoints"][-1]
    horizons = ((short, short), (final, short), (final, final))
    result = {}
    for metric in METRICS:
        key = lambda horizon: f"{horizon[0]}_{horizon[1]}"
        scale = 100 if metric == "accuracy" else 1
        effects = {key(horizon): {
            arm: effects_at(scores, horizon[1], metric, short_source=horizon[0] == short)
            for arm, scores in record["scores"].items()
        } for horizon in horizons}
        contrasts = {}
        for horizon in horizons:
            label = key(horizon)
            refs = REFERENCES if horizon == (final, final) else ("shuffled_pair_count",)
            for control in refs:
                contrasts[f"{label}:pair_count-minus-{control}"] = {
                    part: scale * (effects[label]["pair_count"][part] - effects[label][control][part])
                    for part in EFFECTS
                }
        durations = {}
        for left, right in ((horizons[1], horizons[0]), (horizons[2], horizons[1]), (horizons[2], horizons[0])):
            a, b = key(left), key(right)
            durations[f"{a}-minus-{b}"] = {
                arm: {part: scale * (effects[a][arm][part] - effects[b][arm][part]) for part in EFFECTS}
                for arm in study.ARMS
            }
            ckey = "pair_count-minus-shuffled_pair_count"
            durations[f"{a}-minus-{b}"][ckey] = {
                part: contrasts[f"{a}:{ckey}"][part] - contrasts[f"{b}:{ckey}"][part] for part in EFFECTS
            }
        cells = ("pair_count", "pair_count_large", "pair_count_unit", "pair_count_unit_large")
        by_cell = {part: {name: scale * val for name, val in factorial(
            *(effects[key(horizons[-1])][arm][part] for arm in cells)).items()} for part in EFFECTS}
        # D and Dn are differences; learned_frozen stays an absolute score.
        converted = {horizon: {arm: {part: val if part == "learned_frozen" else scale * val
                                     for part, val in outcome.items()} for arm, outcome in arms.items()}
                     for horizon, arms in effects.items()}
        result[metric] = {"effects": converted, "contrasts": contrasts, "durations": durations, "factorial": by_cell}
    return result


def aggregate_trees(trees, infer):
    first = trees[0]
    if isinstance(first, dict):
        require(all(set(tree) == set(first) for tree in trees), "Different metrics across evaluation roots")
        return {key: aggregate_trees([tree[key] for tree in trees], infer) for key in first}
    return paired(trees, infer)


def learning_curves(record):
    return {arm: {
        condition: {step: {metric: float(row[metric]) for metric in METRICS}
                    for step, row in data["checkpoints"].items()}
        for condition, data in by_condition.items()
    } for arm, by_condition in record["scores"].items()}


def terminal_ratios(record):
    ratios = {}
    for arm, conditions in record["scores"].items():
        ratios[arm] = {}
        for condition, fit in conditions.items():
            phase = "source" if condition == "source" else "target"
            denominator = record["baselines"][phase]["cue_only"]["accuracy"]
            require(np.isfinite(denominator) and denominator > 0, "Invalid cue-only comparison denominator")
            accuracy = next(reversed(fit["checkpoints"].values()))["accuracy"]
            ratios[arm][condition] = accuracy / denominator
    return ratios


def representation_geometry(records, infer):
    features = {}
    for phase in study.PHASES:
        features[phase] = {}
        for arm in study.ARMS:
            rows = [r["features"][phase][arm] for r in records]
            fields = {
                key: None if rows[0][key] is None else paired([row[key] for row in rows], infer)
                for key in ("pre_density", "post_density", "post_norm_mean")
            }
            fields["norm_by_token"] = [paired([row["post_norm_by_token"][i] for row in rows], infer)
                                      for i in range(study.PAIR_COUNT)]
            features[phase][arm] = fields
        raw_delta = np.array([r["features"][phase]["pair_count"]["post_norm_by_token"] for r in records]) - np.array(
            [r["features"][phase]["shuffled_pair_count"]["post_norm_by_token"] for r in records])
        features[phase]["pair_count_minus_shuffled_norm_by_token"] = [paired(list(row), infer) for row in raw_delta.T]
    return features


def intervals_inside_band(interval, band=1.0):
    return interval is not None and interval[0] >= -band and interval[1] <= band


def summary(records, design):
    infer = design == "full"
    analysis = aggregate_trees([compute_root(r) for r in records], infer)
    final = records[0]["checkpoints"][-1]
    stem = f"{final}_{final}:pair_count-minus-"
    terminal = analysis["accuracy"]["contrasts"]
    practical = {
        ref: intervals_inside_band(terminal[stem + ref]["Dn"]["ci95"]) and
             intervals_inside_band(terminal[stem + ref]["learned_frozen"]["ci95"])
        for ref in REFERENCES
    } if infer else None
    return {
        "version": study.VERSION, "design": design, "seeds": [r["seed"] for r in records],
        "checkpoints": records[0]["checkpoints"], "focal": [stem + "shuffled_pair_count", "Dn"],
        "accuracy_units": "fraction for absolute scores; percentage points for differences",
        "log_loss_units": "nats; lower absolute scores are better",
        "condition_curves": aggregate_trees([learning_curves(r) for r in records], infer),
        "first_order": aggregate_trees([r["baselines"] for r in records], infer),
        "terminal_ratio_to_cue_only": aggregate_trees([terminal_ratios(r) for r in records], infer),
        "features": representation_geometry(records, infer),
        "analysis": analysis, "within_one_point_for_both_dn_and_learned_frozen": practical,
    }


def write_csv(out, records):
    with (out / "metrics.csv").open("x", encoding="utf-8", newline="") as file:
        fields = ("seed", "arm", "condition", "checkpoint", "accuracy", "nll", "transitions")
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for record in records:
            for arm, conditions in record["scores"].items():
                for condition, fit in conditions.items():
                    for step, metrics in fit["checkpoints"].items():
                        writer.writerow({"seed": record["seed"], "arm": arm, "condition": condition,
                                         "checkpoint": step, **{key: metrics[key] for key in fields[-3:]}})


def analyze(paths, out):
    check_signs()
    # Discover only manifest identities before opening outcomes; refuse mixed
    # designs or incomplete evaluation root sets.
    declared = [json.loads((path / "manifest.json").read_text()) for path in paths]
    designs = {v["design"] for v in declared}
    require(len(designs) == 1 and designs <= {"smoke", "full"}, "Expected one complete smoke or evaluation design")
    design = designs.pop()
    sorted_inputs = sorted(zip(declared, paths, strict=True), key=lambda x: x[0]["seed"])
    require([m["seed"] for m, _ in sorted_inputs] == list(study.DESIGNS[design][0]),
            "Duplicate or incomplete transfer root set")
    records = [study.report(path, emit=False)[0] for _, path in sorted_inputs]
    result = summary(records, design)
    out.mkdir(parents=True)
    write_csv(out, records)
    dump(out / "summary.json", result)
    dump(out / "manifest.json", {"version": study.VERSION, "design": design,
                                "runner_sha256": sha_file(Path(__file__)),
                                "inputs": {str(m["seed"]): sha_file(path / "manifest.json") for m, path in sorted_inputs},
                                "outputs": {name: sha_file(out / name) for name in ("summary.json", "metrics.csv")}})
    require(json.loads((out / "summary.json").read_text()) == result, "Analysis summary readback differs")
    print(json.dumps({"design": design, "roots": len(records), "verified": True}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.runs, args.out)


if __name__ == "__main__":
    main()
