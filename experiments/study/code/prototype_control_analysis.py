#!/usr/bin/env python3
"""Aggregate paired roots and the separate training curve for prototype control."""
import argparse
import csv
from pathlib import Path
import platform
import sys

import numpy as np

import prototype_control as study
from transfer_assay import dump, require, sha_file


T_CRITICAL_16 = 2.131449545559323
METRICS = (
    "mean_capped_steps", "success_pp", "discounted_return", "next_cue_accuracy_pp", "next_cue_nll",
    "training_mean_capped_steps",
)
TRAINING_FIELDS = (
    "mean_steps", "success", "discounted_return", "mean_collisions", "transitions",
)


def paired(values, infer):
    series = np.asarray(values, dtype=float)
    require(series.ndim == 1 and np.isfinite(series).all(), "Invalid paired root vector")
    if infer:
        require(len(series) == 16, "Intervals require all 16 independent roots")
    average = float(series.mean())
    radius = None if not infer else float(T_CRITICAL_16 * series.std(ddof=1) / np.sqrt(len(series)))
    return {"values": series.tolist(), "mean": average,
            "ci95": None if radius is None else [average - radius, average + radius]}


def contrasts(by_arm):
    def joint(encoder):
        return by_arm[f"{encoder}__joint"]

    def effect(encoder):
        return joint(encoder) - by_arm[f"{encoder}__frozen"]

    presence = joint("pair_presence") - joint("cue_presence")
    counts = joint("pair_count") - joint("cue_count")
    estimates = {
        "pair_minus_cue_joint_average": (presence + counts) / 2,
        "pair_presence_minus_cue_presence_joint": presence,
        "pair_count_minus_cue_count_joint": counts,
    }
    for reference in ("shuffled_pair_count", "bernoulli_half", "gaussian_norm_matched", "pair_presence"):
        estimates[f"pair_count_minus_{reference}_joint"] = joint("pair_count") - joint(reference)
    for encoder in study.FROZEN_ENCODERS:
        estimates[f"{encoder}_joint_minus_frozen"] = effect(encoder)
    for reference in ("cue_count", "shuffled_pair_count"):
        estimates[f"pair_count_minus_{reference}_joint_minus_frozen"] = effect("pair_count") - effect(reference)
    return estimates


def metric_values(ledger, checkpoint):
    evaluation = ledger["checkpoints"][str(checkpoint)]
    return dict(zip(METRICS, (
        evaluation["control"]["mean_steps"], 100 * evaluation["control"]["success"],
        evaluation["control"]["discounted_return"], 100 * evaluation["prediction"]["accuracy"],
        evaluation["prediction"]["nll"], ledger["training"]["policy_learning"]["mean_steps"],
    )))


def check_contrast_signs():
    data = {"pair_presence__joint": 12, "cue_presence__joint": 4,
            "pair_count__joint": 11, "cue_count__joint": 5,
            "shuffled_pair_count__joint": 7, "bernoulli_half__joint": 15, "gaussian_norm_matched__joint": 4,
            "cue_count__frozen": 2, "pair_count__frozen": 6, "shuffled_pair_count__frozen": 8,
            "gaussian_norm_matched__frozen": 5}
    output = contrasts(data)
    require(output["pair_minus_cue_joint_average"] == 7 and
            output["pair_count_minus_cue_count_joint_minus_frozen"] == 2 and
            output["pair_count_minus_shuffled_pair_count_joint_minus_frozen"] == 6 and
            output["pair_count_minus_bernoulli_half_joint"] == -4, "Invalid contrast sign")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerows(rows)


def run(roots, out):
    check_contrast_signs()
    inputs = []
    for path in roots:
        ledger, manifest = study.report(path, emit=False)
        inputs.append((ledger["seed"], path, ledger, manifest))
    inputs.sort(key=lambda result: result[0])
    seeds = [item[0] for item in inputs]
    design = inputs[0][2]["design"]
    require(design in ("smoke", "full"), "Analysis requires all arms")
    expected = list(study.DESIGNS[design][0])
    require(seeds == expected and all(item[2]["design"] == design for item in inputs),
            "Use each independently seeded root exactly once")
    require(all(item[3]["source_hashes"] == inputs[0][3]["source_hashes"] for item in inputs),
            "Run source snapshots differ")
    infer = design == "full"
    checkpoints = inputs[0][2]["checkpoints"]
    final = checkpoints[-1]
    require(all(item[2]["checkpoints"] == checkpoints for item in inputs), "Run checkpoints differ")

    roots_csv = [["seed", "arm", "checkpoint", *METRICS]]
    curves_csv = [["seed", "arm", "first_episode", "last_episode", "warmup_episodes", *TRAINING_FIELDS]]
    for seed, _, ledger, _ in inputs:
        for arm, scores in ledger["arms"].items():
            for checkpoint in checkpoints:
                roots_csv.append([seed, arm, checkpoint, *metric_values(scores, checkpoint).values()])
            for row in scores["training"]["bins"]:
                curves_csv.append([seed, arm, *(row[field] for field in ("first_episode", "last_episode",
                                   "warmup_episodes", *TRAINING_FIELDS))])
    values_by_seed = [{arm: metric_values(scores, final) for arm, scores in ledger["arms"].items()}
                      for _, _, ledger, _ in inputs]
    means = {arm: {metric: paired([row[arm][metric] for row in values_by_seed], infer)
                   for metric in METRICS} for arm in study.ARMS}
    effects = {}
    for metric in METRICS:
        rows = [contrasts({arm: datapoint[metric] for arm, datapoint in root.items()})
                for root in values_by_seed]
        effects[metric] = {key: paired([row[key] for row in rows], infer) for key in rows[0]}
    effects_csv = [["endpoint", "contrast", "mean", "ci95_low", "ci95_high", *map(str, seeds)]]
    for metric, estimates in effects.items():
        for key, series in estimates.items():
            effects_csv.append([metric, key, series["mean"], *(series["ci95"] or ["", ""]), *series["values"]])

    out.mkdir(parents=True)
    write_csv(out / "root_checkpoints.csv", roots_csv)
    write_csv(out / "training_curve.csv", curves_csv)
    write_csv(out / "contrasts.csv", effects_csv)
    dump(out / "summary.json", {
        "version": study.VERSION, "design": design, "seeds": seeds,
        "checkpoints": checkpoints, "final_checkpoint": final,
        "endpoint": "mean_capped_steps", "focal_contrast": "pair_minus_cue_joint_average",
        "focal_positive_direction": "action-indexed lookup took more steps",
        "confidence_intervals": "marginal two-sided 95% Student intervals over paired roots" if infer else None,
        "arm_means": means, "contrasts": effects,
        "uniform": {metric: paired([item[2]["uniform"][metric] for item in inputs], infer)
                    for metric in TRAINING_FIELDS},
        "training": {arm: {metric: paired([item[2]["arms"][arm]["training"][metric] for item in inputs], infer)
                           for metric in ("supervised_transitions",)} for arm in study.ARMS},
    })
    dump(out / "manifest.partial.json", {
        "version": study.VERSION, "design": design, "seeds": seeds,
        "source_hashes": inputs[0][3]["source_hashes"], "invocation": [sys.executable, *sys.argv],
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "input_manifest_sha256": {str(seed): sha_file(path / "manifest.json") for seed, path, _, _ in inputs},
        "artifacts": {name: sha_file(out / name) for name in
                      ("root_checkpoints.csv", "training_curve.csv", "contrasts.csv", "summary.json")},
    })
    (out / "manifest.partial.json").rename(out / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    run(opts.runs, opts.out)


if __name__ == "__main__":
    main()
