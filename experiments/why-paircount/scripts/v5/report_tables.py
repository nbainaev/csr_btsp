"""Render the report tables of protocol why-paircount-v1 at two decimals from the
full-precision analysis files. Formatting only: no statistic is computed here except the
two-decimal rounding (once) of values already in the files.

Usage: report_tables.py --analysis <analysis dir> --navigation <navigation_references.csv>
                         --verification <record_checks.json> [--out <new file>]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ENCODINGS = ("cue_count", "cue_presence", "pair_count", "pair_presence",
             "shuffled_pair_count", "bernoulli_half", "gaussian_norm_matched")
WINDOWS = (3, 5, 9, 15, 25)


def f2(value):
    return "%.2f" % float(value)


def interval(row):
    return "%s [%s, %s]" % (f2(row["mean"]), f2(row["ci_low"]), f2(row["ci_high"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--navigation", required=True, type=Path)
    parser.add_argument("--verification", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    summary = json.loads((args.analysis / "summary.json").read_text())
    with (args.analysis / "contrasts.csv").open(newline="") as file:
        contrasts = list(csv.DictReader(file))
    with (args.analysis / "curves.csv").open(newline="") as file:
        curves = list(csv.DictReader(file))
    with (args.analysis / "norms.csv").open(newline="") as file:
        norms = list(csv.DictReader(file))
    with args.navigation.open(newline="") as file:
        navigation = list(csv.DictReader(file))
    verification = json.loads(args.verification.read_text())
    lines = []

    def emit(text=""):
        lines.append(text)

    descriptive = {(row["encoding"], row["window"]): row for row in summary["descriptive"]}
    emit("## Table 1. Mean trip length in moves (198 evaluation trips, failures count as 100), "
         "mean over the 16 layouts")
    emit("| Encoding | " + " | ".join(f"w{window}" for window in WINDOWS) + " |")
    emit("|---|" + "---|" * len(WINDOWS))
    for encoding in ENCODINGS:
        emit(f"| {encoding} | " + " | ".join(f2(descriptive[(encoding, window)]["mean_steps"])
                                          for window in WINDOWS) + " |")
    emit()
    emit("## Table 1b. Secondary outcomes at windows 5 and 25: success in percent, timeouts of 198, "
         "discounted return")
    emit("| Encoding | success w5 | success w25 | timeouts w5 | timeouts w25 | return w5 | return w25 |")
    emit("|---|---|---|---|---|---|---|")
    for encoding in ENCODINGS:
        a, b = descriptive[(encoding, 5)], descriptive[(encoding, 25)]
        emit(f"| {encoding} | {f2(100 * a['success'])} | {f2(100 * b['success'])} | "
             f"{f2(a['timeouts'])} | {f2(b['timeouts'])} | {f2(a['discounted_return'])} | "
             f"{f2(b['discounted_return'])} |")
    emit()

    def table(title, selected):
        emit(title)
        emit("| Estimand | Contrast | Window | Checkpoint | Mean [95% interval] | Min | Max |")
        emit("|---|---|---|---|---|---|---|")
        for row in selected:
            emit(f"| {row['estimand']} | {row['contrast']} | {row['window_a']} | "
                 f"{row['checkpoint'] or ''} | {interval(row)} | {f2(row['min'])} | {f2(row['max'])} |")
        emit()

    order = {"E1": 0, "E2": 1, "E3": 2, "E6": 3, "E5": 4, "A4i": 5, "A4ii": 6}
    contrasts.sort(key=lambda row: (order[row["estimand"]], row["contrast"], int(row["window_a"] or 0),
                                    int(row["checkpoint"] or 0)))
    table("## Table 2. E1, E2, E3 (moves, paired within layout)", [
        row for row in contrasts if row["estimand"] in ("E1", "E2", "E3")])
    table("## Table 3. E6: pair counts minus cue counts at every checkpoint, windows 5 and 25 (moves)",
          [row for row in contrasts if row["estimand"] == "E6"])
    table("## Table 4. E5: pair counts minus each pair-indexed control at every window (moves)",
          [row for row in contrasts if row["estimand"] == "E5"])
    table("## Table 5. A4 (i): encoding at window w minus the same encoding at window 5 (moves)",
          [row for row in contrasts if row["estimand"] == "A4i"])
    table("## Table 6. A4 (ii): change from window 5 to w of each pair-counts-minus-control contrast (moves)",
          [row for row in contrasts if row["estimand"] == "A4ii"])

    emit("## Table 7. Learning curves at windows 5 and 25: mean trip length [95% interval over "
         "the 16 layouts] at each checkpoint (curves.csv)")
    emit("| Encoding | 200 | 500 | 1000 | 2500 | 5000 |")
    emit("|---|---|---|---|---|---|")
    for window in (5, 25):
        for encoding in ENCODINGS:
            rows = {int(row["checkpoint"]): row for row in curves
                    if int(row["window"]) == window and row["encoding"] == encoding}
            emit(f"| {encoding} w{window} | " + " | ".join(
                f"{f2(rows[step]['mean_steps'])} [{f2(rows[step]['ci_low'])}, {f2(rows[step]['ci_high'])}]"
                for step in (200, 500, 1000, 2500, 5000)) + " |")
    emit()

    emit("## Table 8. Projected column norms: mean over the 16 layouts of the per-layout minimum, "
         "median and maximum (norms.csv)")
    emit("| Encoding | " + " | ".join(f"w{window} min / median / max" for window in WINDOWS) + " |")
    emit("|---|" + "---|" * len(WINDOWS))
    for encoding in ENCODINGS:
        cells = []
        for window in WINDOWS:
            rows = [row for row in norms if row["encoding"] == encoding and int(row["window"]) == window]
            cells.append("%s / %s / %s" % (
                f2(np.mean([float(row["norm_min"]) for row in rows])),
                f2(np.mean([float(row["norm_median"]) for row in rows])),
                f2(np.mean([float(row["norm_max"]) for row in rows]))))
        emit(f"| {encoding} | " + " | ".join(cells) + " |")
    emit()

    names = ("T0", "T1", "T2", "T3", "Tinf")
    emit("## Table 9. Navigation references (navigation_references.csv): T_k mean capped moves and "
         "S_k share of trips reaching the goal, means over the 16 layouts")
    emit("| Quantity | k = 0 | k = 1 | k = 2 | k = 3 | k = inf |")
    emit("|---|---|---|---|---|---|")
    emit("| T_k moves | " + " | ".join(f2(np.mean([float(row[name]) for row in navigation])) for name in names) + " |")
    emit("| S_k percent | " + " | ".join(
        f2(100 * np.mean([float(row["S" + name[1:]]) for row in navigation])) for name in names) + " |")
    emit("| layouts with T_k above the next larger k | " +
         " | ".join(str(sum(1 for row in navigation if float(row[a]) > float(row[b]))) for a, b in
                   zip(names[:4], names[1:])) + " | n/a |")
    emit("| floor moves | " + f2(np.mean([float(row["floor_moves"]) for row in navigation])) +
         " | | | | |")
    emit()
    emit("## Table 10. T_k per layout (moves)")
    emit("| Layout | floor | T0 | T1 | T2 | T3 | Tinf | Sinf percent |")
    emit("|---|---|---|---|---|---|---|---|")
    for row in navigation:
        emit(f"| {row['seed']} | " + " | ".join(f2(row[name]) for name in ("floor_moves", *names)) +
             f" | {f2(100 * float(row['Sinf']))} |")
    emit()
    check = verification["check_6_3"]
    emit("## Verification facts")
    emit(json.dumps({
        "records_found": verification["records_found"],
        "integrity_problems": len(verification["records_with_integrity_problems"]),
        "check_6_3": {key: check[key] for key in ("records_compared", "records_exactly_equal",
                                                 "leaf_differences_listed", "all_exactly_equal")},
        "determinism": verification["determinism_bernoulli_half"],
        "analysis_problems": summary["problems"],
        "analysis_check_6_3": {key: summary["check_6_3"][key] for key in (
            "records_compared", "records_exactly_equal", "largest_abs_diff_mean_steps",
            "largest_abs_diff_accuracy_points", "encodings_above_tolerance")},
        "compute": summary["compute"],
    }, indent=1))
    text = "\n".join(lines) + "\n"
    if args.out is not None:
        with args.out.open("x", encoding="utf-8") as file:
            file.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
