#!/usr/bin/env python3
"""Render the manuscript's LaTeX tables from a verified assay report JSON."""

import argparse
import json
from pathlib import Path


LAYOUTS = ("shuffled", "banded")
LENGTHS = (3, 5, 10, 20)
GAMMAS = (0.8, 0.9)


def table(caption, label, columns, header, rows):
    body = "\n".join(" & ".join(row) + r" \\" for row in rows)
    return "\n".join([
        r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}",
        rf"\label{{{label}}}", rf"\begin{{tabular}}{{{columns}}}", r"\toprule",
        " & ".join(header) + r" \\", r"\midrule", body, r"\bottomrule",
        r"\end{tabular}", r"\end{table}",
    ])


def number(value, digits=3):
    rounded = round(value, digits) + 0.0
    return f"${rounded:.{digits}f}$"


def render(report):
    if report["design"] != "full":
        raise ValueError("Manuscript tables require full evaluation artifacts")
    primary = {item["layout"]: item for item in report["primary"]}
    sensitivity = {(item["layout"], item["L"], item["gamma"]): item
                   for item in report["sensitivity"]}
    diagnostics = {item["layout"]: item for item in report["diagnostics"]}

    methods = ("binary", "count", "population_count", "identity", "marginal", "directed")
    names = ("Binary Gram", "Count Gram", "Population count Gram", "Current-cue identity",
             "Stationary marginal estimate", "Directed lag estimate")
    rows = [(name, *(number(sensitivity[layout, 5, 0.8][f"mean_error_{method}"])
                      for layout in LAYOUTS)) for method, name in zip(methods, names, strict=True)]
    rows.append(("Count minus binary", *(
        f"${primary[layout]['mean_count_minus_binary']:.3f}$ "
        f"$[{primary[layout]['ci95_low']:.4f}, {primary[layout]['ci95_high']:.4f}]$"
        for layout in LAYOUTS
    )))
    yield table(
        r"Mean absolute Frobenius error at $L=5$ and $\gamma=0.8$. The paired "
        r"difference has a 95\% interval across 16 replicates per layout.",
        "tab:primary", "lrr", ("Estimator or contrast", "Shuffled", "Banded"), rows,
    )

    yield table(
        r"Mean count-minus-binary Frobenius error across all planned window and "
        r"discount combinations. Negative values favor counts. Each discount defines a fixed target.",
        "tab:sensitivity", "lrrrr",
        ("Window length", r"Shuffled, $.8$", r"Shuffled, $.9$", r"Banded, $.8$", r"Banded, $.9$"),
        [(f"${length}$", *(number(sensitivity[layout, length, gamma]["mean_count_minus_binary"])
                           for layout in LAYOUTS for gamma in GAMMAS)) for length in LENGTHS],
    )

    measures = (
        ("Same cue across one step", "stationary_same_symbol"),
        ("Windows with a repeated cue", "repeat_fraction_L5"),
        ("History length 0 (bits)", "entropy_bits_h0"),
        ("History length 1 (bits)", "entropy_bits_h1"),
        ("History length 3 (bits)", "entropy_bits_h3"),
    )
    yield table(
        r"Mean cue repetition and exact Bayes next-cue loss across replicates. "
        r"Repeat fractions use $L=5$. The current cue and action are available at all history lengths.",
        "tab:history", "lrr", ("Measure", "Shuffled", "Banded"),
        [(name, *(number(diagnostics[layout][f"mean_{key}"]) for layout in LAYOUTS))
         for name, key in measures],
    )


def render_grid_supplement(report):
    columns = ("error_binary", "error_count", "error_population_count",
               "error_identity", "error_marginal", "error_directed")
    for layout in LAYOUTS:
        rows = [
            (str(item["L"]), str(item["gamma"]), *(number(item[f"mean_{name}"]) for name in columns))
            for item in report["sensitivity"] if item["layout"] == layout
        ]
        yield table(
            f"{layout.capitalize()} grid. Mean absolute Frobenius errors for every control and fixed design cell.",
            f"tab:grid-all-{layout}", "rrrrrrrr",
            (r"$L$", r"$\gamma$", "Binary", "Count", "Pop. count", "Identity", "Marginal", "Directed"), rows,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--grid-supplement", action="store_true")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    renderer = render_grid_supplement if args.grid_supplement else render
    print("\n\n".join(renderer(report)))


if __name__ == "__main__":
    main()
