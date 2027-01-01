#!/bin/sh
# Regenerate only the display files from the archived plotting inputs.
set -eu
cd "$(dirname "$0")"
mkdir -p results/build
for script in tables comparisons typeset maps; do
    python3 -B "artwork/source/$script.py"
done
for figure in Fig1 Fig2 Fig3 Fig4 Fig5 Fig6 FigS1 FigS2 FigS3 FigS4; do
    log="results/build/$figure.console"
    if ! pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode \
            -output-directory=results/build "artwork/source/$figure.tex" > "$log"; then
        tail -n 25 "$log" >&2
        exit 1
    fi
    if grep -E 'Warning|Overfull|Underfull|^!|Missing character' "results/build/$figure.log"; then
        exit 1
    fi
    printf '%s\n' "figures/results/build/$figure.pdf"
done
