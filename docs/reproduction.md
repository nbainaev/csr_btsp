# Reproducing the study

## Choose a starting point

* **Inspect the values in the paper.** Open the [figure index](../figures/README.md) for the numerical inputs to each display. The CSVs contain the estimates used to draw the curves.
* **Trace a particular comparison.** [Extract the study archives](../data/README.md). Each ZIP contains a README, a checksum manifest and its own directory structure. The commands below assume the default extraction under `data/records/`.
* **Refit the models.** Use the exact source directories in the extracted ZIPs and the fixture commands in their READMEs before full runs. Keep regenerated outputs separate from the archived comparisons. Some original command logs use placeholders for paths and compute hosts.

The [source manifest](../SOURCES.sha256) covers the copies of the experiment sources, protocols, selected records and plotting inputs tracked in Git. For each file in `experiments/<archive>/` the remainder of its path is its path in `<archive>.zip`. Bulk records, SQLite histories and saved arrays are in the [release](https://github.com/nbainaev/csr_btsp/releases/tag/v1.0.0). The window study uses the identical 22-file code snapshot from the tuning archive. The Git tree stores that shared snapshot in [tuning/code](../experiments/tuning/code/).

## Cohorts and comparisons

| Comparison | Layout seeds | Evidence in the extracted archives |
| --- | --- | --- |
| Shuffled and row-wise observations | 4100–4115 | `study/aliasing/runs/grid/tables.json` |
| Fixed-window maps | 9710–9725 | `study/data/geometry.csv` |
| Recurrent prediction and forecast transfer | 9810–9825, source–target pairs | `study/data/transfer.csv` |
| Original navigation and matched histories | 9910–9925 | `study/data/root_checkpoints.csv` and `study/history/full/results.json` |
| Training settings | 59310–59317 for development, 9910–9925 and 59410–59425 for evaluation | `tuning/tune/` and `tuning/analyze/estimands.csv` |
| Window length | 9910–9925 | `why-paircount/analysis_v1/contrasts.csv` |
| Selected settings and navigation transfer | 67100–67115 grids, 67200–67215 graphs | `navigation/analysis/` |
| Crossed settings | 68100–68115 grids, 68200–68215 graphs | `navigation/cross/production-check/` |
| Current versus delayed observations | 69100–69115 grids, 69200–69215 graphs | `navigation/timing/production-check/` |

The independent unit is a layout, or a source–target pair for transfer. Keep the samples separate. The original navigation layouts recur in the history analysis, one tuning evaluation split and the window study. The same-seed repeats check sensitivity to the computing environment. The independent navigation studies use fresh layouts for each design.

For the later navigation comparisons, examine the named left and right arms, episode and metric in the CSV. The trip-length metric counts timeouts as 100 moves. A negative pair-count minus comparator difference means that the agent counting pairs made fewer moves. Accuracy is measured on separate probe walks. The tables distinguish proportions from percentage points. The recurrent transfer intervention moves the recurrent matrix alone and resets the policy and value networks.

## Software used for the records

| Stage | Recorded environment |
| --- | --- |
| Original simulation and history analysis | Python 3.13, NumPy 2.3.5, C++17 for training |
| Search and window study | Python 3.13, NumPy 2.3.5, Optuna 4.9.0 for the searches, C++17 |
| Independent navigation cohorts | Python 3.12.3, NumPy 2.5.5, GCC 13.3.0 with C++17 for refits |
| Figure and table rendering | Python standard library and pdfLaTeX, see [figure guide](../figures/README.md) |

Use separate environments when matching historical versions. The archived runs set one numerical thread per worker. Compilers, native instruction sets and library versions can change fitted trajectories. Compare regenerated estimates to the corresponding archived fit and keep repeat fits separate.

## Verify the recorded outcomes

The following commands are for an extraction containing the indicated archives. They read saved records. For the original history checks, use the original environment.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
(
    cd data/records/study
    python3 -B history/readback.py history/full
)
```

For the independent navigation cohorts use the navigation environment. The verification script reconstructs evaluation trips from recorded actions and checks scores, paired contrasts and decisions. The prediction checks use archived totals per walk.

```sh
(cd data/records/navigation && bash verify-data.sh)
```

The tuning archive includes the full search histories. Each of eight configurations had 60 completed trials. The root README in that archive gives the corrected readback path and documents protocol amendments. To regenerate its estimates in a fresh directory, use

```sh
(
    cd data/records/tuning
    python3 -B code/tuned_study.py --code-root code analyze --eval-dir eval --out check-analyze
    python3 -B code/tuned_study.py --code-root code readback --paths "eval/*/*/*/layout_*.json" --out check-readback
)
```

For a window-length replay, keep both `tuning/` and `why-paircount/`. The window archive explains how to pass the earlier evaluation directory to its verification and analysis scripts. For matched-history refits, `checkpoints.zip` supplies the saved files under `study/checkpoints/saved/`. The later navigation studies retain hashes and source code for refitting, with no full trained-policy dump.

## Provenance

The ZIPs keep the original analysis plans, protocol amendments and control conditions. Archived text may refer to a previous manuscript title or an earlier figure number. The variable-length construction is an analytical result. The fixed-window simulations used the lengths in their protocols. The proposed picture experiment has no participant data.
