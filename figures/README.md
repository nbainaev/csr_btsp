# Figure and table sources

Run `sh figures/build.sh` from the repository root. The script typesets the ten vector figures and the supplementary table fragments from the stored estimates. It uses Python 3.10+ with its standard library and pdfLaTeX with the TeX Gyre fonts, AMS packages, `fix-cm`, `xcolor` and `graphicx`. Output goes to `figures/results/build/`. The plotting scripts perform no model fitting.

For byte comparison with the submitted display files, run

```sh
(cd figures && sha256sum -c PDF_SHA256SUMS)
```

A change of typesetter or font version can alter PDF bytes. The [source checksums](../SOURCES.sha256) are independent of the TeX installation.

## Figure index

Paths in the last column are relative to the indicated extracted archive. The numbering here follows the accompanying manuscript, including the revised prediction and transfer panels.

| Figure | Local input or drawing | Archive and record |
| --- | --- | --- |
| 1 · Repeated observations | [Illustrative walk](artwork/source/Fig1.tex) | Constructed example |
| 2a–d · Map matrices | [maps.csv](artwork/source/maps.csv) | study · `aliasing/runs/grid/arrays.npz`, first shuffled layout, seed 4100 |
| 2e · Lag weights | [typeset.py](artwork/source/typeset.py) | Analytical weights for the five-step example |
| 2f,g · Prediction horizon | [occupancy.csv](artwork/source/occupancy.csv) | study · `records/geometry.json`, 16 independent layouts |
| 3 · Network timing | [Memory and decisions](artwork/source/Fig3.tex) | Diagram of the model |
| 4 · Learning curves | [transfer-curves.csv](artwork/source/transfer-curves.csv) | study · `records/transfer.json`, source grids |
| 5 · Common settings | [Means](artwork/source/crossed-means.csv) · [contrasts](artwork/source/crossed-contrasts.csv) | navigation · `cross/production-check/` |
| 6a · Forecast transfer | [transfer.csv](artwork/source/transfer.csv) | study · `records/transfer.json`, target grids |
| 6b,c · Navigation transfer | [selected-contrasts.csv](artwork/source/selected-contrasts.csv) | navigation · `analysis/contrasts.csv`, transfer rows |
| S1 · Sampling | [stride.csv](artwork/source/stride.csv) | study · `records/geometry.json` |
| S2 · Picture sequences | [Proposed test](artwork/source/FigS2.tex) | Model predictions for a proposed experiment |
| S3 · Navigation during training | [navigation.csv](artwork/source/navigation.csv) | study · `data/root_checkpoints.csv` and `records/control.json` |
| S4 · Source and target training | [Curves](artwork/source/transfer-curves.csv) · [transfer](artwork/source/transfer.csv) | study · `records/transfer.json` |

The [history table](artwork/source/history-contrasts.csv) comes from `study/history/full/results.json`. The [selected means](artwork/source/selected-means.csv) and [contrasts](artwork/source/selected-contrasts.csv) contain the reported estimates from `navigation/analysis/`. The [timing means](artwork/source/timing-means.csv) and [contrasts](artwork/source/timing-contrasts.csv) come from `navigation/timing/production-check/`. The [table script](artwork/source/tables.py) formats the estimates and intervals for display.

OpenAI Codex assisted with the drawing and plotting code. The scripts use the archived estimates and analytical expressions described above.
