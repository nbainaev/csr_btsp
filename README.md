# Predictive mapping under partial observability

Research code and data for *A BTSP-inspired sequence model for predictive mapping under partial observability*.

An agent can encounter the same cue three times without returning to any place twice. We adapt the sequence memory of Yang et al. (2025) to this setting. Each record covers a short segment of a walk. A binary record keeps track of which cues occurred. A count record also retains repetitions. We compare the maps derived from these records, then use them in a recurrent predictor and a navigation agent.

[Data inventory and checksums](data/README.md) · [Reproduce the figures](figures/README.md) · [Find the original runs](docs/reproduction.md)

![Next-observation accuracy over five training checkpoints. With observation–action pairs, counts reached 65% after 500 training walks and 91% after 2,500.](docs/forecast.png)

**Next-observation prediction on 16 grids.** Each point is the mean accuracy on separate test walks. Whiskers show pointwise 95% intervals across grids. The two panels use the same indicator baseline. The horizontal axis excludes the separate exploration walks used to construct the tables. Window length also changes between panels. [Plotted values](figures/artwork/source/transfer-curves.csv) · [Drawing code](figures/artwork/source/comparisons.py). OpenAI Codex assisted with the plotting code.

## Start here

The [memory construction](experiments/study/code/prototype_transfer.py#L89) records observations or observation–action pairs. The [navigation experiment](experiments/navigation/sol/study.py) uses a recurrent predictor, actor and critic. The [timing intervention](experiments/navigation/timing/timing.py) gives the actor and critic access to the current observation before they select a move and estimate value.

| Study | Code and protocol | Results |
| --- | --- | --- |
| Observation maps and prediction horizons | [Window comparison](experiments/study/code/prototype_geometry.py) · [protocol](experiments/study/code/reviews/prototype-geometry-v1.md) | [Map errors](figures/artwork/source/occupancy.csv) |
| Prediction and transfer between layouts | [Training and transfer](experiments/study/code/prototype_transfer.py) · [protocol](experiments/study/code/reviews/prototype-transfer-v1.md) | [Learning curves](figures/artwork/source/transfer-curves.csv) |
| Navigation and matched route histories | [Original agents](experiments/study/code/prototype_control.py) · [history analysis](experiments/study/history/design.md) | [Matched approaches](figures/artwork/source/history-contrasts.csv) |
| Selection of training settings | [Optuna study](experiments/tuning/code/tuned_study.py) · [protocol](experiments/tuning/code/protocol-tuned-navigation-v1.anonymized.md) | [Held-out comparisons](experiments/tuning/analyze/estimands.csv) |
| Window length | [Five lengths](experiments/why-paircount/protocol/protocol-why-paircount-v1.md) | [Contrasts](experiments/why-paircount/analysis_v1/contrasts.csv) |
| New grids, action graphs and recurrent transfer | [Protocol](experiments/navigation/protocol-v1.md) · [clarification](experiments/navigation/prelaunch-amendment.md) | [Paired estimates](experiments/navigation/analysis/contrasts.csv) |
| Common training settings | [Crossed design](experiments/navigation/cross/protocol.md) | [Contrasts](figures/artwork/source/crossed-contrasts.csv) |
| Observation timing | [Current and delayed observations](experiments/navigation/timing/protocol.md) | [Contrasts](figures/artwork/source/timing-contrasts.csv) |

## Reproduce the displays

Run these commands from the repository root with Python 3.10 or later, a Unix shell and pdfLaTeX. The ten figures use the checked-in CSV files. No data download or training is needed.

```sh
sha256sum -c --quiet SOURCES.sha256
sh figures/build.sh
```

Open `figures/results/build/Fig4.pdf` for the plot above. [Figure inputs and software](figures/README.md) lists each display and its source.

## Work with the study records

The repository includes the numerical tables for the figures, study protocols, model implementations, analysis code and selected settings. The five larger archives with the run records and saved agents are separate supplementary files. Their [checksums](data/SHA256SUMS) identify the exact versions used with this code.

If you have the supplementary ZIPs, place them in `data/`. For example, to check and unpack the independent navigation and transfer records, run

```sh
python3 tools/archives.py verify navigation
python3 tools/archives.py extract navigation --output data/navigation-review
```

Open `data/navigation-review/navigation/README.md` for the replay instructions. The [archive guide](data/README.md) explains how to unpack all five files.

The experiments use a learning rule inspired by behavioral timescale synaptic plasticity (BTSP). They simulate sequences of observations and actions. They contain no recordings from human participants or animals.
