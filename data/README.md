# Research archives

The [v1.0.0 release](https://github.com/nbainaev/csr_btsp/releases/tag/v1.0.0) contains five ZIP files. Use the named assets below for the experimental records. GitHub’s automatically generated source archives contain the repository checkout.

| Download | Approx. size | Contents |
| --- | ---: | --- |
| [study.zip](https://github.com/nbainaev/csr_btsp/releases/download/v1.0.0/study.zip) | 28 MiB | Original window studies, simulation sources, recurrent forecasts, navigation, transfer and matched histories |
| [checkpoints.zip](https://github.com/nbainaev/csr_btsp/releases/download/v1.0.0/checkpoints.zip) | 122 MiB | Saved predictors and policies for the original matched-history analysis |
| [tuning.zip](https://github.com/nbainaev/csr_btsp/releases/download/v1.0.0/tuning.zip) | 27 MiB | Search histories, selected settings and held-out comparisons |
| [why-paircount.zip](https://github.com/nbainaev/csr_btsp/releases/download/v1.0.0/why-paircount.zip) | 17 MiB | Window-length intervention and navigation references |
| [navigation.zip](https://github.com/nbainaev/csr_btsp/releases/download/v1.0.0/navigation.zip) | 120 MiB | Independent cohorts, evaluation actions, probe totals, recurrent transfer, timing and verification code |

## Download and extract

Python 3.10 or later is sufficient. Allow about 1.3 GiB for all five downloads and their extracted contents. Run from the repository root.

```sh
python3 tools/archives.py fetch
python3 tools/archives.py extract
```

`fetch` places the ZIPs in `data/`, reuses existing files that match [SHA256SUMS](SHA256SUMS) and stops on a mismatch. `extract` checks the outer and inner manifests, then creates `data/records/`. Choose a new `--output` directory for another extraction. The script never starts an experiment. The default tree is

```text
data/records/
├── study/
│   └── checkpoints/
├── tuning/
├── why-paircount/
└── navigation/
```

For the matched-history analysis alone, specify `study checkpoints` after each command. For offline use, place the ZIPs in a single directory and pass its location to the same script. These commands do not contact GitHub.

```sh
python3 tools/archives.py verify --directory /path/to/archives
python3 tools/archives.py extract --directory /path/to/archives --output data/offline
```

For a manual checksum check, put the release's `SHA256SUMS` beside the ZIPs and run `sha256sum -c SHA256SUMS` in that folder. Each ZIP also has its own `SHA256SUMS` and README. Extract each into a separate directory following the tree above.

## Scope of the records

Some original protocols and README files use older study titles or figure numbers. Use the [current figure index](../figures/README.md) to trace the displays and the [study guide](../docs/reproduction.md) for seed ranges, environments and interpretation. The records retain additional conditions from the archived studies, including controls outside the manuscript’s main comparisons.

The original matched-history analysis has saved model arrays. For the later navigation experiments the archives retain parameter hashes, evaluation actions, prediction totals and source code for refitting. They do not contain every training trajectory or fitted weight matrix.
