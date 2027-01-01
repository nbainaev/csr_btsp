# Research archives

The five supplementary ZIPs contain the detailed simulation records. This repository includes a [checksum manifest](SHA256SUMS), the analysis code and the compact figure inputs. The Git checkout and its source ZIP exclude the bulk files.

| Supplementary file | Approx. size | Contents |
| --- | ---: | --- |
| `study.zip` | 28 MiB | Original window studies, simulation sources, recurrent forecasts, navigation, transfer and matched histories |
| `checkpoints.zip` | 122 MiB | Saved predictors and policies for the original matched-history analysis |
| `tuning.zip` | 27 MiB | Search histories, selected settings and held-out comparisons |
| `why-paircount.zip` | 17 MiB | Window-length intervention and navigation references |
| `navigation.zip` | 120 MiB | Independent cohorts, evaluation actions, probe totals, recurrent transfer, timing and verification code |

## Verify and extract

Place the supplementary files in this directory. Python 3.10 or later is sufficient. Allow about 1.3 GiB for all five ZIPs and their extracted contents. Run these commands from the repository root.

```sh
python3 tools/archives.py verify
python3 tools/archives.py extract
```

The first command checks the five ZIPs. The second checks both the archive and member digests, then creates `data/records/`. Choose a new `--output` directory for another extraction. The script runs entirely offline and never starts an experiment. The default tree is

```text
data/records/
├── study/
│   └── checkpoints/
├── tuning/
├── why-paircount/
└── navigation/
```

For the matched-history analysis alone, specify `study checkpoints` after each command. If the ZIPs are in another directory, pass its location to the same script.

```sh
python3 tools/archives.py verify --directory /path/to/archives
python3 tools/archives.py extract --directory /path/to/archives --output data/offline
```

For a manual checksum check, put the supplied `SHA256SUMS` beside the ZIPs and run `sha256sum -c SHA256SUMS` in that folder. Each ZIP also has its own `SHA256SUMS` and README. Extract each into a separate directory following the tree above.

## Scope of the records

Some original protocols and README files use older study titles or figure numbers. Use the [current figure index](../figures/README.md) to trace the displays and the [study guide](../docs/reproduction.md) for seed ranges, environments and interpretation. The records retain additional conditions from the archived studies, including controls outside the manuscript’s main comparisons.

The original matched-history analysis has saved model arrays. For the later navigation experiments the archives retain parameter hashes, evaluation actions, prediction totals and source code for refitting. They do not contain every training trajectory or fitted weight matrix.
