# Anonymized copy of protocol tuned-navigation-v1 (frozen)

This file ships with the anonymous study code. It is the frozen protocol
`tuned-navigation-v1` (including Amendments A1 to A4 and the corrected A3 heading) with
mechanical string substitutions made after freezing and with no other change: the two
compute-host aliases were replaced by `HOST_A` and `HOST_B` (HOST_B named first where the
pair appears), the permitted remote workspace path was replaced by `<WORKSPACE>/`, and the
PI line's assistant name was replaced by `automated session`. The untouched protocol and
all identifying records live in the internal run directory.

# Protocol tuned-navigation-v1 (frozen before any development objective was observed)

PI: automated session of 24 December 2026. Status at freezing: no trial has been run, no development
layout has been generated and no objective value has been seen. Any later change is a new protocol
version with its own identifier; a frozen run is never edited in place.

## 1. Question and competing explanations

Experiment 3 of the manuscript (`csr_revision/main.tex`, Section 5) used one shared set of learning
settings. Under those settings, indexing the stored record by cue and action together raised next-cue
accuracy by 21.19 percentage points and added 3.13 moves per test trip.

Question: is the navigation cost of pair indexing still present when the learning settings of each
encoding are optimized for trip length?

- H-robust: the cost comes from what the recurrent state carries for the policy. It persists when each
  encoding is tuned separately.
- H-tuning: the cost is produced by shared settings that happen to suit cue indexing. With separate
  tuning, pair-indexed agents reach equal or shorter trips.

A faster pair-count agent is not by itself evidence for H-tuning. The decisive quantity is the
pair-minus-cue contrast under tuned settings (Section 7).

## 2. Frozen components (byte-identical to the archived study code)

Reference code: the files in `csr_revision/intake/study/code/`, extracted from the released
`study.zip` (`SHA256SUMS` verified) and never edited. The tuning harness imports them.

- Environment: 10 x 10 grid, ten copies of each of ten cues, goal cell 54, horizon 100. Reward +1 on
  arrival, -0.02 per move, additional -0.10 for a move into the wall. Only the current cue is observed.
- Kernels `prototype_control.cpp` and `transfer_kernel.cpp`, compiled with the archived flags
  (`-std=c++17 -O3 -march=native -fopenmp-simd`).
- Predictor: tanh recurrent network, 128 units, 78 inputs (64 projected values, 10 cue indicators,
  4 action indicators), local error-driven rule with trace decay 0.9, initialization as archived.
- Actor and critic: separate 128-unit ReLU networks reading the recurrent state left by the preceding
  step. Adam (0.9, 0.999, 1e-8), global gradient-norm cap 1.0, generalized advantage estimation,
  standardized advantages, critic regressed on Monte Carlo returns.
- Training budget: 200 uniform warm-up episodes, then 4,800 policy episodes. The predictor keeps
  learning in every episode (joint mode). Checkpoints at episodes 200, 500, 1000, 2500 and 5000.
- Evaluation: 198 test trips, two from every non-goal cell, failures counted as 100 moves; prediction
  on the 48 uniform random-walk probes of the layout. No learning during evaluation.
- Gamma for learning and for the reported discounted return is 0.99. It is not tuned.
- Mode is joint for every agent. Frozen-predictor agents are outside this protocol.

## 3. Encodings tuned independently

Eight encodings, each with its own Optuna study: `raw` (indicators), `cue_presence`, `cue_count`,
`pair_presence`, `pair_count`, `shuffled_pair_count`, `bernoulli_half`, `gaussian_norm_matched`.
Every encoding receives the same search space, sampler, number of trials and development layouts.

## 4. Search space (identical for every encoding)

| Name | Distribution | Bounds or values | Default |
| --- | --- | --- | --- |
| `lr_head` | log-uniform | [1e-4, 1e-2] | 1e-3 |
| `lr_decay` | uniform | [0.90, 1.0] | 0.975 |
| `entropy_start` | uniform | [0.0, 0.8] | 0.3 |
| `entropy_floor` | uniform | [0.0, 0.2] | 0.05 |
| `entropy_decay_episodes` | uniform integer | [500, 4800] | 2000 |
| `gae_lambda` | uniform | [0.80, 1.0] | 0.95 |
| `batch_episodes` | categorical | 10, 25, 50, 100 | 25 |
| `critic_lr_mult` | log-uniform | [0.25, 4.0] | 1.0 |
| `rnn_rate_mult` | log-uniform | [0.25, 4.0] | 1.0 |
| `window_length` | categorical | 3, 5, 9, 15, 25 | 5 |

Definitions. With update number $u \ge 1$ and batch size $B$:

- actor rate $= lr\_head \cdot lr\_decay^{\lfloor (u-1)/25 \rfloor}$; critic rate $= critic\_lr\_mult$ times the actor rate;
- entropy coefficient $= \max(entropy\_floor,\ entropy\_start - slope \cdot B \cdot u)$ with
  $slope = (entropy\_start - entropy\_floor)/entropy\_decay\_episodes$;
- predictor rate $= rnn\_rate\_mult \cdot 0.004 \cdot 0.975^{\lfloor (n-1)/25 \rfloor}$ on episode $n$;
- `window_length` is the length passed to `encode_layout` for both the cue and the pair table.

At the default column the definitions reproduce the archived settings exactly: rate $0.001 \cdot 0.975^{\lfloor (u-1)/25 \rfloor}$,
coefficient $\max(0.05,\ 0.3 - 0.000125 \cdot 25 \cdot u)$.

Samplers: `optuna.samplers.TPESampler(seed=0)`, no pruning. Storage: one SQLite file per encoding.
Trials that raise are recorded as FAIL and kept; they do not count as completed.

## 5. Seeds and splits

Seeds only enter through the archived hash-based stream derivation, so any non-negative integer is valid.

| Split | Seeds | Use |
| --- | --- | --- |
| Engineering | 9900 (archived smoke design), 9910 (archived full design) | Equivalence and smoke only. Never tuned or scored. |
| Development | 59310-59317 (8 layouts) | Tuning objective and selection. |
| Held-out A | 9910-9925 (16 layouts) | The layouts of Experiment 3. Evaluation only. |
| Held-out B | 59410-59425 (16 layouts) | Fresh layouts. Evaluation only. |

Development, held-out A and held-out B are disjoint. The same development layouts are used by every
trial, so trials are paired on exogenous randomness. Every trial uses the exogenous streams keyed by
the layout seed (encoder paths, training starts and uniforms, evaluation starts and uniforms, initial
weights).

## 6. Objective and selection

Objective to minimize: mean capped test trip length at checkpoint 5000, averaged over the eight
development layouts.

Selection: per encoding, the COMPLETE trial with the smallest objective; ties go to the smaller trial
number. No re-evaluation on development layouts, no manual choice, no rounding of parameters. The
selection is written to `selection.json` before any held-out run starts and is hashed.

Trials per encoding: 60 launched, of which at least 50 must be COMPLETE. If fewer than 50 complete,
the study is extended until 50 complete, and the extension is reported.

## 7. Final evaluation and estimands

For every encoding and every held-out layout (32 layouts), fit two agents: the default setting and the
selected setting. The default setting is also run on the eight development layouts, once per encoding,
to place it among the trials. All fits of the final evaluation run on one host (`HOST_A`).

Independent unit: the layout. Intervals are marginal 95% Student intervals over layouts
($t_{0.975, n-1}$), paired within layout, computed separately for held-out A (n = 16), held-out B
(n = 16) and their union (n = 32).

Primary estimands on trip length at checkpoint 5000:

- T1. Tuning gain per encoding: default minus tuned. Positive values mean the tuned agent is faster.
- T2. Pair minus cue, averaged over presence and counts, under tuned settings. This is the estimand of
  Experiment 3, which gave +3.13 [2.19, 4.06] under default settings.
- T3. T2 under tuned settings minus T2 under default settings (interaction).

Secondary estimands: the same three contrasts for next-cue accuracy in percentage points; the specific
contrast pair_count minus cue_count; success rate; discounted return at 0.99.

Pre-registered reading of T2 on the union of 32 layouts:

- interval entirely above zero: the navigation cost of pair indexing persists under tuning (H-robust);
- interval contains zero: tuning removes the detectable cost; (wording superseded by Amendment A4, item 4)
- interval entirely below zero: the ordering reverses (H-tuning).

T1 and T2 are reported whatever their direction. No trial, seed, encoding or layout is added, removed
or reweighted after a held-out value has been seen.

## 8. Equivalence requirement (pre-run gate)

On the same host, the harness at the default column must reproduce the archived entry point
(`prototype_control.py`) exactly for the joint arms: all checkpoint trip tapes, prediction tapes and
training tapes, for seed 9900 with the archived smoke design and for seed 9910 with the archived full
design. The largest absolute difference is reported; any difference above 1e-9 fails the gate. The
check is also run on `HOST_B` to establish whether the two hosts are numerically
interchangeable.

## 9. Budget, ownership and stop conditions

- Hosts: `HOST_A` and `HOST_B`, workspace `<WORKSPACE>/` only. Run
  directory `csr_tuning_20261224_v1` on each host.
- At most 20 worker processes on each host, one numerical thread each, `nice -n 10`. Tuning uses five
  workers per encoding and four encodings per host. tmux sockets, caches and logs stay inside the run
  directory.
- Arm runs: tuning at most 3,840, development defaults 64, evaluation 512, smoke and equivalence at
  most 40. Expected total below 80 CPU hours.
- Target wall time: four hours for the tuning stage. If the measured rate in the smoke projects more
  than four hours, the PI may reduce the trials to 50 per encoding before launch and records it here.
- Stop and report: a nonfinite value, a source-hash change during a run, a failed readback, or a
  process budget overrun. Failed trials and failed runs are retained.
- Owner of execution: the Research Scientist sub-agent. The PI authorizes the tuning launch only after
  the independent pre-run review.

## 9a. Amendment A1 (24 December 2026, 16:30 UTC, before any run and before any objective value)

Recorded in Section 9 as originally frozen: "at most 20 worker processes on each host" and "Tuning
uses five workers per encoding and four encodings per host". Amendment: the 20-process ceiling per
host is a ceiling on every process the study causes, including dispatchers, tmux, SSH shells and one
figure-rendering process that runs during tuning. The tuning layout is therefore four encodings per
host with one dispatcher and three workers each (16 compute processes), leaving four slots.
Encoding assignment: `HOST_A` runs `cue_count`, `pair_count`, `cue_presence`, `pair_presence`;
`HOST_B` runs `raw`, `shuffled_pair_count`, `bernoulli_half`, `gaussian_norm_matched`.
Nothing in Sections 1 to 8 changes.

## 9b. Amendment A2 (24 December 2026, before any run; raised by the Research Scientist in TN1-build)

Section 5 lists seed 9910 in two rows: as an engineering seed and as the first layout of held-out A.
Clarification, with no change to any seed, estimand or rule: the archived entry point accepts only
9910-9925 for its full design, so the full-design equivalence check of Section 8 uses 9910. That check
runs the archived code and the default column only. The default-column outcomes on 9910 are already in
the released study archive; the check reveals nothing about any tuned setting, and no selection depends
on it. The property the split protects is that no tuning or selection decision uses held-out A or B,
and that property holds. 9910 therefore stays in held-out A for the comparison of default and selected
settings, and it is never tuned or scored before that comparison.

## 9c. Amendment A3 (24 December 2026, before any development or held-out run; raised by the Research Scientist in the TN1-build handoff)

Sections 4 and 9 use the word "nonfinite" for two different situations. Clarification, with no
change to any seed, estimand or rule:
- A nonfinite value produced inside one trial's own training run marks that trial FAIL. The trial is
  kept in the study and reported. Wide search ranges make this an expected outcome for some settings,
  and it is information about that setting, not a fault of the study.
- The stage-wide stop of Section 9 applies to a nonfinite value outside a trial's own result (in the
  dispatcher's bookkeeping or in an exported table), a source-hash change during a run, a failed
  readback of completed outputs, a process-budget overrun, and more than ten failed trials in one
  study. In those cases execution stops and the PI is told before anything else runs.

## 9d. Amendment A4 (24 December 2026, before any development or held-out run; adopted from the TN1-gate review)

1. Timing of A3. A3 was recorded after the engineering runs on seeds 9900, 9910 and 59000 and before
   any development or held-out run. Its heading should read "before any development or held-out run".
2. After a failure-cap stop. If a study stops at more than ten failed trials, that encoding pauses and the
   PI inspects the failures. The study may be restarted unchanged in a new directory. The stopped study
   is retained and both are reported. A narrower space or a changed budget is a new protocol version. A
   stopped study is never resumed in place, no selection is made from it, and no held-out run starts for
   an encoding whose study is not complete.
3. Added secondary estimand. Pair presence minus cue presence, in trip length and in next-cue accuracy,
   under default and under selected settings, reported next to pair counts minus cue counts. Experiment 3
   reports both, and T2 averages two contrasts that can differ in sign.
4. Pre-registered reading of T2, corrected wording (replaces the three lines in Section 7):
   - interval entirely above zero: a residual cost of pair indexing is detected under tuning (H-robust);
   - interval contains zero: no residual cost is detected. The upper limit of the interval is the largest
     residual cost compatible with the data. This is not evidence that the cost is zero.
   - interval entirely below zero: the ordering reverses (H-tuning), read together with T3.
5. Floor. The analysis computes the shortest-path floor from the destination table by breadth-first
   search: the mean number of moves of a shortest route from the 99 non-goal cells to the goal. By direct
   computation it is 500/99, about 5.05 moves, on this grid. Every absolute trip length is reported next
   to it, so that a contrast that shrank because both agents approached the floor is recognized as such.
6. Guards. The scientific commands require set equality with the protocol seed sets and the full
   training budget, and `select` requires at least 50 COMPLETE trials from a study that did not stop at
   the failure cap. Engineering use is a separate explicit mode that accepts engineering seeds only.
7. Manifest. `select`, `analyze` and `readback` verify the deployed code against `SOURCE.sha256` and
   record the manifest hash in their outputs.
8. Launcher. Each tmux session runs its dispatcher without a pipe (`exec`, output redirected to a log):
   one tmux server, four dispatchers and twelve workers, 17 processes per host.
9. Evidence on the final snapshot. Equivalence, selftest, timing and an engineering exercise of every
   command that the scientific run will use are produced on the frozen snapshot that will launch, on both
   hosts, before the launch.

## 10. Deliverables

Under `csr_revision/tuning/`:

- `code/`: harness, Optuna launcher, evaluation and analysis scripts, launcher shell scripts.
- `runs/tuned-navigation-v1/`: protocol copy, code snapshot with SHA-256 manifest, environment record
  (`pip freeze`, compiler, CPU model, host), exact commands, logs, per-encoding trial exports, the
  selection record, per-layout evaluation outputs, analysis tables, readback record.
- `results-tuned-navigation-v1.md`: what ran, what was measured, failures, resource use.
