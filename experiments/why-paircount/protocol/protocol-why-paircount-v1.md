# Protocol `why-paircount-v1` — why pair counts forecasts better than cue counts but does not navigate better

Written by the PI on 24 December 2026 at 22:25 UTC (the header first gave the date as 25 December, the local date at UTC+3; corrected at 22:45 UTC before any scientific run) before any new run. Diagnostic study with estimands fixed in advance. No hyperparameter is tuned; every run uses the archived shared settings of Experiment 3. Results may enter the manuscript only after an independent audit.

## 1. Question

Under the shared settings, pair counts predicts the next cue better than cue counts (73.6 % against 50.6 %) but needs more moves to reach the goal (17.91 against 14.84; pair minus cue 3.70 [2.70, 4.70] on 32 layouts, 3.13 [2.19, 4.06] on the 16 layouts of Experiment 3). After separate tuning pair counts is faster by 1.25 moves [−1.64, −0.86], but no faster than pair-indexed tables whose content was randomized (9.48 against 9.36 to 10.11 moves).

Two explanations compete.

- **Binding without history.** The projected part of the predictor input at step $t$ is the stored column of the current token, $U^\top X_{:\kappa_t}$. It is a fixed vector for each token and does not depend on earlier tokens. Pair indexing therefore adds no information about the approach. It supplies a distinct code for each cue–action pair, from which the network can learn the next-cue distribution conditioned on cue and move, averaged over the ten copies of the cue. If this is the source of the accuracy advantage, pair-indexed agents should forecast about as well as the best memoryless predictor that knows the cue and the move, and randomized pair-indexed tables should do the same.
- **Stored statistics.** The advantage comes from what the table stores about the layout. Then intact pair counts should beat randomized pair-indexed tables in forecast accuracy and in trip length.

A second question concerns the trip cost itself. In the exploratory comparison of 12 tuning trials whose settings were identical for both count encodings, pair counts was slower in all four trials at windows 3 or 5 and faster in all three at window 25. Those trials used development layouts. This study asks whether the cost depends on the length of the stored window when nothing else changes.

Known at design time: the results of Experiments 1 to 4, the matched-history analysis, the control encodings and the 12-trial observation above. Not known: anything measured here.

## 2. Fixed elements

- Code: the deployed tree of `tuned-navigation-v1` (manifest `SOURCE.sha256`, 22 files), unchanged. If a change is unavoidable, stop and report it before running.
- Layouts: the 16 layouts of Experiment 3, seeds 9910–9925. Seed 9900 is for engineering only.
- Settings: the archived defaults (`lr_head` 1e-3, `lr_decay` 0.975, `entropy_start` 0.3, `entropy_floor` 0.05, `entropy_decay_episodes` 2000, `gae_lambda` 0.95, `batch_episodes` 25, `critic_lr_mult` 1.0, `rnn_rate_mult` 1.0). Only `window_length` varies.
- Budget per run: 5,000 episodes, 200 warm-up episodes, checkpoints 200, 500, 1000, 2500, 5000, as in Experiment 4.
- Encodings: `cue_count`, `cue_presence`, `pair_count`, `pair_presence`, `shuffled_pair_count`, `bernoulli_half`, `gaussian_norm_matched`.
- Windows: 3, 5, 9, 15, 25. Cue and pair tables of one run use the same window.

## 3. Part R — memoryless and history-limited references (no training)

For each layout, on the 48 prediction-test paths of 100 moves that the evaluation already uses (`data_for`, streams `prediction_probe`), computed with the true layout:

- $R_0$: share of steps whose next cue is the most likely next cue given the current cue alone, averaging over the ten cells that carry the cue and the four moves. A blocked move leaves the agent in place.
- $R_1$: the same given the current cue and the chosen move, averaging over the ten cells that carry the cue.
- $R_k$, $k \in \{2, 3\}$: the forecast of the Bayes-optimal predictor that sees only the last $k$ tokens (cues and moves). Its belief over the 100 cells starts uniform $k$ steps back and is updated with the observed cues; a move shifts the belief deterministically. Steps earlier than $k$ use all tokens available.
- $R_\infty$: the same with the belief started uniform at the first step of the path.
- $C_k$, $k \in \{1, 2, 3, \infty\}$: share of steps at which the most probable cell of the belief given the last $k$ tokens is the true cell.

Checks, before any result is read: $R_0$ and $R_1$ recomputed by exhaustive enumeration of cells and moves and by a simulation of at least $10^6$ steps of uniform walks (agreement within 0.3 points); every belief sums to 1 within $10^{-9}$; on the first step of a path $R_\infty$ and $R_1$ give the same forecast.

## 4. Part W — window length under shared settings

$7 \times 5 \times 16 = 560$ runs, one process each.

## 5. Estimands

All differences are paired within layout over the 16 layouts, with marginal 95 % Student intervals. No multiplicity adjustment; every contrast is reported.

- **E1 (primary).** Trip length, pair counts minus cue counts, at window 25. Reading rule fixed now: interval entirely below 0 — pair counts is faster with 25 observations; interval contains 0 — no difference detected, and both limits are reported; interval entirely above 0 — the cost persists at window 25.
- **E2.** (Pair minus cue counts at 25) minus (pair minus cue counts at 5). The same for presence.
- **E3.** Pair counts at 25 minus cue counts at 5.
- **E4.** Accuracy at window 5: pair counts minus $R_1$; cue counts minus $R_0$ and minus $R_1$. At every window: $R_\infty$ minus pair counts and minus cue counts.
- **E5.** Trip length, pair counts minus each of the three pair-indexed controls (`shuffled_pair_count`, `bernoulli_half`, `gaussian_norm_matched`), at each of the five windows; the same for accuracy.
- Descriptive: mean trip length, accuracy, success and timeouts of every encoding against window, with $R_0$, $R_1$ and $R_\infty$ as reference lines; $C_k$ per layout.

## 6. Checks on the runs

1. `tuned_study.py selftest` passes on the host.
2. An end-to-end run through the actual entry point (`run-trial`) at window 25 for `pair_count` on seed 9900 with a reduced budget produces the expected files, and `readback` reproduces trip length and accuracy from the saved tapes.
3. The five window-5 cells reproduce the archived `default` records of Experiment 4 on layouts 9910–9925. The largest absolute difference in trip length and accuracy is reported; a difference above 0.2 moves or 1.0 point is investigated before the analysis.
4. Hash of the code tree, exact invocations, start and end times, process count and processor time are recorded.

## 7. Execution and budget

Host `host-A`, new run directory `<run>`. At most 11 processes on the host (one dispatcher and 10 workers), one numerical thread each, `nice -n 10`. Stop and report if the projected total exceeds 4 processor hours.

## 8. Deliverables

Under `csr_revision/tuning/runs/why-paircount-v1/`: `commands.txt`, the code manifest, per-layout records and tapes, `references.csv` (Part R, per layout), `cells.csv` (per layout, encoding and window: mean steps, success, accuracy, negative log-likelihood, timeouts), `contrasts.csv` (E1 to E5), `summary.json`, and the report `csr_revision/tuning/results-why-paircount-v1.md` stating every estimand with its interval, the outcome of each check, every departure from this protocol, and the code location (file and line) that confirms or contradicts the premise that the projected input depends on the current token only.

## 9. What this study cannot show

It does not identify what limits navigation below the floor of 5.05 moves, does not measure the recurrent state, and does not test a lookup that depends on more than the current token. Its window-25 cells use a value chosen after seeing development layouts; they confirm that observation on other layouts and are not a tuning result.

---

## Amendments (PI, 24 December 2026, 22:56 UTC), after the pre-run review ([gate](../review/why-paircount-gate.md), `CONDITIONAL`, no blocker) and before any scientific run

No estimand, layout, setting or line of the deployed code changes. The window-5 cells of Part W reproduce published records; they are a check, not new evidence.

**A1. Check 6.2.** The readback of the reduced-budget smoke uses `--fixture` and a fixture path. It must reproduce trip length, success, discounted return and collisions from the saved trip tapes. Prediction accuracy cannot be recovered from the tapes. It is checked by (a) equality of the accuracy in each per-layout record and in the result file, (b) check 6.3, and (c) A3.

**A2. Section 1 is restated.** The published record already decides the two explanations as posed there. A memoryless predictor that knows the cue and the move reached 26.92 % on layouts from the same generator (Section S3), so every agent with a stored table is far above it; and on these 16 layouts intact pair counts did not forecast better than the randomized pair-indexed tables (Table S4). The input also always carries the one-hot cue and move, so every encoding receives a distinct code for each cue–action pair; pair indexing adds a 64-value vector to it. The open questions are therefore:

1. How much history does each encoding's forecast use? Reading of E4, fixed now: for each encoding and window, report accuracy minus $R_k$ for $k\in\{1,2,3,\infty\}$ with paired intervals; the largest $k$ whose interval lies at or above zero is the reference the forecast reaches. Also report the indicator baseline's archived accuracy (35.4 % on these layouts) against $R_0$ and $R_1$.
2. Do intact and randomized pair-indexed tables part at windows other than 5 (E5)?
3. Does the trip cost move with the window (E1 to E3), given that the window changes the scale of the projected code as well as its statistics (A4)?
4. What is history worth for navigation (A6)?

**A3. Accuracy replay.** After Part W, re-run the 35 cells of layout 9910 (seven encodings, five windows) through `run_tuned` with checkpoint storage, from a wrapper script kept in the run directory outside the deployed tree. Require exact equality of the recorded scores with the Part W records, recompute the final accuracy from the saved weights, and report the difference.

**A4. Window scale.** Every table row sums to $L$ and the projection does not depend on $L$, so the projected columns grow with the window. Add: (i) per-layout paired contrasts, encoding at window $w$ minus the same encoding at window 5, in trip length and accuracy, for all seven encodings and $w\in\{3,9,15,25\}$; (ii) the change from window 5 to $w$ of each pair-counts-minus-control contrast in trip length and accuracy; (iii) `norms.csv`: for each layout and window, the minimum, median and maximum projected column norm over the ten cue tokens and over the pair tokens of each pair-indexed table, computed by the analysis script from the stored tables. Reading, fixed now: if the pair-minus-cue contrast moves with the window in the same way for intact and for randomized pair-indexed tables, the movement is attributed to the code's scale or sparsity, not to the stored statistics. The study does not separate scale from co-occurrence structure and will not claim to.

**A5. Text of Sections 3 and 6.** Check 6.3 covers seven window-5 cells (112 records); string equality with the Experiment 4 default records is expected on the same host and any difference is investigated before the analysis. In Section 3: the token at step $s$ is (cue $s$, move $s$); the $k$-token window at step $t$ holds tokens $t-k+1$ to $t$; the belief starts uniform over all 100 cells, the goal included; ties between next cues go to the lowest index, as in the supplement's memoryless predictor; shares in E4 are realized shares on the 48 probe paths of each layout (4,800 steps), and the enumerated values serve as a check, with means near 20.44 % ($R_0$) and 26.92 % ($R_1$) expected but not required; the filter at $k=1$ equals $R_1$; E1 is the only confirmatory test.

**A6. Part R2 — navigation references with limited memory (new, no training).** For each layout and $k\in\{0,1,2,3,\infty\}$, a deterministic reference policy makes the 198 evaluation trips from `evaluation_starts` in the recorded order, with the cap of 100 moves. At step $t$ it knows the current cue and the last $k$ tokens (for $k=0$, the current cue only). Its belief over the 100 cells starts uniform, is updated with the cues of those tokens, then with the current cue. It takes the move that minimizes the expected shortest-path distance to the goal after the move; blocked moves stay in place; ties go to the lowest move index. $T_k$ is the mean capped number of moves and $S_k$ the share of trips that reach the goal. Checks: $T_\infty$ is not below the shortest-path floor of the layout; with a belief concentrated on one cell the move is a shortest-path move; at the first step the policies with $k\geq1$ coincide with $k=0$. Output `navigation_references.csv`. Reading: the agents' trip lengths are reported against $T_k$; no agent contrast depends on it.

**A7. Scope restricted to reinforcement learning (PI, 24 December 2026, 22:58 UTC, on the owner's instruction).** The owner stated the question as one of reinforcement learning: why pair counts does not reach the goal faster than cue counts, although its forecast is already known to be better. Accordingly, before any scientific run:
- Cancelled: Part R (prediction references $R_k$ and $C_k$), estimand E4, the accuracy contrasts of E5, and A3 (accuracy replay). Accuracy is still recorded by every run and stays as a column of `cells.csv`; it is not analysed.
- Kept, with trip length as the outcome: Part W (560 runs), E1 to E3, E5 on trip length, the trip-length contrasts of A4 (i) and (ii) and `norms.csv` (A4 iii), and Part R2 (navigation references $T_k$, $S_k$).
- Added, E6 (learning speed): pair counts minus cue counts in trip length at each checkpoint (200, 500, 1,000, 2,500 and 5,000 episodes) at windows 5 and 25, with paired intervals. It tells whether a cost at 5,000 episodes is a slower learner or a worse end point within the budget.
- Recorded as secondary outcomes: success rate, timeouts and discounted return of every cell.
