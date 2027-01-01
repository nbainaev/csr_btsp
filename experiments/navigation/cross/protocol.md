# Crossed comparison of four fixed settings

Protocol CSR-CROSS-20270101-v1. Frozen by the PI before generating any new layouts on 1 January 2027. This separate follow-up was motivated by the preceding selected-configuration results (CSR-20270101-FROZEN). Its scientific purpose is to evaluate the encoding under the same settings. The preceding study and its decisions remain unchanged. The new evaluation uses independent data. Report the two studies separately.

## Estimand and decisions

The original four encodings differ in two respects. A table records either presence or count, and its columns index observations or observation–action pairs. Their four previously selected configurations each include a window length and nine training parameters. A comparison in which each encoding uses its own settings can detect the effect of this combination, but cannot attribute it to the encoding. On a new cohort run every encoding under each of the four settings. Treat these as four fixed interventions with equal weight. No setting selection, adaptation or optimization.

Let $m_{ieb}$ be the mean capped test moves at episode 5000 for root $i$, encoding $e$, and block $b$ of selected settings. Use the same settings for each side of a comparison. For each of observation count, observation presence and pair presence compute

$$
d_{ie}=\frac14\sum_b \left(m_{i,\mathrm{pair\ count},b}-m_{ieb}\right).
$$

For each family separately report the mean of each contrast, sample standard deviation and two-sided 95% Student interval across 16 independent roots (15 degrees of freedom). Within a family require all three upper endpoints below zero for an advantage over all alternatives averaged across these four fixed settings. Require all six to be negative for a claim in both families. The four settings on a root are repeated measurements. Do not treat 64 observations as independent. Report every conditional contrast by block, including reversals. The equal-weight average cannot establish invariance across settings. No inference to arbitrary hyperparameters or isolated direction, norm, sparsity, biological mechanism or learned recurrence is warranted.

Secondary summaries include the four block-specific and the independently selected diagonal contrasts against each comparator, all 16 cell means per family, prediction accuracy on common probes, success, discounted return, collisions and negative log likelihood. Preserve all five checkpoints with pointwise intervals. No secondary interval overrides the registered primary decision.

## Design, access and budget

- Use disjoint roots 68100 through 68115 on grids and 68200 through 68215 on graphs. Fixture roots 68001 and 68002 are excluded. Use the preceding frozen runner for the transition law, balanced observations, random number generators, initialization, control timing, kernels, metrics and data export. The four configuration blocks must come from the complete unrounded 60-trial selection records for cue_count, cue_presence, pair_count and pair_presence in the previous source snapshot. No new tuning.
- Within each root share table-building data, projection, episode starts and sampling streams, test trips, probe paths, initialization and other external randomness. The table keys and entry rule follow the encoding, with the window length supplied by the settings block. An agent's behavior may affect its training exposure. No source fitting or transfer in this comparison.
- Use 200 warm-up episodes and 4800 actor episodes with continuing predictor updates. Evaluate at 200, 500, 1000, 2500 and 5000 using 198 trips capped at 100 and 48 separate 100-step probes. Reconstruct the evaluation scores from action tapes and probe totals. Verify within-root sharing, configuration assignment, encodings, training budgets, finite values, receipt digests and complete crossing. Retain all unexpected results.
- Fixed budget 512 fits, each a fresh initialization under the specified common draws. No optional stopping, extra trials, performance filtering or adaptation. PI owns isolated execution in study/cross on the study host. Use at most 12 single-thread workers and 20 total processes including threads, a dedicated tmux session and new directories, with resource review by two hours. Require all 32 fixture cells on both topologies together, real entry point, readback and independent pre-run review before production. Stop promotion on discrepancies. Version all changes and preserve earlier data.
