# Do the saved states distinguish histories requiring different moves?

## Scope frozen before checking outcomes

21 December 2026 UTC. This is a new exploratory analysis of previously fitted navigation agents. The original prediction and trip results were known at design time. Independent units are the same 16 original layout and initialization seeds 9910–9925. Their first-run arrays and the input code are fixed. Seed 9900 is for engineering only. This study adds no independent agent fits, parameter search or new layouts.

The competing explanations are (i) less goal-relevant history is accessible from the recurrent state when the lookup uses a cue and action and (ii) an actor exploits that history less effectively, even when another readout can recover it. The diagnostic concerns one fixed class of readout. It cannot identify all information in a state. Both actors and states may be sensitive to the distribution of test paths.

## Protocol

1. Use only cue counts and pair counts at the last checkpoint (episode 5,000). The primary comparison uses the predictors frozen after the same 200 uniform episodes. Analyze the versions with continuing predictor updates separately. Check the frozen checkpoints, common warm-up and an archived evaluation episode for every arm. Do not select an arm or time point based on a probe result.
2. Generate two banks of 8,192 walks of 12 moves, sampled uniformly from non-goal starts and four actions, rejecting visits to the goal. The banks use independent PCG64 streams with entropy [20261221, layout seed, bank index] for indices 0 and 1. Reject exact fit/test trajectory overlap. Twelve steps permit two five-observation windows with room for an approach and a final transition. Give every arm the same paths. No learning occurs in the saved networks.
3. At the final decision, the recurrent state has processed 12 pre-move cues and actions and predicts the arrival cue. Save forecast accuracy over the whole test bank. Evaluate the original actor's action probabilities. Separately fit a diagnostic ordinary least-squares readout with intercept to the four indicators of distance-reducing moves, using only the fit bank. Its inputs are either the 128 hidden units alone or those units plus nine indicators for the arrival cue. Take the largest output, breaking ties by lowest index. These probes receive supervised labels from the evaluator. Neither the fitted policy nor the recurrent model sees those labels.
4. Among test histories, form every unordered pair sharing the final processed cue and move but having disjoint sets of moves that shorten Manhattan distance to the goal. A second analysis also requires the same arrival cue. For each readout write $p_i(G_j)$ for the probability of choosing one of the shortest moves at endpoint $j$ when given history $i$. Use a point mass for a deterministic readout. Average the following score over pairs within layout.

$$
50[p_i(G_i)+p_j(G_j)-p_i(G_j)-p_j(G_i)].
$$

A policy based only on the matched input scores zero. The same holds for a policy using only that input and the arrival cue in the stricter subset. A score of 100 means both choices always favor their own endpoint and a score of −100 means they always favor the other one. No pair counts as an independent replication.

## Decision and checks

The primary endpoints are the paired changes, pair counts minus cue counts, in the actor score and in the hidden-only readout score on the first matched set with the frozen predictors. A negative change in both is consistent with reduced access for both readouts. If the actor loses while the hidden-only readout gains, a general loss of decodable history cannot explain the difference. A change whose interval includes zero remains uncertain. A current-cue benefit alone does not establish that training an actor with this extra cue improves navigation. The same-arrival subset, comparison with the continuing fits, and forecast accuracy provide descriptive checks. Report all directions, with marginal two-sided Student intervals across the 16 paired units. No multiplicity-adjusted inference or new confirmatory test.

A single-threaded remote engineering run on seed 9900 uses 1,024 paths in each bank, the last available checkpoint 54 and four warm-up episodes. Check saved-action replay, scalar versus batched inference, the matched-pair score against explicit pairs, a last-token null and saved output readback. Stop before the full run on any failure or unresolved material audit issue. The full evaluation is limited to 300 CPU seconds and 1.5 GiB. Keep every seed, arm, failure and receipt. Hash the exact source before launch. The independent recheck reads stored predictions and histories and recomputes matched scores. No tuning.
