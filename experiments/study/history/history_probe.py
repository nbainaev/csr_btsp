"""Post-hoc history probe of the archived prototype-control-v1 agents."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

# Set these before importing NumPy so standalone runs also use one thread.
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for variable in THREADS:
    os.environ[variable] = "1"

import numpy as np


PROTOCOL = "csr-history-probe-v1"
GOAL, SIDE, CUES, ACTIONS, STEPS = 54, 10, 10, 4, 12
HIDDEN, INPUT, HORIZON = 128, 78, 100
T95 = 2.131449545559323
ENCODERS = ("cue_count", "pair_count")
REGIMES = ("joint", "frozen")
ARMS = tuple(f"{encoder}__{mode}" for mode in REGIMES for encoder in ENCODERS)
RNN = {"Wx": (HIDDEN, INPUT), "Wh": (HIDDEN, HIDDEN), "bh": (HIDDEN,),
       "Wy": (CUES, HIDDEN), "by": (CUES,)}
ACTOR = {"W1": (HIDDEN, HIDDEN), "b1": (HIDDEN,), "W2": (ACTIONS, HIDDEN), "b2": (ACTIONS,)}
TAPE_FIELDS = ("actions", "steps", "hits", "returns", "collisions")
DESIGNS = {"smoke": ((9900,), (4, 29, 54), 1024),
           "full": (tuple(range(9910, 9926)), (200, 500, 1000, 2500, 5000), 8192)}
IDENTITY = np.eye(ACTIONS)
ACTION_BITS = (1 << np.arange(ACTIONS))
MASK_ACTIONS = (np.arange(1 << ACTIONS)[:, None] & ACTION_BITS) != 0
DISJOINT = (np.arange(1 << ACTIONS)[:, None] & np.arange(1 << ACTIONS)) == 0
MEASURES = ("actor", "decoder_hidden", "decoder_hidden_cue")
MATCHES = ("last_token", "last_token_current_cue")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def grid():
    row, col = np.divmod(np.arange(SIDE * SIDE), SIDE)
    moves = ((0, -1), (0, 1), (-1, 0), (1, 0))
    destinations = np.column_stack([
        SIDE * np.clip(row + dr, 0, SIDE - 1) + np.clip(col + dc, 0, SIDE - 1)
        for dr, dc in moves
    ])
    goal_row, goal_col = divmod(GOAL, SIDE)
    distance = abs(row - goal_row) + abs(col - goal_col)
    return destinations, distance[destinations] < distance[:, None]


def sample_bank(seed, bank, count, destinations, exclude):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261221, seed, bank])))
    cells = np.empty((count, STEPS + 1), dtype=np.uint8)
    actions = np.empty((count, STEPS), dtype=np.uint8)
    accepted = attempted = goal_rejections = overlap_rejections = 0
    identities = set()
    while accepted < count:
        # Keeping candidates in proposal order makes rejection independent of outcomes.
        starts = rng.integers(SIDE * SIDE - 1, size=count, dtype=np.uint8)
        starts += starts >= GOAL
        moves = rng.integers(ACTIONS, size=(count, STEPS), dtype=np.uint8)
        paths = np.empty((count, STEPS + 1), dtype=np.uint8)
        paths[:, 0] = starts
        for step in range(STEPS):
            paths[:, step + 1] = destinations[paths[:, step], moves[:, step]]
        survives = (paths != GOAL).all(axis=1)
        for start, movement, path, survived in zip(starts, moves, paths, survives):
            attempted += 1
            if not survived:
                goal_rejections += 1
                continue
            identity = (int(start), movement.tobytes())
            if identity in exclude:
                overlap_rejections += 1
                continue
            cells[accepted] = path
            actions[accepted] = movement
            identities.add(identity)
            accepted += 1
            if accepted == count:
                break
    return cells, actions, identities, {
        "attempted": attempted, "goal_rejections": goal_rejections,
        "overlap_rejections": overlap_rejections, "duplicate_draws": count - len(identities),
    }


def weights(archive, prefix, group, shapes):
    params = {name: archive[f"{prefix}__{group}_{name}"] for name in shapes}
    for name, value in params.items():
        require(value.shape == shapes[name] and value.dtype == np.float64 and np.isfinite(value).all(),
                f"Malformed parameter {prefix} {group} {name}")
    return params


def actor_probability(hidden, actor):
    middle = np.maximum(0, hidden @ actor["W1"].T + actor["b1"])
    logits = middle @ actor["W2"].T + actor["b2"]
    mass = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return mass / mass.sum(axis=-1, keepdims=True)


def advance(hidden, cue, action, lookup, rnn):
    return np.tanh(lookup[cue, action] @ rnn["Wx"].T + hidden @ rnn["Wh"].T + rnn["bh"])


def encode(cues, actions, lookup, rnn):
    hidden = np.zeros((len(cues), HIDDEN))
    for step in range(STEPS):
        hidden = advance(hidden, cues[:, step], actions[:, step], lookup, rnn)
    return hidden  # h_11, available to the actor before cue_12/action_12 are processed.


def scalar_inference(cues, actions, lookup, rnn, actor):
    """Independent scalar-path transcription of the archived reference_act order."""
    hidden = np.zeros(HIDDEN)
    for cue, action in zip(cues[:-1], actions, strict=True):
        hidden = np.tanh(rnn["Wx"] @ lookup[cue, action] + rnn["Wh"] @ hidden + rnn["bh"])
    logits = actor["W2"] @ np.clip(actor["W1"] @ hidden + actor["b1"], 0, None) + actor["b2"]
    mass = np.exp(logits - max(logits))
    prediction = rnn["Wy"] @ hidden + rnn["by"]
    return hidden, mass / sum(mass), prediction


def decode(fit_hidden, test_hidden, fit_cue, test_cue, fit_optimal, with_cue):
    fit = np.column_stack((np.ones(len(fit_hidden)), fit_hidden))
    test = np.column_stack((np.ones(len(test_hidden)), test_hidden))
    if with_cue:
        cue_columns = np.eye(CUES)[:, :-1]
        fit = np.column_stack((fit, cue_columns[fit_cue]))
        test = np.column_stack((test, cue_columns[test_cue]))
    coefficients, _, rank, singular = np.linalg.lstsq(fit, fit_optimal.astype(float), rcond=None)
    scores = test @ coefficients
    error = fit @ coefficients - fit_optimal
    require(np.isfinite(scores).all() and np.isfinite(error).all(), "Nonfinite decoder result")
    return scores.argmax(axis=1).astype(np.uint8), {
        "columns": fit.shape[1], "rank": int(rank), "singular_values": singular.tolist(),
        "fit_mse": float(np.mean(error ** 2)),
    }


def pair_weights(groups, optimal):
    """For each row, sum its own optimal mask minus each compatible row's mask."""
    masks = optimal @ ACTION_BITS
    width = len(MASK_ACTIONS)
    counts = np.bincount(groups * width + masks, minlength=(int(groups.max()) + 1) * width)
    counts = counts.reshape(-1, width)
    partners = counts[groups] * DISJOINT[masks]
    partners_per_row = partners.sum(axis=1)
    ordered_pairs = int(partners_per_row.sum())
    require(ordered_pairs % 2 == 0, "Asymmetric match count")
    return ordered_pairs // 2, partners_per_row[:, None] * optimal - partners @ MASK_ACTIONS


def pair_score(probability, count, weighted):
    return float(50 * np.einsum("na,na->", probability, weighted) / count)


def explicit_pairs(groups, optimal, probability):
    """Direct unordered enumeration for a small smoke subset."""
    total, count = 0.0, 0
    for left in range(len(groups)):
        for right in range(left):
            first, second = optimal[left], optimal[right]
            if groups[left] == groups[right] and not (first & second).any():
                p, q = probability[left], probability[right]
                total += p[first].sum() + q[second].sum() - p[second].sum() - q[first].sum()
                count += 1
    return count, float(50 * total / count) if count else None


def read_tapes(archive, prefix, selection):
    return {name: archive[f"{prefix}_{name}"][selection] for name in TAPE_FIELDS}


def replay_tapes(tapes, starts, uniforms, layout, destinations, model=None, smoke=False):
    """Check saved actions and terminal outcomes against the archived inputs."""
    require(starts.shape == (len(starts),) and ((starts < SIDE * SIDE) & (starts != GOAL)).all(),
            "Malformed replay starts")
    require(uniforms.shape == (len(starts), HORIZON) and ((0 <= uniforms) & (uniforms < 1)).all(),
            "Malformed replay uniforms")
    require(tapes["actions"].shape == uniforms.shape and tapes["actions"].dtype == np.uint8,
            "Malformed replay actions")
    cells = starts.copy()
    live = np.ones(len(cells), dtype=bool)
    steps = np.zeros(len(cells), dtype=int)
    hits = np.zeros(len(cells), dtype=bool)
    returns = np.zeros(len(cells))
    collisions = np.zeros(len(cells), dtype=int)
    hidden = np.zeros((len(cells), HIDDEN))
    wrong_clock = 0
    for step in range(HORIZON):
        stored = tapes["actions"][:, step]
        require(np.all(stored[~live] == 255) and np.all(stored[live] < ACTIONS), "Invalid action or padding")
        if not live.any():
            continue
        draws = uniforms[live, step]
        if model is None:
            predicted = (ACTIONS * draws).astype(np.uint8)
        else:
            lookup, rnn, actor = model
            probability = actor_probability(hidden[live], actor)
            predicted = (draws[:, None] >= probability.cumsum(axis=1)[:, :-1]).sum(axis=1)
            next_hidden = advance(hidden[live], layout[cells[live]], stored[live], lookup, rnn)
            if smoke:
                wrong = actor_probability(next_hidden, actor)
                wrong_prediction = (draws[:, None] >= wrong.cumsum(axis=1)[:, :-1]).sum(axis=1)
                wrong_clock += int(np.count_nonzero(wrong_prediction != stored[live]))
            hidden[live] = next_hidden
        np.testing.assert_array_equal(predicted, stored[live], err_msg=f"Archived actor decision {step}")
        arrivals = destinations[cells[live], stored[live]]
        walls = arrivals == cells[live]
        reached = arrivals == GOAL
        steps[live] += 1
        hits[live] = reached
        returns[live] += .99 ** step * (reached.astype(float) - .02 - .1 * walls)
        collisions[live] += walls
        cells[live] = arrivals
        live[hits] = False
    for name, reconstructed in (("steps", steps), ("hits", hits), ("collisions", collisions)):
        np.testing.assert_array_equal(tapes[name], reconstructed, err_msg=name)
    np.testing.assert_allclose(tapes["returns"], returns, atol=1e-13, rtol=0)
    return {"episodes": len(starts), "transitions": int(steps.sum()), "wrong_clock_decisions": wrong_clock}


def verify_frozen(archive, checkpoints, layout, destinations):
    warmup = checkpoints[0]
    selection = slice(warmup)
    shared = read_tapes(archive, "cue_count__frozen__training", selection)
    other = read_tapes(archive, "pair_count__frozen__training", selection)
    for key in TAPE_FIELDS:
        np.testing.assert_array_equal(shared[key], other[key], err_msg=f"Frozen warm-up {key}")
    exposure = replay_tapes(shared, archive["training_starts"][selection],
                            archive["training_uniforms"][selection], layout, destinations)
    hashes = {}
    for encoder in ENCODERS:
        expected = weights(archive, f"{encoder}__joint__checkpoint_{warmup}", "rnn", RNN)
        for checkpoint in checkpoints:
            prefix = f"{encoder}__frozen__checkpoint_{checkpoint}"
            actual = weights(archive, prefix, "rnn", RNN)
            for name in RNN:
                np.testing.assert_array_equal(actual[name], expected[name], err_msg=f"{prefix} {name}")
        digest = hashlib.sha256()
        for name, value in expected.items():
            digest.update(name.encode("ascii"))
            digest.update(value.astype("<f8", copy=False).tobytes())
        hashes[encoder] = digest.hexdigest()
    return {"episodes": exposure["episodes"], "transitions": exposure["transitions"],
            "verified_frozen_checkpoints": list(checkpoints), "warmup_rnn_sha256": hashes}


def arm_metrics(probabilities, cue_prediction, current_cue, matches):
    measures = {"cue_accuracy": float(100 * np.mean(cue_prediction == current_cue))}
    for match, (count, weighted) in matches.items():
        measures.update({f"{match}/{name}": pair_score(probability, count, weighted)
                         for name, probability in zip(MEASURES, probabilities, strict=True)})
    require(all(np.isfinite(value) and abs(value) <= 100 + 1e-10 for value in measures.values()),
            "Invalid metric")
    return measures


def smoke_checks(groups, optimal, probabilities):
    # Match the grouped estimator against direct pairs in actual test histories.
    selection = slice(256)
    for group in groups.values():
        sample_group, sample_optimal = group[selection], optimal[selection]
        count, weighted = pair_weights(sample_group, sample_optimal)
        require(count > 0, "No matching pairs in explicit smoke subset")
        for probability in probabilities:
            sample_probability = probability[selection]
            expected_count, expected = explicit_pairs(sample_group, sample_optimal, sample_probability)
            require(count == expected_count, "Explicit matched pair count differs")
            np.testing.assert_allclose(pair_score(sample_probability, count, weighted), expected,
                                       atol=1e-11, rtol=0)


def analyze_seed(source, out, seed, checkpoints, size, smoke):
    archive_path = source / str(seed) / "arrays.npz"
    archive_hash = sha256(archive_path)
    geometry, cell_optimal = grid()
    with np.load(archive_path, allow_pickle=False) as archive:
        layout, destinations = archive["layout"], archive["destinations"]
        require(layout.shape == (SIDE * SIDE,) and layout.dtype == np.uint8, "Malformed layout")
        np.testing.assert_array_equal(np.bincount(layout), np.full(CUES, SIDE))
        np.testing.assert_array_equal(destinations, geometry)
        exposure = verify_frozen(archive, checkpoints, layout, destinations)

        fit_cells, fit_actions, fit_ids, fit_sampling = sample_bank(seed, 0, size, destinations, set())
        test_cells, test_actions, test_ids, test_sampling = sample_bank(seed, 1, size, destinations, fit_ids)
        require(fit_ids.isdisjoint(test_ids), "Fit/test trajectory overlap")
        fit_cues, test_cues = layout[fit_cells], layout[test_cells]
        fit_optimal, test_optimal = cell_optimal[fit_cells[:, -1]], cell_optimal[test_cells[:, -1]]
        require(fit_optimal.any(axis=1).all() and test_optimal.any(axis=1).all(), "Empty optimal action set")
        last_token = ACTIONS * test_cues[:, -2].astype(int) + test_actions[:, -1]
        current_cue = test_cues[:, -1]
        groups = dict(zip(MATCHES, (last_token, CUES * last_token + current_cue), strict=True))
        matches = {name: pair_weights(group, test_optimal) for name, group in groups.items()}
        require(0 < matches[MATCHES[1]][0] <= matches[MATCHES[0]][0], "Missing matches or improper subset")
        if smoke:
            # This policy uses only the last token and shares the actor's four actions.
            lookup_only = IDENTITY[last_token % ACTIONS]
            for count, weighted in matches.values():
                require(pair_score(lookup_only, count, weighted) == 0, "Nonzero last-token-only control")

        saved = {"layout": layout, "destinations": destinations, "fit_cells": fit_cells,
                 "fit_actions": fit_actions, "test_cells": test_cells, "test_actions": test_actions,
                 "test_optimal": test_optimal, "arm_names": np.array(ARMS)}
        predictions = {key: [] for key in ("cue_prediction", "actor_probability", "decoder_hidden_action",
                                          "decoder_hidden_cue_action")}
        arm_results, diagnostics = {}, {}
        checkpoint = checkpoints[-1]
        evaluation = slice(None) if smoke else slice(1)
        starts = archive["evaluation_starts"][evaluation]
        uniforms = archive["evaluation_uniforms"][evaluation]
        for arm in ARMS:
            encoder = arm.split("__")[0]
            prefix = f"{arm}__checkpoint_{checkpoint}"
            lookup = archive[f"lookup_{encoder}"]
            require(lookup.shape == (CUES, ACTIONS, INPUT) and lookup.dtype == np.float64 and
                    np.isfinite(lookup).all(), "Malformed feature lookup")
            rnn, actor = weights(archive, prefix, "rnn", RNN), weights(archive, prefix, "actor", ACTOR)
            replay = replay_tapes(read_tapes(archive, prefix, evaluation), starts, uniforms, layout,
                                  destinations, (lookup, rnn, actor), smoke)
            fit_hidden = encode(fit_cues, fit_actions, lookup, rnn)
            test_hidden = encode(test_cues, test_actions, lookup, rnn)
            cue_logits = test_hidden @ rnn["Wy"].T + rnn["by"]
            actor_probs = actor_probability(test_hidden, actor)
            cue_prediction = cue_logits.argmax(axis=1).astype(np.uint8)
            require(np.isfinite(cue_logits).all() and np.isfinite(actor_probs).all(), "Nonfinite inference")
            np.testing.assert_allclose(actor_probs.sum(axis=1), 1, atol=1e-14, rtol=0)
            if smoke:
                require(replay["wrong_clock_decisions"] > 0, "Archived replay did not distinguish actor timing")
                rows = slice(32)
                reference = [scalar_inference(cues, actions, lookup, rnn, actor)
                             for cues, actions in zip(test_cues[rows], test_actions[rows], strict=True)]
                for batch, scalar in zip((test_hidden, actor_probs, cue_logits), zip(*reference), strict=True):
                    np.testing.assert_allclose(batch[rows], scalar, atol=1e-11, rtol=0)
                replay["scalar_comparison_paths"] = len(reference)
            decoder_args = (fit_hidden, test_hidden, fit_cues[:, -1], current_cue, fit_optimal)
            hidden_action, hidden_fit = decode(*decoder_args, with_cue=False)
            hidden_cue_action, hidden_cue_fit = decode(*decoder_args, with_cue=True)
            probabilities = (actor_probs, IDENTITY[hidden_action], IDENTITY[hidden_cue_action])
            if smoke:
                smoke_checks(groups, test_optimal, probabilities)
            arm_results[arm] = arm_metrics(probabilities, cue_prediction, current_cue, matches)
            diagnostics[arm] = {"replay": replay, "decoder_hidden": hidden_fit, "decoder_hidden_cue": hidden_cue_fit}
            rows_to_save = (cue_prediction, actor_probs, hidden_action, hidden_cue_action)
            for values, rows in zip(predictions.values(), rows_to_save, strict=True):
                values.append(rows)

    saved.update({key: np.stack(values) for key, values in predictions.items()})
    output_path = out / f"{seed}.npz"
    np.savez_compressed(output_path, **saved)
    with np.load(output_path, allow_pickle=False) as readback:
        require(set(readback.files) == set(saved), "Saved audit schema mismatch")
        for name, value in saved.items():
            np.testing.assert_array_equal(readback[name], value, err_msg=f"Saved audit field {name}")
    paired = {regime: {key: value - arm_results[f"cue_count__{regime}"][key]
                       for key, value in arm_results[f"pair_count__{regime}"].items()}
              for regime in REGIMES}
    return {"seed": seed, "analyzed_input_sha256": archive_hash, "audit_sha256": sha256(output_path),
            "common_frozen_warmup": exposure, "bank_sampling": {"fit": fit_sampling, "test": test_sampling},
            "pairs": {key: value[0] for key, value in matches.items()},
            "arms": arm_results, "pair_minus_cue": paired, "diagnostics": diagnostics}


def summarize(layout_results, field, groups, smoke):
    def estimate(values):
        mean = float(np.mean(values))
        summary = {"mean": mean}
        if not smoke:
            require(len(values) == 16, "Student interval requires complete layout panel")
            margin = float(T95 * np.std(values, ddof=1) / np.sqrt(len(values)))
            summary["ci95"] = [mean - margin, mean + margin]
        return summary

    return {group: {measure: estimate([row[field][group][measure] for row in layout_results])
                    for measure in layout_results[0][field][group]}
            for group in groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", choices=DESIGNS)
    parser.add_argument("--source", required=True, type=Path, help="Root of archived seed directories")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    seeds, checkpoints, size = DESIGNS[args.design]
    smoke = args.design == "smoke"
    source, out = args.source.resolve(), args.out.resolve()
    require(not out.is_relative_to(source), "Output directory would write within archived inputs")
    for seed in seeds:
        require((source / str(seed) / "arrays.npz").is_file(), f"Missing archive for seed {seed}")
    out.mkdir()
    start = time.process_time()
    results = [analyze_seed(source, out, seed, checkpoints, size, smoke) for seed in seeds]
    payload = {
        "protocol": PROTOCOL, "design": args.design, "python": platform.python_version(), "numpy": np.__version__,
        "script_sha256": sha256(Path(__file__)), "cpu_seconds": time.process_time() - start,
        "checkpoint": checkpoints[-1], "histories_per_bank": size, "walk_steps": STEPS, "goal_cell": GOAL,
        "interval_unit": "layout", "units": "percent or percentage points",
        "results": results, "arm_summary": summarize(results, "arms", ARMS, smoke),
        "paired_summary": summarize(results, "pair_minus_cue", REGIMES, smoke),
    }
    if smoke:
        payload["smoke_checks"] = {"last_token_only_score": 0, "explicit_pairs": "matched"}
    summary_path = out / "results.json"
    summary_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    require(json.loads(summary_path.read_text(encoding="utf-8")) == payload, "Summary readback mismatch")
    print(f"{PROTOCOL} {args.design}: wrote and checked {len(results)} layout records")


if __name__ == "__main__":
    main()
