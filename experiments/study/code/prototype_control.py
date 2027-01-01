"""Concurrent prototype-style prediction and goal-directed control."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np

from assay import grid
import prototype_transfer as legacy
import transfer_assay as transfer


VERSION = "prototype-control-v1"
PROTOCOL_SHA = "71c25f3266e1c8103eac2bc9f8905cbc6c20cf354b59e12eeb50fdd0fa669558"
ROOT = Path(__file__).resolve().parent
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
SOURCE_FILES = (*transfer.SOURCE_FILES, "prototype_transfer.py",
                "prototype_control.py", "prototype_control.cpp", "prototype_control_analysis.py",
                "reviews/prototype-control-v1.md")
PHASE = "prototype_control"
GOAL, HORIZON, EVALUATIONS, PROBES = 54, 100, 198, 48
GAMMA, TRACE, BATCH, BIN = .99, .95, 25, 250
HEAD_NAMES = ("W1", "b1", "W2", "b2")
ENCODERS = legacy.ARMS[:8]
FROZEN_ENCODERS = ("cue_count", "pair_count", "shuffled_pair_count", "gaussian_norm_matched")
ARMS = tuple(f"{name}__joint" for name in ENCODERS) + tuple(f"{name}__frozen" for name in FROZEN_ENCODERS)
DESIGNS = {
    "smoke": ((9900,), (4, 29, 54), ARMS),
    "timing": ((9900,), (200, 500), ("pair_count__joint",)),
    "full": (tuple(range(9910, 9926)), (200, 500, 1000, 2500, 5000), ARMS),
}
TAPE_FIELDS = ("actions", "steps", "hits", "returns", "collisions")
STREAMS = {
    "layout": "transfer.rng(seed, 'prototype_control', 'layout')",
    "encoder": "transfer.rng(seed, 'prototype_control', 'encoder')",
    "probe": "transfer.rng(seed, 'prototype_control', 'prediction_probe')",
    "lookups_and_rnn": "legacy.prototype_rng(seed, 'prototype_control', stream)",
    **{name: f"transfer.rng(seed, 'prototype_control', '{name}')" for name in
       ("training_starts", "training_uniforms", "evaluation_starts", "evaluation_uniforms", "actor", "critic")},
}


def specification(design):
    seeds, checkpoints, arms = DESIGNS[design]
    return {
        "seeds": list(seeds), "arms": list(arms), "checkpoints": list(checkpoints),
        "goal": GOAL, "horizon": HORIZON, "warmup_episodes": checkpoints[0], "episodes": checkpoints[-1],
        "batch_episodes": BATCH, "curve_bin_episodes": BIN, "evaluation_trips": EVALUATIONS,
        "forecast_paths": PROBES, "encoder_paths": legacy.ENCODER_PATHS, "window_length": 5,
        "window_stride": 1, "window_cap": legacy.CAP, "encoder_width": legacy.WIDTH,
        "head_width": legacy.HIDDEN, "indicators": [legacy.SYMBOLS, legacy.ACTION_DIM],
        "rnn": {"initialization": {"Wx_sd": 2 / (legacy.INPUT + legacy.HIDDEN),
                                   "Wh_sd": legacy.SMALL_REC_SD, "Wy_sd": 2 / (legacy.HIDDEN + legacy.SYMBOLS)},
                "rate": .004, "factor": .975, "period_episodes": 25, "trace_decay": .9,
                "temperature": 1., "supervised_update": "once after each eligible acting episode"},
        "heads": {"gamma": GAMMA, "gae_decay": TRACE, "advantage_ddof": 1, "advantage_epsilon": 1e-8,
                  "entropy_start": .3, "entropy_decay_per_episode": .000125, "entropy_min": .05,
                  "gradient_norm_cap": 1., "lr": .001, "lr_decay": .975, "lr_period_updates": 25,
                  "betas": [.9, .999], "adam_epsilon": 1e-8,
                  "initialization": "separate uniform draws +/- 1/sqrt(128), biases included",
                  "actor_input": "hidden state before the current cue-action pair"},
        "rewards": {"goal_entry": 1., "step": -.02, "wall_extra": -.10},
        "streams": STREAMS, "moves": [list(move) for move in legacy.MOVES],
        "dtype": "float64", "action_padding": 255,
    }


def rng(seed, stream):
    return transfer.rng(seed, PHASE, stream)


def build_acting(out):
    compiler = os.environ.get("CXX", "g++")
    command = [compiler, "-std=c++17", "-O3", "-march=native", "-fopenmp-simd", "-shared", "-fPIC",
               "prototype_control.cpp", "-o", "prototype_control.so"]
    started = time.monotonic()
    subprocess.run(command, cwd=out, check=True)
    return ActingKernel(out / "prototype_control.so"), command, time.monotonic() - started


class ActingKernel:
    def __init__(self, path):
        library = ctypes.CDLL(str(path.resolve()))
        self.episode = library.prototype_episode
        indices = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
        doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.episode.argtypes = (
            ctypes.c_int, indices, indices, doubles, ctypes.c_bool,
            *([doubles] * 10), doubles, indices, indices, doubles, indices, doubles,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        )
        self.episode.restype = ctypes.c_int

    def __call__(self, start, layout, destinations, uniforms, table, recurrent, actor,
                 *, uniform=False, audit=False):
        states = np.empty((HORIZON, legacy.HIDDEN))
        obs = np.empty(HORIZON + 1, dtype=np.uint8)
        actions = np.empty(HORIZON, dtype=np.uint8)
        rewards = np.empty(HORIZON)
        collisions = np.empty(HORIZON, dtype=np.uint8)
        totals = np.empty(2)
        probabilities = np.empty((HORIZON, legacy.ACTION_DIM)) if audit else None
        forecast = np.empty((HORIZON, legacy.SYMBOLS)) if audit else None
        logits = np.empty((HORIZON, legacy.ACTION_DIM)) if not uniform else None
        steps = self.episode(
            int(start), layout, destinations, uniforms, uniform, table,
            *(recurrent[name] for name in transfer.WEIGHT_NAMES), *(actor[name] for name in HEAD_NAMES),
            states, obs, actions, rewards, collisions, totals,
            probabilities.ctypes.data if audit else None, forecast.ctypes.data if audit else None,
            logits.ctypes.data if logits is not None else None,
        )
        transfer.require(1 <= steps <= HORIZON and np.isfinite(totals).all() and
                         np.isfinite(states[:steps]).all(), "Invalid acting episode")
        transfer.require(not states[0].any(), "Nonzero first pre-action state")
        episode = {"states": states[:steps], "obs": obs[:steps + 1], "actions": actions[:steps],
                   "rewards": rewards[:steps], "collisions": collisions[:steps], "prediction": totals}
        if logits is not None:
            episode["logits"] = logits[:steps]
        if audit:
            episode.update(actor_probabilities=probabilities[:steps], cue_probabilities=forecast[:steps])
        return episode


def initial_head(seed, name, outputs):
    random = rng(seed, name)
    bound = 1 / np.sqrt(legacy.HIDDEN)
    shapes = ((legacy.HIDDEN, legacy.HIDDEN), (legacy.HIDDEN,),
              (outputs, legacy.HIDDEN), (outputs,))
    return {key: random.uniform(-bound, bound, size=shape) for key, shape in zip(HEAD_NAMES, shapes)}


def copy_head(head):
    return {name: arr.copy() for name, arr in head.items()}


def forward(states, head):
    preactivation = states @ head["W1"].T + head["b1"]
    middle = np.maximum(0., preactivation)
    return middle @ head["W2"].T + head["b2"], middle


def log_softmax(logits):
    centered = logits - np.max(logits, axis=-1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=-1, keepdims=True))


def gae(rewards, values):
    advantages = np.empty_like(rewards)
    returns = np.empty_like(rewards)
    running_advantage, running_return, next_value = 0., 0., 0.
    for step in range(len(rewards) - 1, -1, -1):
        delta = rewards[step] + GAMMA * next_value - values[step]
        running_advantage = delta + GAMMA * TRACE * running_advantage
        running_return = rewards[step] + GAMMA * running_return
        advantages[step], returns[step] = running_advantage, running_return
        next_value = values[step]
    return advantages, returns


def standardize(raw):
    transfer.require(len(raw) >= 2, "Sample standardization requires at least two transitions")
    deviation = float(raw.std(ddof=1))
    mean = float(raw.mean())
    return (raw - mean) / (deviation + 1e-8), mean, deviation


def gradient(head, delta, states, middle):
    hidden_delta = (delta @ head["W2"]) * (middle > 0)
    return {"W1": hidden_delta.T @ states, "b1": hidden_delta.sum(axis=0),
            "W2": delta.T @ middle, "b2": delta.sum(axis=0)}


def actor_objective(states, actions, advantages, head, coefficient):
    logits, middle = forward(states, head)
    log_probability = log_softmax(logits)
    probability = np.exp(log_probability)
    rows = np.arange(len(states))
    row_entropy = -(probability * log_probability).sum(axis=1)
    loss = -(log_probability[rows, actions] * advantages).mean() - coefficient * row_entropy.mean()
    delta = probability * advantages[:, None]
    delta[rows, actions] -= advantages
    delta += coefficient * probability * (log_probability + row_entropy[:, None])
    return float(loss), float(row_entropy.mean()), gradient(head, delta / len(states), states, middle)


def critic_objective(states, targets, head):
    values, middle = forward(states, head)
    residual = values[:, 0] - targets
    return float(np.mean(residual ** 2)), gradient(head, 2 * residual[:, None] / len(states), states, middle)


def head_schedule(update):
    return .001 * .975 ** ((update - 1) // 25), max(.05, .3 - .000125 * BATCH * update)


class Adam:
    def __init__(self, head):
        self.first = {name: np.zeros_like(value) for name, value in head.items()}
        self.second = copy_head(self.first)

    def update(self, head, grads, step, learning_rate):
        norm = float(np.sqrt(sum(np.square(value).sum() for value in grads.values())))
        transfer.require(np.isfinite(norm), "Nonfinite gradient")
        scale = 1. / max(1., norm)
        for key in HEAD_NAMES:
            grad = scale * grads[key]
            self.first[key] *= .9
            self.first[key] += .1 * grad
            self.second[key] *= .999
            self.second[key] += .001 * grad ** 2
            numerator = self.first[key] / (1 - .9 ** step)
            denominator = np.sqrt(self.second[key] / (1 - .999 ** step)) + 1e-8
            head[key] -= learning_rate * numerator / denominator
            transfer.require(np.isfinite(head[key]).all(), "Nonfinite head weights")
        return norm, norm * scale


def optimize(batch, actor, critic, actor_optimizer, critic_optimizer, number):
    states = np.concatenate([episode["states"] for episode in batch])
    actions = np.concatenate([episode["actions"] for episode in batch])
    stored_logits = np.concatenate([episode["logits"] for episode in batch])
    current_logits = forward(states, actor)[0]
    np.testing.assert_allclose(current_logits, stored_logits, atol=1e-10, rtol=0.)
    values = forward(states, critic)[0][:, 0]
    offset, advantages, targets = 0, [], []
    for episode in batch:
        rewards = episode["rewards"]
        stop = offset + len(rewards)
        advantage, target = gae(rewards, values[offset:stop])
        advantages.append(advantage)
        targets.append(target)
        offset = stop
    advantage, mean, sd = standardize(np.concatenate(advantages))
    learning_rate, entropy_coefficient = head_schedule(number)
    actor_loss, entropy, actor_grads = actor_objective(states, actions, advantage, actor, entropy_coefficient)
    critic_loss, critic_grads = critic_objective(states, np.concatenate(targets), critic)
    actor_norm, actor_norm_clipped = actor_optimizer.update(actor, actor_grads, number, learning_rate)
    critic_norm, critic_norm_clipped = critic_optimizer.update(critic, critic_grads, number, learning_rate)
    return {
        "update": number, "transitions": len(states), "episode_count": len(batch),
        "learning_rate": learning_rate, "entropy_coefficient": entropy_coefficient,
        "actor_loss": actor_loss, "critic_loss": critic_loss, "entropy": entropy,
        "actor_gradient_norm": actor_norm, "critic_gradient_norm": critic_norm,
        "actor_clipped_norm": actor_norm_clipped, "critic_clipped_norm": critic_norm_clipped,
        "mean_advantage": mean, "sample_sd_advantage": sd,
        "max_saved_logit_error": float(np.max(np.abs(current_logits - stored_logits))),
    }


def data_for(seed, episodes):
    destinations = np.ascontiguousarray(grid()[0], dtype=np.uint8)
    layout = transfer.sample_layout(seed, PHASE)
    arrays = {"layout": layout, "destinations": destinations}
    for split, stream, paths in (("encoder", "encoder", legacy.ENCODER_PATHS),
                                 ("probe", "prediction_probe", PROBES)):
        latent, cues, actions = transfer.sample_paths(seed, PHASE, stream, paths, layout, destinations)
        arrays.update({f"{split}_states": latent, f"{split}_cues": cues, f"{split}_actions": actions})
    non_goal = np.delete(np.arange(100, dtype=np.uint8), GOAL)
    arrays.update(
        training_starts=rng(seed, "training_starts").choice(non_goal, size=episodes),
        training_uniforms=rng(seed, "training_uniforms").random((episodes, HORIZON)),
        evaluation_starts=rng(seed, "evaluation_starts").permutation(np.repeat(non_goal, 2)),
        evaluation_uniforms=rng(seed, "evaluation_uniforms").random((EVALUATIONS, HORIZON)),
    )
    return arrays


def empty_tapes(count):
    return {"actions": np.full((count, HORIZON), 255, dtype=np.uint8),
            "steps": np.empty(count, dtype=np.uint8), "hits": np.empty(count, dtype=np.bool_),
            "returns": np.empty(count), "collisions": np.empty(count, dtype=np.uint8)}


def record(tapes, index, episode):
    steps = len(episode["actions"])
    tapes["actions"][index, :steps] = episode["actions"]
    tapes["steps"][index] = steps
    tapes["hits"][index] = episode["rewards"][-1] > 0
    tapes["returns"][index] = (GAMMA ** np.arange(steps)) @ episode["rewards"]
    tapes["collisions"][index] = episode["collisions"].sum()


def metrics(tapes):
    return {
        "episodes": len(tapes["steps"]), "mean_steps": float(tapes["steps"].mean()),
        "success": float(tapes["hits"].mean()), "discounted_return": float(tapes["returns"].mean()),
        "mean_collisions": float(tapes["collisions"].mean()), "hits": int(tapes["hits"].sum()),
        "transitions": int(tapes["steps"].sum()),
    }


def slice_tapes(tapes, span):
    return {name: array[span] for name, array in tapes.items()}


def store_tapes(arrays, prefix, tapes):
    arrays.update({f"{prefix}_{name}": value for name, value in tapes.items()})


def get_tapes(archive, prefix):
    return {name: archive[f"{prefix}_{name}"] for name in TAPE_FIELDS}


def control_episode(acting, data, split, index, table, recurrent, actor, *, uniform=False, audit=False):
    return acting(data[f"{split}_starts"][index], data["layout"], data["destinations"],
                  data[f"{split}_uniforms"][index], table, recurrent, actor, uniform=uniform, audit=audit)


def evaluate(acting, data, table, recurrent, actor, *, uniform=False):
    tapes = empty_tapes(EVALUATIONS)
    for index in range(EVALUATIONS):
        record(tapes, index, control_episode(acting, data, "evaluation", index, table, recurrent,
                                            actor, uniform=uniform))
    return tapes


def save_snapshot(arrays, prefix, recurrent, actor, critic):
    for group, weights in (("rnn", recurrent), ("actor", actor), ("critic", critic)):
        arrays.update({f"{prefix}__{group}_{name}": array.copy() for name, array in weights.items()})


def restore(archive, prefix, group):
    names = transfer.WEIGHT_NAMES if group == "rnn" else HEAD_NAMES
    return {name: archive[f"{prefix}__{group}_{name}"] for name in names}


def training_metrics(tapes, warmup, supervised):
    duration = len(tapes["steps"])
    return {
        "all": metrics(tapes), "warmup": metrics(slice_tapes(tapes, slice(warmup))),
        "policy_learning": metrics(slice_tapes(tapes, slice(warmup, None))),
        "supervised_transitions": supervised,
        "bins": [
            {"first_episode": start + 1, "last_episode": min(start + BIN, duration),
             "warmup_episodes": max(0, min(warmup, start + BIN) - start),
             **metrics(slice_tapes(tapes, slice(start, start + BIN)))}
            for start in range(0, duration, BIN)
        ],
    }


def run_arm(acting, supervised, arrays, arm, checkpoints, tables, rnn_start, actor_start, critic_start):
    encoder, mode = arm.split("__")
    table = tables[encoder]
    recurrent, actor, critic = transfer.copy_weights(rnn_start), copy_head(actor_start), copy_head(critic_start)
    warmup, duration = checkpoints[0], checkpoints[-1]
    tapes = empty_tapes(duration)
    actor_optimizer, critic_optimizer = Adam(actor), Adam(critic)
    batch, updates, scores = [], [], {}
    supervised_count = 0
    costs = dict.fromkeys(("acting_warmup", "acting_policy", "supervised_warmup",
                           "supervised_policy", "heads", "evaluation"), 0.)
    for index in range(duration):
        step = index + 1
        phase = "warmup" if step <= warmup else "policy"
        started = time.process_time()
        episode = control_episode(acting, arrays, "training", index, table, recurrent, actor,
                                  uniform=step <= warmup)
        record(tapes, index, episode)
        costs[f"acting_{phase}"] += time.process_time() - started
        if mode == "joint" or step <= warmup:
            started = time.process_time()
            supervised(episode["obs"], episode["actions"], table, recurrent, legacy.fit_rate(step))
            supervised_count += len(episode["actions"])
            costs[f"supervised_{phase}"] += time.process_time() - started
        if step > warmup:
            batch.append(episode)
            if len(batch) == BATCH:
                started = time.process_time()
                update = optimize(batch, actor, critic, actor_optimizer, critic_optimizer, len(updates) + 1)
                updates.append({"first_episode": step + 1 - BATCH, "last_episode": step, **update})
                batch.clear()
                costs["heads"] += time.process_time() - started
        if step in checkpoints:
            started = time.process_time()
            outcomes = evaluate(acting, arrays, table, recurrent, actor)
            prediction, probe = transfer.evaluate(supervised, (arrays["probe_cues"], arrays["probe_actions"]),
                                                  table, recurrent)
            prefix = f"{arm}__checkpoint_{step}"
            store_tapes(arrays, prefix, outcomes)
            arrays[f"{prefix}_probe_totals"] = probe
            scores[str(step)] = {"control": metrics(outcomes), "prediction": prediction}
            save_snapshot(arrays, prefix, recurrent, actor, critic)
            costs["evaluation"] += time.process_time() - started
    transfer.require(not batch and len(updates) == (duration - warmup) // BATCH, "Incomplete head training")
    store_tapes(arrays, f"{arm}__training", tapes)
    return {"encoder": encoder, "mode": mode, "checkpoints": scores,
            "training": training_metrics(tapes, warmup, supervised_count), "updates": updates,
            "cpu_seconds": costs}


def reference_act(start, data, uniforms, table, recurrent, actor):
    """Independent, scalar-loop scoring of one actual production-layout episode."""
    episodes = {name: [] for name in ("states", "obs", "actions", "rewards", "collisions", "logits",
                                      "actor_probabilities", "cue_probabilities")}
    states, cues = data["destinations"], data["layout"]
    hidden, cell = np.zeros(legacy.HIDDEN), int(start)
    totals = np.zeros(2)
    for uniform in uniforms:
        cue = cues[cell]
        hidden_actor = np.clip(actor["W1"] @ hidden + actor["b1"], 0, None)
        logits = actor["W2"] @ hidden_actor + actor["b2"]
        exp_logits = np.exp(logits - max(logits))
        policy = exp_logits / sum(exp_logits)
        action = int(np.searchsorted(np.cumsum(policy), uniform, side="right"))
        x = table[cue, action]
        next_hidden = np.tanh(recurrent["Wx"] @ x + recurrent["Wh"] @ hidden + recurrent["bh"])
        prediction = recurrent["Wy"] @ next_hidden + recurrent["by"]
        forecast = np.exp(prediction - max(prediction))
        forecast /= sum(forecast)
        next_cell = states[cell, action]
        arrival, wall = next_cell == GOAL, next_cell == cell
        totals += [-np.log(forecast[cues[next_cell]]), prediction.argmax() == cues[next_cell]]
        for name, value in (("states", hidden), ("obs", cue), ("actions", action),
                            ("rewards", float(arrival) - .02 - .1 * wall), ("collisions", wall),
                            ("logits", logits), ("actor_probabilities", policy),
                            ("cue_probabilities", forecast)):
            episodes[name].append(value)
        hidden, cell = next_hidden, next_cell
        if arrival:
            break
    episodes["obs"].append(cues[cell])
    return {"prediction": totals, **{name: np.array(values) for name, values in episodes.items()}}


def finite_difference(objective, head, grads, epsilon=1e-6):
    largest = 0.
    for name in HEAD_NAMES:
        candidates = np.unravel_index(np.argsort(np.abs(grads[name]), axis=None)[-3:], grads[name].shape)
        for index in zip(*candidates):
            plus, minus = copy_head(head), copy_head(head)
            plus[name][index] += epsilon
            minus[name][index] -= epsilon
            central = (objective(plus) - objective(minus)) / (2 * epsilon)
            error = abs(central - grads[name][index])
            largest = max(error, largest)
            np.testing.assert_allclose(central, grads[name][index], atol=2e-8, rtol=2e-6)
    return largest


def check_heads(seed, actor, critic):
    random = rng(seed, "engineering_head_reference")
    states = random.normal(0, .1, size=(5, legacy.HIDDEN))
    actions = np.array([3, 0, 1, 0, 2])
    rewards = np.array([-.12, -.02, .98, -.02, -.12])
    values = np.array([.2, -.15, .12, .005, .07])
    split = (slice(0, 1), slice(1, 5))
    for segment in split:
        observed, returns = gae(rewards[segment], values[segment])
        r, v = rewards[segment], values[segment]
        delta = r + .99 * np.r_[v[1:], 0.] - v
        reference_adv = [sum((.99 * .95) ** (k - j) * delta[k] for k in range(j, len(v)))
                         for j in range(len(v))]
        reference_return = [sum(.99 ** (k - j) * r[k] for k in range(j, len(v)))
                            for j in range(len(v))]
        np.testing.assert_allclose(observed, reference_adv, atol=1e-14)
        np.testing.assert_allclose(returns, reference_return, atol=1e-14)

    vector = np.array([-.8, -.02, .07, .19, .98])
    average = sum(vector) / len(vector)
    sample_sd = (sum((x - average) ** 2 for x in vector) / (len(vector) - 1)) ** .5
    advantage, mean, sd = standardize(vector)
    np.testing.assert_allclose([sample_sd, average], [sd, mean], atol=1e-15)
    np.testing.assert_allclose(advantage, (vector - average) / (sample_sd + 1e-8), atol=1e-15)
    np.testing.assert_array_equal(standardize(np.ones(3))[0], np.zeros(3))

    coefficient = .296875
    actor_loss, entropy, actor_grad = actor_objective(states, actions, advantage, actor, coefficient)
    targets = np.array([.2, -.03, .4, .45, -.2])
    critic_loss, critic_grad = critic_objective(states, targets, critic)
    policy_energies = np.maximum(0., states @ actor["W1"].T + actor["b1"]) @ actor["W2"].T + actor["b2"]
    raw = np.exp(policy_energies)
    probability = raw / raw.sum(axis=1, keepdims=True)
    reference_entropy = -float(np.mean(np.sum(probability * np.log(probability), axis=1)))
    np.testing.assert_allclose(entropy, reference_entropy, atol=1e-14)
    np.testing.assert_allclose(actor_loss,
                               -np.mean(np.log(probability[np.arange(len(states)), actions]) * advantage)
                               - coefficient * reference_entropy, atol=1e-14)
    actor_error = finite_difference(lambda head: actor_objective(states, actions, advantage, head, coefficient)[0],
                                    actor, actor_grad)
    critic_error = finite_difference(lambda head: critic_objective(states, targets, head)[0], critic, critic_grad)
    step_errors = {}
    for label, params, grads in (("actor", actor, actor_grad), ("critic", critic, critic_grad)):
        trained = copy_head(params)
        optimizer = Adam(trained)
        inflated = {name: 100. * value for name, value in grads.items()}
        reference_norm = np.linalg.norm(np.concatenate([g.ravel() for g in inflated.values()]))
        transfer.require(reference_norm > 1., "Engineering clipping case did not clip")
        original, clipped = optimizer.update(trained, inflated, 1, .001)
        np.testing.assert_allclose([original, clipped], [reference_norm, 1.], atol=1e-14)
        error = 0.
        for name in HEAD_NAMES:
            g = inflated[name] / reference_norm
            # At the first step, bias correction makes m_hat=g and v_hat=g*g.
            target = params[name] - .001 * g / (np.abs(g) + 1e-8)
            np.testing.assert_allclose(trained[name], target, atol=1e-14, rtol=0.)
            error = max(error, float(np.max(np.abs(trained[name] - target))))
        step_errors[label] = error
    return {"actor_finite_difference_max_abs": actor_error, "critic_finite_difference_max_abs": critic_error,
            "adam_step_max_abs": step_errors, "gae_direct_sums_and_one_step": True,
            "critic_mc_targets_and_one_step": True, "sample_sd_and_constant_advantage": True,
            "batch_entropy_reference": entropy, "batch_reference_actor_loss": actor_loss,
            "batch_reference_critic_loss": critic_loss, "forced_norm_clip": True}


def check_kernels(seed, acting, supervised, arrays, table, recurrent, actor):
    before = legacy.weights_hash(recurrent), legacy.weights_hash(actor)
    tape = arrays["training_uniforms"][0]
    episode = control_episode(acting, arrays, "training", 0, table, recurrent, actor, audit=True)
    alternate = reference_act(arrays["training_starts"][0], arrays, tape, table, recurrent, actor)
    errors = {}
    for field in ("actions", "obs", "collisions"):
        np.testing.assert_array_equal(episode[field], alternate[field])
    for field in ("states", "rewards", "prediction", "logits", "actor_probabilities", "cue_probabilities"):
        np.testing.assert_allclose(episode[field], alternate[field], atol=1e-11, rtol=0.)
        errors[field] = float(np.max(np.abs(episode[field] - alternate[field])))
    np.testing.assert_allclose(episode["actor_probabilities"].sum(axis=1), 1., atol=1e-14, rtol=0.)
    np.testing.assert_allclose(episode["cue_probabilities"].sum(axis=1), 1., atol=1e-14, rtol=0.)
    wall_tape = np.r_[np.full(96, .1), np.full(4, .3)]
    edge = acting(50, arrays["layout"], arrays["destinations"], wall_tape, table, recurrent, actor, uniform=True)
    np.testing.assert_array_equal(edge["actions"], np.r_[np.zeros(96), np.ones(4)])
    np.testing.assert_array_equal(edge["collisions"], np.r_[np.ones(96), np.zeros(4)])
    np.testing.assert_allclose(edge["rewards"], np.r_[np.full(96, -.12), np.full(3, -.02), .98],
                               atol=1e-15, rtol=0.)
    one = acting(53, arrays["layout"], arrays["destinations"], np.full(HORIZON, .3),
                 table, recurrent, actor, uniform=True)
    transfer.require(len(one["actions"]) == 1 and one["rewards"][0] == .98, "One-step goal misaligned")
    repeated = control_episode(acting, arrays, "training", 0, table, recurrent, actor, audit=True)
    for field in episode:
        np.testing.assert_array_equal(repeated[field], episode[field])
    transfer.require(before == (legacy.weights_hash(recurrent), legacy.weights_hash(actor)),
                     "Scoring altered RNN or actor")
    actual, expected = transfer.copy_weights(recurrent), transfer.copy_weights(recurrent)
    p_actual = supervised(episode["obs"], episode["actions"], table, actual, .004, predict=True)
    p_expected = transfer.reference_episode(episode["obs"], episode["actions"], table, expected, .004)
    np.testing.assert_allclose(p_actual, p_expected, atol=1e-11, rtol=0.)
    supervised_errors = {}
    for field in actual:
        np.testing.assert_allclose(actual[field], expected[field], atol=1e-11, rtol=0.)
        supervised_errors[field] = float(np.max(np.abs(actual[field] - expected[field])))
    return {"production_reference_steps": len(episode["actions"]), "production_reference_max_abs": errors,
            "replay_reference_max_abs": supervised_errors, "move_100_hit_with_96_wall_penalties": True,
            "one_move_goal": True, "first_decision_zero_and_reset_isolation": True, "scoring_unchanged": True}


def schedule_checks():
    updates = {index: head_schedule(index) for index in (1, 25, 26, 79, 80, 192)}
    transfer.require(updates[1] == (.001, .296875) and updates[25][0] == .001 and
                     updates[26][0] == .000975 and updates[79][1] > .05 and updates[80][1] == .05,
                     "Head schedule mismatch")
    episodes = legacy.check_rate()
    return {"rnn": episodes, "heads": {str(key): list(value) for key, value in updates.items()}}


def check_terminal_tape(tapes, starts, destinations):
    """Reconstruct terminal outcomes from only action codes, starts, and the simulator."""
    actions = tapes["actions"]
    count = len(starts)
    transfer.require(actions.shape == (count, HORIZON) and actions.dtype == np.uint8 and
                     np.all(starts != GOAL), "Invalid trip tape")
    live = np.ones(count, dtype=bool)
    states = starts.copy()
    steps = np.zeros(count, dtype=np.uint8)
    hits = np.zeros(count, dtype=bool)
    collisions = np.zeros(count, dtype=np.uint8)
    returns = np.zeros(count)
    for time_index in range(HORIZON):
        chosen = actions[:, time_index]
        transfer.require(np.all(chosen[~live] == 255) and np.all(chosen[live] < legacy.ACTION_DIM),
                         "Invalid action or padding in tape")
        next_states = destinations[states[live], chosen[live]]
        wall = next_states == states[live]
        goal = next_states == GOAL
        steps[live] += 1
        collisions[live] += wall
        hits[live] = goal
        returns[live] += GAMMA ** time_index * (goal.astype(np.float64) - .02 - .10 * wall)
        states[live] = next_states
        live[hits] = False
    for name, expected in (("steps", steps), ("hits", hits), ("collisions", collisions)):
        np.testing.assert_array_equal(tapes[name], expected)
    np.testing.assert_allclose(tapes["returns"], returns, atol=1e-13, rtol=0.)


def check_update_ledger(updates, training, warmup, duration):
    transfer.require(len(updates) == (duration - warmup) // BATCH, "Wrong number of updates")
    for step, update in enumerate(updates, 1):
        first, last = warmup + BATCH * (step - 1), warmup + BATCH * step
        lr, entropy_coefficient = head_schedule(step)
        transfer.require((update["update"], update["first_episode"], update["last_episode"],
                          update["episode_count"], update["transitions"]) ==
                         (step, first + 1, last, BATCH, int(training["steps"][first:last].sum())),
                         "Update batch exposure mismatch")
        transfer.require((update["learning_rate"], update["entropy_coefficient"]) == (lr, entropy_coefficient),
                         "Unexpected learning rate or entropy coefficient")
        transfer.require(all(np.isfinite(value) for value in update.values()) and
                         0 <= update["entropy"] <= np.log(4) + 1e-14 and
                         update["critic_loss"] >= 0 and update["sample_sd_advantage"] >= 0 and
                         0 <= update["max_saved_logit_error"] <= 1e-10,
                         "Malformed optimizer metrics")
        for group in ("actor", "critic"):
            np.testing.assert_allclose(update[f"{group}_clipped_norm"],
                                       min(1., update[f"{group}_gradient_norm"]), atol=1e-12, rtol=0.)


def source_hashes(base=ROOT):
    return {name: transfer.sha_file(base / name) for name in SOURCE_FILES}


def repository_provenance():
    command = ["git", "-C", str(ROOT)]
    commit = subprocess.run([*command, "rev-parse", "HEAD"], capture_output=True, text=True)
    if commit.returncode != 0:
        return {"commit": None, "source_status": None, "tracked_source_diff": None}
    status = subprocess.run([*command, "status", "--porcelain", "--untracked-files=all", "--", *SOURCE_FILES],
                            capture_output=True, text=True, check=True)
    diff = subprocess.run([*command, "diff", "--binary", "HEAD", "--", *SOURCE_FILES],
                          capture_output=True, text=True, check=True)
    return {"commit": commit.stdout.strip(), "source_status": status.stdout.splitlines(),
            "tracked_source_diff": diff.stdout}


def assert_tapes_equal(saved, actual):
    for name in TAPE_FIELDS:
        np.testing.assert_array_equal(saved[name], actual[name])


def assert_weights_equal(saved, actual):
    for name in saved:
        np.testing.assert_array_equal(saved[name], actual[name])


def check_archive(out, manifest):
    design, seed = manifest["design"], manifest["seed"]
    seeds, checkpoints, arm_names = DESIGNS[design]
    transfer.require(seed in seeds and manifest["version"] == VERSION and
                     manifest["config"] == specification(design), "Run specification mismatch")
    transfer.require(source_hashes(out) == manifest["source_hashes"] == source_hashes() and
                     manifest["source_hashes"]["reviews/prototype-control-v1.md"] == PROTOCOL_SHA,
                     "Source archive mismatch")
    transfer.require(set(manifest["artifact_hashes"]) ==
                     {"arrays.npz", "scores.json", "prototype_control.so", "transfer_kernel.so"},
                     "Artifact identity incomplete")
    for name, sha in manifest["artifact_hashes"].items():
        transfer.require(transfer.sha_file(out / name) == sha, f"Artifact mismatch: {name}")
    scores = json.loads((out / "scores.json").read_text())
    transfer.require((scores["version"], scores["design"], scores["seed"], scores["checkpoints"]) ==
                     (VERSION, design, seed, list(checkpoints)) and set(scores["arms"]) == set(arm_names),
                     "Score ledger mismatch")

    warmup, duration = checkpoints[0], checkpoints[-1]
    expected_data = data_for(seed, duration)
    layout, destinations = expected_data["layout"], expected_data["destinations"]
    np.testing.assert_array_equal(np.bincount(layout), np.full(legacy.SYMBOLS, 10))
    start_counts = np.bincount(expected_data["evaluation_starts"], minlength=100)
    np.testing.assert_array_equal(start_counts, np.where(np.arange(100) == GOAL, 0, 2))
    tables, features, encoding_checks = legacy.encode_layout(
        seed, PHASE, expected_data["encoder_cues"], expected_data["encoder_actions"], cue_length=5, pair_length=5,
    )
    transfer.require(scores["features"] == {arm: features[arm] for arm in ENCODERS} and
                     scores["encoding_checks"] == encoding_checks, "Encoder diagnostics mismatch")
    initial_actor, initial_critic = initial_head(seed, "actor", 4), initial_head(seed, "critic", 1)
    initial_rnn = legacy.initialize(seed, PHASE)
    acting, supervised = ActingKernel(out / "prototype_control.so"), transfer.Kernel(out / "transfer_kernel.so")
    with np.load(out / "arrays.npz", allow_pickle=False) as archive:
        for name, value in expected_data.items():
            np.testing.assert_array_equal(archive[name], value)
        for encoder in ENCODERS:
            np.testing.assert_array_equal(archive[f"lookup_{encoder}"], tables[encoder])
        for group, weights in (("actor", initial_actor), ("critic", initial_critic), ("rnn", initial_rnn)):
            assert_weights_equal(restore(archive, "initial", group), weights)
        uniform = get_tapes(archive, "uniform")
        check_terminal_tape(uniform, expected_data["evaluation_starts"], destinations)
        assert_tapes_equal(uniform, evaluate(acting, expected_data, tables["raw"], initial_rnn,
                                            initial_actor, uniform=True))
        transfer.require(scores["uniform"] == metrics(uniform), "Uniform summary mismatch")
        shared_warmup_actions = None
        for arm in arm_names:
            encoder, mode = arm.split("__")
            ledger = scores["arms"][arm]
            transfer.require((ledger["encoder"], ledger["mode"]) == (encoder, mode), "Wrong arm")
            training = get_tapes(archive, f"{arm}__training")
            check_terminal_tape(training, expected_data["training_starts"], destinations)
            trained_steps = training["steps"] if mode == "joint" else training["steps"][:warmup]
            transfer.require(ledger["training"] == training_metrics(training, warmup, int(trained_steps.sum())),
                             "Training summary mismatch")
            check_update_ledger(ledger["updates"], training, warmup, duration)
            if shared_warmup_actions is None:
                shared_warmup_actions = training["actions"][:warmup]
                expected_actions = (4 * expected_data["training_uniforms"][:warmup]).astype(np.uint8)
                valid = shared_warmup_actions != 255
                np.testing.assert_array_equal(shared_warmup_actions[valid], expected_actions[valid])
            np.testing.assert_array_equal(training["actions"][:warmup], shared_warmup_actions)
            for step in checkpoints:
                prefix = f"{arm}__checkpoint_{step}"
                policy = get_tapes(archive, prefix)
                check_terminal_tape(policy, expected_data["evaluation_starts"], destinations)
                prediction = archive[f"{prefix}_probe_totals"]
                transfer.require(prediction.shape == (PROBES, 2) and np.isfinite(prediction).all() and
                                 np.all(prediction[:, 0] >= 0) and
                                 np.all(prediction[:, 1] == np.floor(prediction[:, 1])) and
                                 np.all((prediction[:, 1] >= 0) & (prediction[:, 1] <= HORIZON)),
                                 "Malformed prediction outcome tape")
                expected = {"control": metrics(policy),
                            "prediction": transfer.scores_from_totals(prediction.sum(axis=0), PROBES * HORIZON)}
                transfer.require(ledger["checkpoints"][str(step)] == expected, "Checkpoint metrics mismatch")
                recurrent, actor, critic = (restore(archive, prefix, group) for group in ("rnn", "actor", "critic"))
                for weight in (*recurrent.values(), *actor.values(), *critic.values()):
                    transfer.require(np.isfinite(weight).all(), "Nonfinite checkpoint")
                if step == warmup:
                    assert_weights_equal(actor, initial_actor)
                    assert_weights_equal(critic, initial_critic)
                if mode == "frozen":
                    assert_weights_equal(recurrent, restore(archive, f"{encoder}__joint__checkpoint_{warmup}", "rnn"))
                hashes = [legacy.weights_hash(weights) for weights in (recurrent, actor, critic)]
                assert_tapes_equal(policy, evaluate(acting, expected_data, tables[encoder], recurrent, actor))
                _, reprobe = transfer.evaluate(supervised,
                    (expected_data["probe_cues"], expected_data["probe_actions"]), tables[encoder], recurrent)
                np.testing.assert_array_equal(prediction, reprobe)
                transfer.require(hashes == [legacy.weights_hash(weights) for weights in (recurrent, actor, critic)],
                                 "Evaluation changed network parameters")
    return scores


def report(out, emit=True):
    out = Path(out)
    manifest = json.loads((out / "manifest.json").read_text())
    scores = check_archive(out, manifest)
    if emit:
        print(json.dumps({"design": scores["design"], "seed": scores["seed"],
                          "agents": len(scores["arms"]), "verified": True}))
    return scores, manifest


def run(design, seed, out):
    seeds, checkpoints, arms = DESIGNS[design]
    transfer.require(seed in seeds, "Wrong seed split")
    threads = {key: os.environ.get(key) for key in THREADS}
    transfer.require(set(threads.values()) == {"1"}, "Set each numerical library to one thread")
    hashes = source_hashes()
    transfer.require(hashes["reviews/prototype-control-v1.md"] == PROTOCOL_SHA, "Unexpected protocol version")
    out.mkdir(parents=True)
    started, cpu_started = time.monotonic(), time.process_time()
    arrays, summaries = {}, {}
    legacy.log_event(out, "started", design=design, seed=seed, sources=hashes)
    try:
        for name in SOURCE_FILES:
            destination = out / name
            destination.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / name, destination)
        acting, acting_build, acting_build_wall = build_acting(out)
        started_kernel = time.monotonic()
        supervised, kernel_build, compiler = transfer.build_kernel(out)
        compile_wall = acting_build_wall + time.monotonic() - started_kernel
        arrays.update(data_for(seed, checkpoints[-1]))
        tables, features, encoding_checks = legacy.encode_layout(
            seed, PHASE, arrays["encoder_cues"], arrays["encoder_actions"], cue_length=5, pair_length=5,
        )
        arrays.update({f"lookup_{arm}": tables[arm] for arm in ENCODERS})
        recurrent = legacy.initialize(seed, PHASE)
        actor, critic = initial_head(seed, "actor", 4), initial_head(seed, "critic", 1)
        save_snapshot(arrays, "initial", recurrent, actor, critic)
        checks = {"schedules": schedule_checks(), "heads": check_heads(seed, actor, critic),
                  "kernels": check_kernels(seed, acting, supervised, arrays, tables["pair_count"],
                                           recurrent, actor)}
        uniform = evaluate(acting, arrays, tables["raw"], recurrent, actor, uniform=True)
        store_tapes(arrays, "uniform", uniform)
        for arm in arms:
            summaries[arm] = run_arm(acting, supervised, arrays, arm, checkpoints, tables, recurrent, actor, critic)
            legacy.log_event(out, "arm_complete", arm=arm, cpu_seconds=summaries[arm]["cpu_seconds"])
            print(f"{design} prototype control seed {seed} completed {arm}", flush=True)
        ledger = {"version": VERSION, "design": design, "seed": seed, "checkpoints": list(checkpoints),
                  "arms": summaries, "uniform": metrics(uniform), "checks": checks,
                  "features": {arm: features[arm] for arm in ENCODERS}, "encoding_checks": encoding_checks}
        transfer.dump(out / "scores.json", ledger)
        with (out / "arrays.npz").open("xb") as file:
            np.savez_compressed(file, **arrays)
        manifest = {
            "version": VERSION, "design": design, "seed": seed, "status": "verified",
            "config": specification(design), "source_hashes": hashes,
            "artifact_hashes": {name: transfer.sha_file(out / name)
                                for name in ("scores.json", "arrays.npz", "prototype_control.so", "transfer_kernel.so")},
            "invocation": [sys.executable, *sys.argv], "compiler_version": compiler,
            "repository": repository_provenance(),
            "build_commands": [acting_build, kernel_build], "compile_wall_seconds": compile_wall,
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "platform": platform.platform(), "machine": platform.machine(),
                            "hostname": platform.node(), "threads": threads},
            "readback": {"fit_control_and_eval_terminal_tapes": True, "checkpoint_probe_summaries": True,
                         "exact_policy_and_probe_replay_at_all_checkpoints": True,
                         "joint_frozen_and_warmup_pairing": True},
        }
        readback_started = time.process_time()
        check_archive(out, manifest)
        manifest.update(wall_seconds=time.monotonic() - started,
                        cpu_seconds_excluding_compiler=time.process_time() - cpu_started,
                        readback_cpu_seconds=time.process_time() - readback_started)
        legacy.log_event(out, "verified", design=design, seed=seed)
        transfer.dump(out / "manifest.partial.json", manifest)
        (out / "manifest.partial.json").rename(out / "manifest.json")
        print(json.dumps({"design": design, "seed": seed, "wall_seconds": manifest["wall_seconds"],
                          "verified": True}), flush=True)
    except (Exception, KeyboardInterrupt) as error:
        legacy.log_event(out, "failed", error_type=type(error).__name__, error=str(error), completed_arms=list(summaries))
        if arrays and not (out / "arrays.npz").exists():
            with (out / "partial.npz").open("xb") as file:
                np.savez_compressed(file, **arrays)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for design in DESIGNS:
        launch = sub.add_parser(design)
        launch.add_argument("--seed", required=True, type=int)
        launch.add_argument("--out", required=True, type=Path)
    reader = sub.add_parser("report")
    reader.add_argument("out", type=Path)
    opts = parser.parse_args()
    if opts.command == "report":
        report(opts.out)
    else:
        run(opts.command, opts.seed, opts.out)


if __name__ == "__main__":
    main()
