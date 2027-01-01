"""Parameterized single-agent harness for protocol tuned-navigation-v1.

This module imports the archived study code from a sibling ``archived/``
directory (a byte-identical copy of ``csr_revision/intake/study/code``) and
reuses its functions and compiled kernels. The archived files are never
modified. The default configuration column reproduces the archived joint-mode
settings bit-exactly: on the default path the archived schedule expressions
are called verbatim, and every other parameterized expression is written so
that equal parameter values give equal floating-point operations. Gamma stays
0.99 and the C++ kernels stay untouched, per protocol Sections 2 and 4.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ARCHIVED = Path(__file__).resolve().parent / "archived"
if str(ARCHIVED) not in sys.path:
    sys.path.insert(0, str(ARCHIVED))

import numpy as np

import prototype_control as pc
import prototype_transfer as legacy
import transfer_assay as transfer


GOAL, HORIZON, EVALUATIONS, PROBES = pc.GOAL, pc.HORIZON, pc.EVALUATIONS, pc.PROBES
GAMMA = pc.GAMMA
TRACE = pc.TRACE
BATCH_DEFAULT = pc.BATCH
TAPE_FIELDS = pc.TAPE_FIELDS
ENCODERS = pc.ENCODERS
HEAD_NAMES = pc.HEAD_NAMES
PHASE = pc.PHASE
PARAM_NAMES = ("lr_head", "lr_decay", "entropy_start", "entropy_floor",
               "entropy_decay_episodes", "gae_lambda", "batch_episodes",
               "critic_lr_mult", "rnn_rate_mult", "window_length")
BOUNDS = {
    "lr_head": (1e-4, 1e-2, "log"),
    "lr_decay": (0.90, 1.0, "uniform"),
    "entropy_start": (0.0, 0.8, "uniform"),
    "entropy_floor": (0.0, 0.2, "uniform"),
    "entropy_decay_episodes": (500, 4800, "int"),
    "gae_lambda": (0.80, 1.0, "uniform"),
    "critic_lr_mult": (0.25, 4.0, "log"),
    "rnn_rate_mult": (0.25, 4.0, "log"),
}
CATEGORICAL = {"batch_episodes": (10, 25, 50, 100), "window_length": (3, 5, 9, 15, 25)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class TunedConfig:
    """The ten protocol hyperparameters with the archived defaults."""

    lr_head: float = 1e-3
    lr_decay: float = 0.975
    entropy_start: float = 0.3
    entropy_floor: float = 0.05
    entropy_decay_episodes: int = 2000
    gae_lambda: float = 0.95
    batch_episodes: int = 25
    critic_lr_mult: float = 1.0
    rnn_rate_mult: float = 1.0
    window_length: int = 5

    def __post_init__(self):
        for name, (low, high, kind) in BOUNDS.items():
            value = getattr(self, name)
            require(np.isfinite(value), f"{name} must be finite")
            if kind == "int":
                require(isinstance(value, int) and not isinstance(value, bool) and
                        low <= value <= high, f"{name}={value} outside [{low}, {high}]")
            else:
                require(low <= value <= high, f"{name}={value} outside [{low}, {high}]")
        for name, values in CATEGORICAL.items():
            require(getattr(self, name) in values,
                    f"{name}={getattr(self, name)} outside {values}")

    def to_params(self):
        return {name: getattr(self, name) for name in PARAM_NAMES}

    @classmethod
    def from_params(cls, params):
        require(set(params) == set(PARAM_NAMES), f"Parameter set mismatch: {sorted(params)}")
        coerced = dict(params)
        for name in ("entropy_decay_episodes", "batch_episodes", "window_length"):
            coerced[name] = int(coerced[name])
        for name in ("lr_head", "lr_decay", "entropy_start", "entropy_floor",
                     "gae_lambda", "critic_lr_mult", "rnn_rate_mult"):
            coerced[name] = float(coerced[name])
        return cls(**coerced)

    @property
    def archived_head_schedule(self):
        """True when the schedule parameters equal the archived settings exactly.

        On this column the archived ``prototype_control.head_schedule`` is
        called verbatim so the entropy coefficient and learning rate are the
        archived floating-point expressions, bit for bit.
        """
        return (self.lr_head == 1e-3 and self.lr_decay == 0.975 and
                self.entropy_start == 0.3 and self.entropy_floor == 0.05 and
                self.entropy_decay_episodes == 2000 and self.batch_episodes == BATCH_DEFAULT)


DEFAULT = TunedConfig()


def head_schedule(update, cfg):
    """Protocol Section 4 schedule: actor rate, critic rate, entropy coefficient."""
    if cfg.archived_head_schedule:
        rate, entropy = pc.head_schedule(update)
    else:
        rate = cfg.lr_head * cfg.lr_decay ** ((update - 1) // 25)
        slope = (cfg.entropy_start - cfg.entropy_floor) / cfg.entropy_decay_episodes
        entropy = max(cfg.entropy_floor, cfg.entropy_start - slope * cfg.batch_episodes * update)
    return rate, rate * cfg.critic_lr_mult, entropy


def fit_rate(episode, cfg):
    """Predictor rate on episode ``episode`` (protocol Section 4)."""
    require(episode >= 1, "Learning schedule starts with episode one")
    if cfg.rnn_rate_mult == 1.0:
        return legacy.fit_rate(episode)
    return cfg.rnn_rate_mult * legacy.RATE * .975 ** ((episode - 1) // 25)


def gae_lambda(rewards, values, decay):
    """Verbatim archived GAE loop with the decay read from the argument.

    At ``decay == pc.TRACE`` the archived ``pc.gae`` is used instead (see
    ``optimize``); this copy exists only for tuned decays.
    """
    advantages = np.empty_like(rewards)
    returns = np.empty_like(rewards)
    running_advantage, running_return, next_value = 0., 0., 0.
    for step in range(len(rewards) - 1, -1, -1):
        delta = rewards[step] + GAMMA * next_value - values[step]
        running_advantage = delta + GAMMA * decay * running_advantage
        running_return = rewards[step] + GAMMA * running_return
        advantages[step], returns[step] = running_advantage, running_return
        next_value = values[step]
    return advantages, returns


def optimize(batch, actor, critic, actor_optimizer, critic_optimizer, number, cfg):
    """Archived joint-mode update with the parameterized schedules.

    This is the archived ``prototype_control.optimize`` with two changes:
    the head schedule comes from :func:`head_schedule` (adding the critic
    multiplier), and GAE decay comes from the config. Every other expression,
    including the saved-logit consistency assert, is the archived code path.
    At the default column all computed values are bitwise identical to the
    archived call.
    """
    states = np.concatenate([episode["states"] for episode in batch])
    actions = np.concatenate([episode["actions"] for episode in batch])
    stored_logits = np.concatenate([episode["logits"] for episode in batch])
    current_logits = pc.forward(states, actor)[0]
    np.testing.assert_allclose(current_logits, stored_logits, atol=1e-10, rtol=0.)
    values = pc.forward(states, critic)[0][:, 0]
    offset, advantages, targets = 0, [], []
    if cfg.gae_lambda == pc.TRACE:
        gae_fn = pc.gae
    else:
        decay = cfg.gae_lambda

        def gae_fn(rewards, values_):
            return gae_lambda(rewards, values_, decay)

    for episode in batch:
        rewards = episode["rewards"]
        stop = offset + len(rewards)
        advantage, target = gae_fn(rewards, values[offset:stop])
        advantages.append(advantage)
        targets.append(target)
        offset = stop
    advantage, mean, sd = pc.standardize(np.concatenate(advantages))
    learning_rate, critic_rate, entropy_coefficient = head_schedule(number, cfg)
    actor_loss, entropy, actor_grads = pc.actor_objective(states, actions, advantage, actor,
                                                          entropy_coefficient)
    critic_loss, critic_grads = pc.critic_objective(states, np.concatenate(targets), critic)
    actor_norm, actor_norm_clipped = actor_optimizer.update(actor, actor_grads, number, learning_rate)
    critic_norm, critic_norm_clipped = critic_optimizer.update(critic, critic_grads, number, critic_rate)
    return {
        "update": number, "transitions": len(states), "episode_count": len(batch),
        "learning_rate": learning_rate, "critic_learning_rate": critic_rate,
        "entropy_coefficient": entropy_coefficient,
        "actor_loss": actor_loss, "critic_loss": critic_loss, "entropy": entropy,
        "actor_gradient_norm": actor_norm, "critic_gradient_norm": critic_norm,
        "actor_clipped_norm": actor_norm_clipped, "critic_clipped_norm": critic_norm_clipped,
        "mean_advantage": mean, "sample_sd_advantage": sd,
        "max_saved_logit_error": float(np.max(np.abs(current_logits - stored_logits))),
    }


def run_tuned(acting, supervised, arrays, encoder, warmup, checkpoints, episodes, tables,
              rnn_start, actor_start, critic_start, cfg, *,
              array_prefix=None, store_checkpoints=False, store_training=False,
              store_final_tapes=True):
    """Joint-mode training loop, parameterized; archived ``run_arm`` order kept.

    The loop is the archived joint branch of ``prototype_control.run_arm``:
    same episode order, uniform warm-up, supervised replay of every episode,
    complete-episode batches, per-checkpoint evaluation on the 198 test trips
    plus the 48 prediction probes. ``warmup`` and ``episodes`` are explicit
    so engineering budgets can differ from the checkpoint list. Stored arrays
    use ``array_prefix`` (default ``{encoder}``; equivalence passes the
    archived arm label ``{encoder}__joint`` so names match archived archives).
    The final checkpoint's trip tapes are stored under the prefix when
    ``store_final_tapes`` is set. A partial trailing batch is allowed only
    when the episode budget is not divisible by the batch size.
    """
    prefix = array_prefix or encoder
    require(warmup >= 1 and episodes >= warmup, "Invalid warm-up or episode budget")
    require(list(checkpoints) == sorted(set(checkpoints)) and
            all(1 <= step <= episodes for step in checkpoints),
            "Checkpoints must be unique, sorted, and within the budget")
    table = tables[encoder]
    recurrent = transfer.copy_weights(rnn_start)
    actor, critic = pc.copy_head(actor_start), pc.copy_head(critic_start)
    tapes = pc.empty_tapes(episodes)
    actor_optimizer, critic_optimizer = pc.Adam(actor), pc.Adam(critic)
    batch, updates, scores = [], [], {}
    supervised_count = 0
    costs = dict.fromkeys(("acting_warmup", "acting_policy", "supervised_warmup",
                           "supervised_policy", "heads", "evaluation"), 0.)
    wall_started = time.monotonic()
    final_tapes = None
    for index in range(episodes):
        step = index + 1
        phase = "warmup" if step <= warmup else "policy"
        started = time.process_time()
        episode = pc.control_episode(acting, arrays, "training", index, table, recurrent, actor,
                                     uniform=step <= warmup)
        pc.record(tapes, index, episode)
        costs[f"acting_{phase}"] += time.process_time() - started
        started = time.process_time()
        supervised(episode["obs"], episode["actions"], table, recurrent, fit_rate(step, cfg))
        supervised_count += len(episode["actions"])
        costs[f"supervised_{phase}"] += time.process_time() - started
        if step > warmup:
            batch.append(episode)
            if len(batch) == cfg.batch_episodes:
                started = time.process_time()
                update = optimize(batch, actor, critic, actor_optimizer, critic_optimizer,
                                  len(updates) + 1, cfg)
                updates.append({"first_episode": step + 1 - cfg.batch_episodes,
                                "last_episode": step, **update})
                batch.clear()
                costs["heads"] += time.process_time() - started
        if step in checkpoints:
            started = time.process_time()
            outcomes = pc.evaluate(acting, arrays, table, recurrent, actor)
            prediction, probe = transfer.evaluate(supervised,
                                                  (arrays["probe_cues"], arrays["probe_actions"]),
                                                  table, recurrent)
            tape_prefix = f"{prefix}__checkpoint_{step}"
            scores[str(step)] = {"control": pc.metrics(outcomes), "prediction": prediction}
            if store_checkpoints:
                pc.store_tapes(arrays, tape_prefix, outcomes)
                arrays[f"{tape_prefix}_probe_totals"] = probe
                pc.save_snapshot(arrays, tape_prefix, recurrent, actor, critic)
            if step == checkpoints[-1]:
                final_tapes = outcomes
            costs["evaluation"] += time.process_time() - started
    leftover = len(batch)
    divisible = (episodes - warmup) % cfg.batch_episodes == 0
    require(leftover == 0 or not divisible,
            "Partial trailing batch under a divisible budget")
    require(len(updates) == (episodes - warmup) // cfg.batch_episodes, "Wrong number of head updates")
    training = pc.training_metrics(tapes, warmup, supervised_count)
    if store_training:
        pc.store_tapes(arrays, f"{prefix}__training", tapes)
    if store_final_tapes and final_tapes is not None:
        pc.store_tapes(arrays, f"{prefix}__final", final_tapes)
    return {
        "encoder": encoder, "config": cfg.to_params(), "warmup": warmup,
        "checkpoints": [int(step) for step in checkpoints], "episodes": int(episodes),
        "scores": scores, "training": training, "updates": updates,
        "leftover_policy_episodes": int(leftover), "cpu_seconds": costs,
        "wall_seconds": time.monotonic() - wall_started,
        "final_weight_hashes": {"rnn": legacy.weights_hash(recurrent),
                                "actor": legacy.weights_hash(actor),
                                "critic": legacy.weights_hash(critic)},
    }


def environment_fields(invocation):
    threads = {key: os.environ.get(key) for key in pc.THREADS}
    require(set(threads.values()) == {"1"}, "Set each numerical library to one thread")
    return {
        "python": __import__("platform").python_version(),
        "numpy": np.__version__,
        "platform": __import__("platform").platform(),
        "hostname": __import__("platform").node(),
        "machine": __import__("platform").machine(),
        "threads": threads,
        "invocation": list(invocation),
    }
