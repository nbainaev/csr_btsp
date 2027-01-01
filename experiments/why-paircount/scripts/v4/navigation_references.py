"""Part R2 of protocol why-paircount-v1 (amendments A6 and A7): navigation references
with limited memory. No training, NumPy only.

For each layout and k in {0, 1, 2, 3, inf} a deterministic reference policy makes the
198 evaluation trips from ``evaluation_starts`` (``prototype_control.data_for``), in the
recorded order, with the cap of 100 moves. A token at step s is (cue s, move s). At step
t the policy knows the current cue and the last k tokens (k = 0: the current cue only).
Its belief over the 100 cells, the goal included, starts uniform, is updated with the
cues of those tokens, each move shifting it deterministically (a blocked move leaves the
agent in place), and finally with the current cue. It takes the move that minimizes the
expected shortest-path distance to the goal after the move; ties go to the lowest move
index. T_k is the mean capped number of moves and S_k the share of trips that reach the
goal.

Checks (A6), evaluated before any result is read:
  * T_inf is not below the shortest-path floor of the layout (mean shortest-path
    distance over the 198 evaluation starts);
  * with a belief concentrated on one cell the move is a shortest-path move;
  * at the first step the policies with k >= 1 coincide with k = 0.
Internal checks added by the implementer:
  * the distance table equals a forward breadth-first distance and the deployed
    ``shortest_path_floor`` (500/99 moves over the 99 non-goal cells);
  * for a spread-out sample of trips the action sequence of the vectorized filter equals
    a slow enumeration over all start cells of the window, with exact integer weights.

Usage:
  navigation_references.py --code-root <deployed tree> --seeds 9910-9925
                            --out-dir <new directory> [--episodes 5000]
"""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

MEMORIES = (0, 1, 2, 3, None)          # None: unlimited memory
TIE_TOL = 1e-9


def first_min(values):
    """Lowest move index within TIE_TOL of the minimum, per row."""
    low = values.min(axis=-1, keepdims=True)
    return (values <= low + TIE_TOL * np.maximum(1.0, np.abs(low))).argmax(axis=-1)


def distances_to_goal(destinations, goal):
    """Fewest moves from every cell to the goal, breadth-first over reversed moves."""
    cells, moves = destinations.shape
    predecessors = [[] for _ in range(cells)]
    for cell in range(cells):
        for move in range(moves):
            arriving = int(destinations[cell, move])
            if arriving != cell:
                predecessors[arriving].append(cell)
    distance = np.full(cells, -1, dtype=np.int64)
    distance[goal] = 0
    queue = [goal]
    for cell in queue:
        for previous in predecessors[cell]:
            if distance[previous] < 0:
                distance[previous] = distance[cell] + 1
                queue.append(previous)
    if (distance < 0).any():
        raise ValueError("Goal unreachable from some cell")
    return distance


def forward_distances(destinations, goal):
    """Breadth-first distance from the goal following the moves (symmetric grid)."""
    distance = np.full(destinations.shape[0], -1, dtype=np.int64)
    distance[goal] = 0
    queue = [goal]
    for cell in queue:
        for move in range(destinations.shape[1]):
            arriving = int(destinations[cell, move])
            if distance[arriving] < 0:
                distance[arriving] = distance[cell] + 1
                queue.append(arriving)
    return distance


def shift_matrices(destinations):
    cells = np.arange(destinations.shape[0])
    matrices = np.zeros((destinations.shape[1], destinations.shape[0], destinations.shape[0]))
    for move in range(destinations.shape[1]):
        matrices[move, cells, destinations[:, move]] = 1.0
    return matrices


def shift(belief, moves, matrices):
    moved = np.empty_like(belief)
    for move in range(matrices.shape[0]):
        rows = moves == move
        if rows.any():
            moved[rows] = belief[rows] @ matrices[move]
    return moved


def simulate(layout, destinations, starts, distance, memory, goal, horizon):
    """The 198 trips of the reference policy with ``memory`` tokens (None: unlimited)."""
    cells_count = destinations.shape[0]
    after_move = distance[destinations]                 # distance of the arrival cell
    uniform = np.full((len(starts), cells_count), 1.0 / cells_count)
    emission = np.zeros((cells_count, int(layout.max()) + 1))
    emission[np.arange(cells_count), layout] = 1.0
    matrices = shift_matrices(destinations)
    ages = [None] if memory is None else list(range(memory + 1))
    cells = starts.astype(np.int64).copy()
    live = np.ones(len(starts), dtype=bool)
    steps = np.zeros(len(starts), dtype=np.int64)
    reached = np.zeros(len(starts), dtype=bool)
    beliefs, previous_moves, first_moves, actions = [None] * len(ages), None, None, []
    for step in range(horizon):
        mask = emission[:, layout[cells]].T
        current = []
        for index, age in enumerate(ages):
            if step == 0 or age == 0:
                prior = uniform
            else:
                prior = shift(beliefs[index if memory is None else index - 1],
                              previous_moves, matrices)
            raw = prior * mask
            total = raw.sum(axis=1)
            if not (total[live] > 0).all():
                raise ValueError("Observed cue has zero prior mass")
            # Trips that already ended are not updated: their belief is parked on the
            # uniform vector and never used again.
            post = np.divide(raw, total[:, None], out=np.zeros_like(raw),
                             where=total[:, None] > 0)
            post[~live] = uniform[0]
            current.append(post)
        beliefs = current
        moves = first_min(beliefs[-1] @ after_move)
        if step == 0:
            first_moves = moves.copy()
        actions.append(moves.copy())
        arriving = destinations[cells, moves]
        hit = arriving == goal
        steps += live
        reached |= hit & live
        cells = np.where(live, arriving, cells)
        live &= ~hit
        previous_moves = moves
        if not live.any():
            break
    return steps, reached, first_moves, np.array(actions)


def slow_trip(layout, destinations, distance, memory, start, goal, horizon):
    """One trip by enumeration over all start cells of the window (exact integer weights)."""
    cells = np.arange(layout.shape[0])
    cell, history, actions = int(start), [], []
    for _ in range(horizon):
        weight = np.ones(layout.shape[0], dtype=np.int64)
        window = history if memory is None else history[-memory:] if memory > 0 else []
        for cue, move in window:                         # cues of the last k tokens
            weight = weight * (layout[cells] == cue)
            gathered = np.zeros(layout.shape[0], dtype=np.int64)
            np.add.at(gathered, destinations[cells, move], weight)
            weight = gathered
        weight = weight * (layout[cells] == layout[cell])  # then the current cue
        if weight.sum() == 0:
            raise ValueError("Observed cue has zero prior mass (slow trip)")
        expected = [int(weight @ distance[destinations[:, move]]) for move in range(destinations.shape[1])]
        move = int(np.argmin(expected))                   # exact ties: lowest move index
        actions.append(move)
        history.append((int(layout[cell]), move))
        cell = int(destinations[cell, move])
        if cell == goal:
            return actions, True
    return actions, False


def navigation_for_layout(data, goal, horizon):
    layout, destinations = data["layout"].astype(np.int64), data["destinations"].astype(np.int64)
    starts = data["evaluation_starts"].astype(np.int64)
    distance = distances_to_goal(destinations, goal)
    after_move = distance[destinations]
    results, first, checks_per_memory = {}, {}, {}
    for memory in MEMORIES:
        steps, reached, first_moves, actions = simulate(layout, destinations, starts, distance,
                                                        memory, goal, horizon)
        results[memory] = (steps, reached, actions)
        first[memory] = first_moves
        # Slow enumeration on a spread-out sample of trips.
        compared, mismatch = 0, 0
        for trip in range(0, len(starts), 17):
            slow_actions, slow_reached = slow_trip(layout, destinations, distance, memory,
                                                   starts[trip], goal, horizon)
            fast = [int(move) for move in actions[:steps[trip], trip]]
            compared += 1
            if fast != slow_actions or bool(reached[trip]) != slow_reached:
                mismatch += 1
        checks_per_memory["inf" if memory is None else str(memory)] = {
            "trips_compared_with_enumeration": compared, "mismatches": mismatch}
    label = lambda memory: "inf" if memory is None else str(memory)   # noqa: E731
    row = {"seed": int(data["seed"]), "floor_moves": float(distance[starts].mean())}
    for memory in MEMORIES:
        steps, reached = results[memory][0], results[memory][1]
        row[f"T{label(memory)}"] = float(steps.mean())
        row[f"S{label(memory)}"] = float(reached.mean())
        row[f"not_reached{label(memory)}"] = int(len(starts) - reached.sum())
    non_goal = np.arange(layout.shape[0]) != goal
    one_cell_shortest = all(
        int(after_move[cell, int(first_min(after_move[cell][None, :])[0])]) == int(distance[cell]) - 1
        for cell in np.arange(layout.shape[0])[non_goal])
    checks = {
        "floor_moves": row["floor_moves"], "T_inf": row["Tinf"], "S_inf": row["Sinf"],
        "T_inf_not_below_floor": bool(row["Tinf"] >= row["floor_moves"] - 1e-12),
        "one_cell_belief_takes_shortest_move": bool(one_cell_shortest),
        "first_step_all_policies_coincide": bool(all(np.array_equal(first[memory], first[0])
                                                     for memory in MEMORIES)),
        "first_step_k_ge_1_coincide_with_k0": bool(all(np.array_equal(first[memory], first[0])
                                                        for memory in MEMORIES if memory != 0)),
        "every_cell_reaches_goal_within_cap": bool(int(distance[non_goal].max()) <= horizon),
        "enumeration_check": checks_per_memory,
        "T_by_memory": {label(memory): row[f"T{label(memory)}"] for memory in MEMORIES},
        "S_by_memory": {label(memory): row[f"S{label(memory)}"] for memory in MEMORIES},
    }
    checks["enumeration_pass"] = all(item["mismatches"] == 0 for item in checks_per_memory.values())
    return row, checks, int(distance[non_goal].max())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code-root", required=True, type=Path)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--episodes", type=int, default=5000)
    args = parser.parse_args()
    code_root = args.code_root.resolve()
    sys.path.insert(0, str(code_root))
    import tuned_study as ts                      # the deployed entry point, unchanged
    manifest_sha = ts.verify_manifest(code_root)
    pc = ts.pc
    if args.out_dir.exists():
        raise SystemExit(f"Refusing to reuse existing directory {args.out_dir}")
    seeds = ts.parse_ints(args.seeds)
    started, cpu_started = time.time(), time.process_time()
    rows, checks = [], {}
    for seed in seeds:
        data = pc.data_for(seed, args.episodes)
        data["seed"] = seed
        row, layout_checks, _ = navigation_for_layout(data, pc.GOAL, pc.HORIZON)
        destinations_uint8 = np.ascontiguousarray(data["destinations"], dtype=np.uint8)
        layout_checks["deployed_floor_moves"] = float(ts.shortest_path_floor(destinations_uint8))
        layout_checks["forward_bfs_equals_reverse_bfs"] = bool(np.array_equal(
            forward_distances(data["destinations"].astype(np.int64), pc.GOAL),
            distances_to_goal(data["destinations"].astype(np.int64), pc.GOAL)))
        if len(data["evaluation_starts"]) != pc.EVALUATIONS:
            raise ValueError("Unexpected number of evaluation starts")
        flags = ("T_inf_not_below_floor", "one_cell_belief_takes_shortest_move",
                 "first_step_all_policies_coincide", "first_step_k_ge_1_coincide_with_k0",
                 "forward_bfs_equals_reverse_bfs", "enumeration_pass")
        layout_checks["all_pass"] = bool(all(layout_checks[name] for name in flags))
        rows.append(row)
        checks[str(seed)] = layout_checks
        print(json.dumps({"seed": seed, **{name: row[name] for name in
                                           ("floor_moves", "T0", "S0", "T1", "S1", "T2", "S2",
                                            "T3", "S3", "Tinf", "Sinf")},
                          "all_pass": layout_checks["all_pass"]}), flush=True)
    args.out_dir.mkdir(parents=True)
    with (args.out_dir / "navigation_references.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "protocol": "why-paircount-v1 Part R2 (navigation references with limited memory)",
        "policy": "belief uniform over the 100 cells (goal included), updated with the cues of the "
                  "last k tokens, each move shifting it, then with the current cue; the move "
                  "minimizes the expected shortest-path distance after the move; blocked moves stay "
                  "in place; ties go to the lowest move index; 198 trips from evaluation_starts in "
                  "the recorded order; cap 100 moves",
        "seeds": seeds, "trips_per_layout": pc.EVALUATIONS, "cap_moves": pc.HORIZON,
        "tie_tolerance": TIE_TOL, "manifest_sha": manifest_sha,
        "python": platform.python_version(), "numpy": np.__version__,
        "per_layout": checks,
        "all_checks_pass": bool(all(item["all_pass"] for item in checks.values())),
        "means": {name: float(np.mean([row[name] for row in rows])) for name in rows[0]
                  if name != "seed"},
        "cpu_seconds": time.process_time() - cpu_started,
        "wall_seconds": time.time() - started,
    }
    with (args.out_dir / "navigation_references_checks.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({"seeds": len(seeds), "all_checks_pass": report["all_checks_pass"],
                      "means": report["means"], "cpu_seconds": report["cpu_seconds"]}), flush=True)
    if not report["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
