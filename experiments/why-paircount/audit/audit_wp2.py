import csv, hashlib, json, math, os, time
from pathlib import Path
import numpy as np

T_START = time.time()
RUN = Path("<run>")
EVAL4 = Path("<previous-run>/eval")
OUT = RUN / "audit"
ENC = ["cue_count", "cue_presence", "pair_count", "pair_presence", "shuffled_pair_count",
       "bernoulli_half", "gaussian_norm_matched"]
CTRL = ["shuffled_pair_count", "bernoulli_half", "gaussian_norm_matched"]
WIN = [3, 5, 9, 15, 25]
SEEDS = list(range(9910, 9926))
CPS = [200, 500, 1000, 2500, 5000]
GOAL = 54
PHASE = "prototype_control"
PC, CC, PP, CP = "pair_count", "cue_count", "pair_presence", "cue_presence"
report = {"script": "audit_wp2.py, reviewer GLM-5.4, written without reference to analyze_why.py"}


def betacf(a, b, x):
    maxit, eps, fpmin = 500, 3e-16, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betai(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * betacf(a, b, x) / a
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    p = 0.5 * betai(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - p if t > 0 else p


def t_ppf(p, df):
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


TCRIT = t_ppf(0.975, 15)
report["t_critical_own"] = TCRIT
try:
    import scipy.stats as st
    report["t_critical_scipy"] = float(st.t.ppf(0.975, 15))
except Exception:
    report["t_critical_scipy"] = "unavailable"


def interval(values):
    d = np.asarray(values, dtype=float)
    n = int(len(d))
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    half = TCRIT * sd / math.sqrt(n)
    return {"mean": mean, "ci_low": mean - half, "ci_high": mean + half, "sd": sd,
            "min": float(d.min()), "max": float(d.max()), "n": n}


rec = {}
for e in ENC:
    for w in WIN:
        for s in SEEDS:
            folder = RUN / "window" / e / ("w%02d" % w) / ("layout_%d" % s)
            rec[(e, w, s)] = json.loads((folder / ("layout_%d.json" % s)).read_text())
report["records_loaded"] = len(rec)
sha_manifest = hashlib.sha256((RUN / "code" / "SOURCE.sha256").read_bytes()).hexdigest()
report["manifest_sha256_of_SOURCE.sha256"] = sha_manifest
DEFAULTS = {"lr_head": 0.001, "lr_decay": 0.975, "entropy_start": 0.3, "entropy_floor": 0.05,
            "entropy_decay_episodes": 2000, "gae_lambda": 0.95, "batch_episodes": 25,
            "critic_lr_mult": 1.0, "rnn_rate_mult": 1.0}
bad = []
for (e, w, s), r in rec.items():
    cfg = dict(r["config"])
    win = cfg.pop("window_length", None)
    if not (r["manifest_sha"] == sha_manifest and cfg == DEFAULTS and win == w
            and r["episodes"] == 5000 and r["warmup"] == 200 and list(r["checkpoints"]) == CPS
            and r["seed"] == s and r["encoding"] == e and r["mode"] == "scientific"):
        bad.append([e, w, s])
report["integrity_violations"] = bad


def steps(e, w, s, cp=5000):
    return float(rec[(e, w, s)]["scores"][str(cp)]["control"]["mean_steps"])


mine = {}


def add(key, values):
    mine[key] = interval(values)


add(("E1", "pair_count(w25) - cue_count(w25)", 5000), [steps(PC, 25, s) - steps(CC, 25, s) for s in SEEDS])
add(("E2", "(pair_count(w25) - cue_count(w25)) - (pair_count(w5) - cue_count(w5))", 5000),
    [(steps(PC, 25, s) - steps(CC, 25, s)) - (steps(PC, 5, s) - steps(CC, 5, s)) for s in SEEDS])
add(("E2", "(pair_presence(w25) - cue_presence(w25)) - (pair_presence(w5) - cue_presence(w5))", 5000),
    [(steps(PP, 25, s) - steps(CP, 25, s)) - (steps(PP, 5, s) - steps(CP, 5, s)) for s in SEEDS])
add(("E3", "pair_count(w25) - cue_count(w5)", 5000), [steps(PC, 25, s) - steps(CC, 5, s) for s in SEEDS])
for w in WIN:
    for c in CTRL:
        add(("E5", "pair_count(w%d) - %s(w%d)" % (w, c, w), 5000),
            [steps(PC, w, s) - steps(c, w, s) for s in SEEDS])
for w in (3, 9, 15, 25):
    for e in ENC:
        add(("A4i", "%s(w%d) - %s(w5)" % (e, w, e), 5000), [steps(e, w, s) - steps(e, 5, s) for s in SEEDS])
    for c in CTRL:
        add(("A4ii", "(pair_count - %s)(w%d) - (pair_count - %s)(w5)" % (c, w, c), 5000),
            [(steps(PC, w, s) - steps(c, w, s)) - (steps(PC, 5, s) - steps(c, 5, s)) for s in SEEDS])
for w in (5, 25):
    for cp in CPS:
        add(("E6", "pair_count(w%d) - cue_count(w%d)" % (w, w), cp),
            [steps(PC, w, s, cp) - steps(CC, w, s, cp) for s in SEEDS])

rows = list(csv.DictReader((RUN / "analysis_v1" / "contrasts.csv").open()))
report["contrasts_rows"] = len(rows)
report["contrasts_mine"] = len(mine)
diffs = {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "sd": 0.0, "min": 0.0, "max": 0.0}
unmatched = []
csvkeys = set()
for row in rows:
    cp = int(row["checkpoint"]) if row["checkpoint"] else 5000
    key = (row["estimand"], row["contrast"], cp)
    csvkeys.add(key)
    if key not in mine:
        unmatched.append(list(key))
        continue
    for f in diffs:
        diffs[f] = max(diffs[f], abs(float(row[f]) - mine[key][f]))
report["contrasts_unmatched"] = unmatched
report["contrasts_largest_abs_difference"] = diffs
report["mine_not_in_csv"] = [list(k) for k in mine if k not in csvkeys]


def side(v):
    if v["ci_high"] < 0:
        return "below"
    if v["ci_low"] > 0:
        return "above"
    return "contains"


compact = lambda v: [round(v["mean"], 4), round(v["ci_low"], 4), round(v["ci_high"], 4)]
report["E1_E2_E3_mine"] = {k[1][:44]: compact(v) for k, v in mine.items() if k[0] in ("E1", "E2", "E3")}
report["E5_mine"] = {k[1][:34]: compact(v) + [side(v)] for k, v in mine.items() if k[0] == "E5"}
report["E6_mine"] = {"%d %s" % (k[2], k[1][11:16]): compact(v) for k, v in mine.items() if k[0] == "E6"}
report["A4ii_sides"] = {k[1][13:40]: side(v) for k, v in mine.items() if k[0] == "A4ii"}
report["A4i_mine"] = {k[1]: compact(v) for k, v in mine.items() if k[0] == "A4i" and "presence" not in k[1]}
report["E5_sides"] = {"below": sum(1 for k, v in mine.items() if k[0] == "E5" and side(v) == "below"),
                      "contains": sum(1 for k, v in mine.items() if k[0] == "E5" and side(v) == "contains"),
                      "above": sum(1 for k, v in mine.items() if k[0] == "E5" and side(v) == "above")}
report["A4ii_shuffled_gaussian_contains"] = sum(
    1 for k, v in mine.items() if k[0] == "A4ii" and "bernoulli" not in k[1] and side(v) == "contains")

desc = {}
for e in ENC:
    for w in WIN:
        ctl = [rec[(e, w, s)]["scores"]["5000"]["control"] for s in SEEDS]
        desc[(e, w)] = {"mean_steps": float(np.mean([c["mean_steps"] for c in ctl])),
                        "success": float(np.mean([c["success"] for c in ctl])),
                        "timeouts": float(np.mean([198 - c["hits"] for c in ctl])),
                        "discounted_return": float(np.mean([c["discounted_return"] for c in ctl]))}
report["mean_steps_by_encoding_window"] = {"%s w%d" % (e, w): round(desc[(e, w)]["mean_steps"], 4)
                                           for e in ENC for w in WIN}
report["pair_minus_cue_counts_mean_by_window"] = {str(w): round(float(np.mean(
    [steps(PC, w, s) - steps(CC, w, s) for s in SEEDS])), 4) for w in WIN}

cells = list(csv.DictReader((RUN / "analysis_v1" / "cells.csv").open()))
cdiff = {"mean_steps_at_checkpoints": 0.0, "timeouts_at_checkpoints": 0.0, "success": 0.0,
         "discounted_return": 0.0}
ccount, cunmatched = 0, []
for row in cells:
    key = (row["encoding"], int(row["window"]), int(row["layout_seed"]))
    if key not in rec:
        cunmatched.append(list(key))
        continue
    ccount += 1
    r = rec[key]
    for cp in CPS:
        ctl = r["scores"][str(cp)]["control"]
        cdiff["mean_steps_at_checkpoints"] = max(cdiff["mean_steps_at_checkpoints"], abs(
            float(row["mean_steps_%d" % cp]) - float(ctl["mean_steps"])))
        cdiff["timeouts_at_checkpoints"] = max(cdiff["timeouts_at_checkpoints"], abs(
            float(row["timeouts_%d" % cp]) - float(198 - ctl["hits"])))
    ctl = r["scores"]["5000"]["control"]
    cdiff["success"] = max(cdiff["success"], abs(float(row["success"]) - float(ctl["success"])))
    cdiff["discounted_return"] = max(cdiff["discounted_return"], abs(
        float(row["discounted_return"]) - float(ctl["discounted_return"])))
    cdiff["timeouts_at_checkpoints"] = max(cdiff["timeouts_at_checkpoints"], abs(
        float(row["timeouts"]) - float(198 - ctl["hits"])))
report["cells_rows"] = {"rows": len(cells), "compared": ccount, "unmatched": cunmatched}
report["cells_largest_abs_difference"] = cdiff

REP_MOVES = {"cue_count": [14.83, 14.84, 15.55, 18.54, 26.37], "cue_presence": [15.47, 15.54, 15.16, 15.88, 16.38],
             "pair_count": [19.26, 17.91, 16.22, 15.66, 14.78], "pair_presence": [19.57, 18.73, 17.20, 16.54, 16.43],
             "shuffled_pair_count": [20.64, 19.14, 18.19, 17.29, 16.79], "bernoulli_half": [18.93] * 5,
             "gaussian_norm_matched": [19.67, 18.29, 17.42, 16.97, 15.49]}
REP_SEC = {"cue_count": [99.97, 97.89, 0.06, 4.19, 0.54, 0.20], "cue_presence": [99.94, 99.87, 0.12, 0.25, 0.52, 0.48],
           "pair_count": [99.97, 100.00, 0.06, 0.00, 0.43, 0.53], "pair_presence": [99.81, 99.91, 0.38, 0.19, 0.40, 0.48],
           "shuffled_pair_count": [99.78, 99.81, 0.44, 0.38, 0.39, 0.46],
           "bernoulli_half": [99.81, 99.81, 0.38, 0.38, 0.39, 0.39],
           "gaussian_norm_matched": [99.97, 100.00, 0.06, 0.00, 0.41, 0.50]}
mismatch = []
for e in ENC:
    for i, w in enumerate(WIN):
        if round(desc[(e, w)]["mean_steps"], 2) != REP_MOVES[e][i]:
            mismatch.append(["moves", e, w, round(desc[(e, w)]["mean_steps"], 2), REP_MOVES[e][i]])
    vals = [desc[(e, 5)]["success"] * 100, desc[(e, 25)]["success"] * 100, desc[(e, 5)]["timeouts"],
            desc[(e, 25)]["timeouts"], desc[(e, 5)]["discounted_return"], desc[(e, 25)]["discounted_return"]]
    for i, v in enumerate(vals):
        if round(v, 2) != REP_SEC[e][i]:
            mismatch.append(["secondary", e, i, round(v, 2), REP_SEC[e][i]])
report["report_table_mismatches"] = mismatch

c63 = {"records": 0, "scores_equal": 0, "weights_equal": 0, "training_equal": 0, "updates_equal": 0,
       "max_abs_mean_steps": 0.0, "max_abs_other_control_metrics": 0.0, "max_abs_prediction_metrics": 0.0,
       "missing": []}
evrec = {}
for e in ENC:
    for s in SEEDS:
        p = EVAL4 / e / "default" / ("layout_%d" % s) / ("layout_%d.json" % s)
        if not p.exists():
            c63["missing"].append([e, s])
            continue
        a, b = rec[(e, 5, s)], json.loads(p.read_text())
        evrec[(e, s)] = b
        c63["records"] += 1
        c63["scores_equal"] += int(a["scores"] == b["scores"])
        c63["weights_equal"] += int(a.get("final_weight_hashes") == b.get("final_weight_hashes"))
        c63["training_equal"] += int(a.get("training") == b.get("training"))
        c63["updates_equal"] += int(a.get("updates") == b.get("updates"))
        for cp in CPS:
            ca, cb = a["scores"][str(cp)]["control"], b["scores"][str(cp)]["control"]
            for k in ca:
                d = abs(float(ca[k]) - float(cb[k]))
                if k == "mean_steps":
                    c63["max_abs_mean_steps"] = max(c63["max_abs_mean_steps"], d)
                else:
                    c63["max_abs_other_control_metrics"] = max(c63["max_abs_other_control_metrics"], d)
            pa, pb = a["scores"][str(cp)]["prediction"], b["scores"][str(cp)]["prediction"]
            for k in pa:
                c63["max_abs_prediction_metrics"] = max(c63["max_abs_prediction_metrics"],
                                                        abs(float(pa[k]) - float(pb[k])))
report["check_63"] = c63
if len(evrec) == 112:
    report["exp4_default_pair_minus_cue_counts_on_16"] = compact(interval(
        [float(evrec[(PC, s)]["scores"]["5000"]["control"]["mean_steps"])
         - float(evrec[(CC, s)]["scores"]["5000"]["control"]["mean_steps"]) for s in SEEDS]))

det = 0
for s in SEEDS:
    ref = rec[("bernoulli_half", 3, s)]["scores"]
    det += int(all(rec[("bernoulli_half", w, s)]["scores"] == ref for w in WIN))
report["bernoulli_layouts_with_identical_scores_across_windows"] = det

MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0))
states = np.arange(100)
row, col = np.divmod(states, 10)
DEST = np.stack([np.clip(row + dr, 0, 9) * 10 + np.clip(col + dc, 0, 9) for dr, dc in MOVES], axis=1)
DIST = np.abs(row - 5) + np.abs(col - 4)
report["floor"] = float(DIST[DIST > 0].mean())


def rng(seed, *stream):
    key = hashlib.sha256("/".join(stream).encode()).digest()[:16]
    words = [int.from_bytes(key[i:i + 4], "little") for i in range(0, 16, 4)]
    return np.random.default_rng(np.random.SeedSequence([seed, *words]))


def layout_of(seed):
    return rng(seed, PHASE, "layout").permutation(np.repeat(np.arange(10, dtype=np.uint8), 10)).astype(np.int64)


def eval_starts(seed):
    non_goal = np.delete(np.arange(100, dtype=np.uint8), GOAL)
    return rng(seed, PHASE, "evaluation_starts").permutation(np.repeat(non_goal, 2)).astype(np.int64)


tape = {"records": 0, "max_abs_mean_steps": 0.0, "hits_mismatch": 0, "starts_mismatch": 0}
for (e, w, s), r in rec.items():
    folder = RUN / "window" / e / ("w%02d" % w) / ("layout_%d" % s)
    with np.load(folder / ("tapes_%d.npz" % s), allow_pickle=False) as z:
        actions = z[e + "__final_actions"]
        starts = z["evaluation_starts"].astype(np.int64)
    if not np.array_equal(starts, eval_starts(s)):
        tape["starts_mismatch"] += 1
    cell = starts.copy()
    n = len(cell)
    live = np.ones(n, dtype=bool)
    nsteps = np.zeros(n, dtype=np.int64)
    hit = np.zeros(n, dtype=bool)
    for t in range(actions.shape[1]):
        idx = np.flatnonzero(live)
        if len(idx) == 0:
            break
        arr = DEST[cell[idx], actions[idx, t].astype(np.int64)]
        nsteps[idx] += 1
        cell[idx] = arr
        hit[idx] = arr == GOAL
        live[idx[hit[idx]]] = False
    tape["records"] += 1
    tape["max_abs_mean_steps"] = max(tape["max_abs_mean_steps"], abs(
        float(nsteps.mean()) - float(r["scores"]["5000"]["control"]["mean_steps"])))
    tape["hits_mismatch"] += int(int(hit.sum()) != int(r["scores"]["5000"]["control"]["hits"]))
report["tape_replay"] = tape

SHIFT = []
for a in range(4):
    m = np.zeros((100, 100))
    m[DEST[:, a], states] = 1.0
    SHIFT.append(m)
VECA = [DIST[DEST[:, a]] for a in range(4)]


def choose(belief):
    expected = [float(belief @ v) for v in VECA]
    low = min(expected)
    tol = 1e-9 * max(1.0, abs(low))
    return next(a for a in range(4) if expected[a] - low <= tol)


def navigation(seed):
    layout = layout_of(seed)
    starts = eval_starts(seed)
    out = {}
    for k in (0, 1, 2, 3, "inf"):
        lengths, reached = [], 0
        for start in starts:
            cell = int(start)
            history = []
            moves, done = 0, False
            for _ in range(100):
                belief = np.full(100, 0.01)
                if k != 0:
                    tokens = history if k == "inf" else history[-k:]
                    for cue, move in tokens:
                        belief = belief * (layout == cue)
                        belief = SHIFT[move] @ (belief / belief.sum())
                belief = belief * (layout == layout[cell])
                belief = belief / belief.sum()
                move = choose(belief)
                history.append((int(layout[cell]), move))
                cell = int(DEST[cell, move])
                moves += 1
                if cell == GOAL:
                    done = True
                    break
            lengths.append(moves)
            reached += int(done)
        out[k] = {"T": float(np.mean(lengths)), "S": reached / 198.0, "not_reached": 198 - reached}
    return out


nav = {s: navigation(s) for s in SEEDS}
navrows = {int(r["seed"]): r for r in csv.DictReader((RUN / "navigation" / "navigation_references.csv").open())}
nd = {"T": 0.0, "S": 0.0, "not_reached": 0.0}
by_layout = {}
exact = 0
for s in SEEDS:
    by_layout[s] = {}
    for k in (0, 1, 2, 3, "inf"):
        for f in ("T", "S", "not_reached"):
            d = abs(float(navrows[s][f + str(k)]) - nav[s][k][f])
            nd[f] = max(nd[f], d)
            by_layout[s][f + str(k)] = round(d, 12)
            exact += int(float(navrows[s][f + str(k)]) == nav[s][k][f])
report["navigation_largest_abs_difference"] = nd
report["navigation_values_exact"] = "%d of %d" % (exact, 16 * 15)
report["navigation_layouts_with_any_difference"] = {str(s): v for s, v in by_layout.items() if any(v.values())}
report["navigation_means_mine"] = {str(k): [round(float(np.mean([nav[s][k]["T"] for s in SEEDS])), 4),
                                            round(float(np.mean([nav[s][k]["S"] for s in SEEDS])), 5)]
                                   for k in (0, 1, 2, 3, "inf")}
report["navigation_9910_mine"] = nav[9910]
report["navigation_9925_mine"] = nav[9925]
report["navigation_not_monotone_inf_above_3"] = [s for s in SEEDS if nav[s]["inf"]["T"] > nav[s][3]["T"] + 1e-12]
report["navigation_Tinf_below_floor"] = [s for s in SEEDS if nav[s]["inf"]["T"] < 500.0 / 99.0 - 1e-9]
place = {}
for w in (5, 25):
    for e in ENC:
        place["%s w%d" % (e, w)] = {
            "layouts_above_T1": int(sum(steps(e, w, s) > nav[s][1]["T"] for s in SEEDS)),
            "layouts_below_T2": int(sum(steps(e, w, s) < nav[s][2]["T"] for s in SEEDS))}
report["per_layout_placement"] = place
t2, t1 = report["navigation_means_mine"]["2"][0], report["navigation_means_mine"]["1"][0]
report["between_T2_and_T1_in_mean"] = {"%s w%d" % (e, w): bool(t2 < desc[(e, w)]["mean_steps"] < t1)
                                       for e in ENC for w in (5, 25)}

report["thread_env"] = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
report["processor_seconds"] = time.process_time()
report["wall_seconds"] = time.time() - T_START
with (OUT / "audit_wp2.json").open("x") as fh:
    fh.write(json.dumps(report, indent=1, default=str))
print(json.dumps(report, indent=1, default=str))
