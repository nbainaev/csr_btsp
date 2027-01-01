#!/usr/bin/env python3
"""TN1-audit v3: independent result audit of protocol tuned-navigation-v1 (24 December 2026).

Reviewer-owned code for the Gate 3 result audit (v2 with three reviewer bugs fixed: an Optuna
system-attribute column name, the Student quantile for leave-one-out samples, and the key
format of the stored paired differences). It does not import tuned_study.py, tuned_control.py
or any archived study module. The run directory is read only; the only file written is
<run>/audit/hostA_audit_v3.json (nothing is written in --tune-only mode).
Statistics are plain Python (math.fsum, two-pass variance). The Student quantile comes from
scipy.stats.t.ppf and is cross-checked against an own incomplete-beta inversion.
"""
import csv, glob, hashlib, json, marshal, math, os, re, sqlite3, statistics, sys, time, traceback
from collections import defaultdict, deque

RUN = "<run>"
OUT_DIR = os.path.join(RUN, "audit")
OUT_NAME = "hostA_audit_v3.json"
EXPECT_MANIFEST = "9385620904fde6998fdb381e8d5fce8fc8bfbdc5874d40af3827870c0db68042"
HOST_A_ENCODINGS = ("cue_count", "pair_count", "cue_presence", "pair_presence")
HOST_B_ENCODINGS = ("raw", "shuffled_pair_count", "bernoulli_half", "gaussian_norm_matched")
ALL_ENCODINGS = ("raw", "cue_presence", "cue_count", "pair_presence", "pair_count",
                 "shuffled_pair_count", "bernoulli_half", "gaussian_norm_matched")
PARAMS = ("lr_head", "lr_decay", "entropy_start", "entropy_floor", "entropy_decay_episodes",
          "gae_lambda", "batch_episodes", "critic_lr_mult", "rnn_rate_mult", "window_length")
INT_PARAMS = ("entropy_decay_episodes", "batch_episodes", "window_length")
DEFAULT_PARAMS = {"lr_head": 1e-3, "lr_decay": 0.975, "entropy_start": 0.3, "entropy_floor": 0.05,
                  "entropy_decay_episodes": 2000, "gae_lambda": 0.95, "batch_episodes": 25,
                  "critic_lr_mult": 1.0, "rnn_rate_mult": 1.0, "window_length": 5}
BOUNDS = {"lr_head": (1e-4, 1e-2), "lr_decay": (0.90, 1.0), "entropy_start": (0.0, 0.8),
          "entropy_floor": (0.0, 0.2), "entropy_decay_episodes": (500, 4800),
          "gae_lambda": (0.80, 1.0), "critic_lr_mult": (0.25, 4.0), "rnn_rate_mult": (0.25, 4.0)}
CATEGORICAL = {"batch_episodes": (10, 25, 50, 100), "window_length": (3, 5, 9, 15, 25)}
DEV = list(range(59310, 59318))
HELD_A = list(range(9910, 9926))
HELD_B = list(range(59410, 59426))
HELD = HELD_A + HELD_B
SPLITS = (("heldout_a", HELD_A), ("heldout_b", HELD_B), ("union", HELD))
OUTCOMES = ("mean_steps", "accuracy_pct", "success", "discounted_return")
BUDGET = (5000, 200, (200, 500, 1000, 2500, 5000))
LAST = "5000"
GOAL, HORIZON, GAMMA = 54, 100, 0.99
FREEZE_UTC = "2026-12-24T18:29:24Z"   # v6 deploy (commands.txt)
LAUNCH_UTC = "2026-12-24T18:39:58Z"   # stage 1 launch (commands.txt)

STAMPS = defaultdict(int)
PROBLEMS = {}
V = {}
TRIALS = {}
T_Q = {}


def iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def load(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stamp(rec):
    STAMPS[str(rec.get("manifest_sha")) if isinstance(rec, dict) else "<not a mapping>"] += 1


def problem(key, msg):
    e = PROBLEMS.setdefault(key, {"count": 0, "examples": []})
    e["count"] += 1
    if len(e["examples"]) < 12:
        e["examples"].append(msg)


def same_params(a, b):
    if set(a) != set(PARAMS) or set(b) != set(PARAMS):
        return False
    for k in PARAMS:
        if k in INT_PARAMS:
            if int(a[k]) != int(b[k]):
                return False
        elif float(a[k]) != float(b[k]):
            return False
    return True


def in_space(p):
    if set(p) != set(PARAMS):
        return False
    for k, (lo, hi) in BOUNDS.items():
        if not (lo <= float(p[k]) <= hi):
            return False
    for k, vals in CATEGORICAL.items():
        if not (isinstance(p[k], int) and p[k] in vals):
            return False
    return isinstance(p["entropy_decay_episodes"], int)


def signature(p):
    return json.dumps([p[k] for k in PARAMS])


# ------------------------------------------------------------------ Student t
def _betacf(a, b, x):
    MAXIT, EPS, FPMIN = 500, 1e-16, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def _ibeta(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
           + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    p = 0.5 * _ibeta(0.5 * df, 0.5, df / (df + t * t))
    return 1.0 - p if t > 0 else p


def t_ppf_own(p, df):
    lo, hi = 0.0, 1e4
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def quantile(df):
    if df not in T_Q:
        from scipy import stats as sps
        T_Q[df] = float(sps.t.ppf(0.975, df))
    return T_Q[df]


def ci(x):
    n = len(x)
    mean = math.fsum(x) / n
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in x) / (n - 1))
    t = quantile(n - 1)
    h = t * sd / math.sqrt(n)
    return {"mean": mean, "ci_low": mean - h, "ci_high": mean + h, "n": n, "sd": sd, "halfwidth": h}


# ------------------------------------------------------------------ A. integrity
def part_integrity(out):
    code = os.path.join(RUN, "code")
    man = os.path.join(code, "SOURCE.sha256")
    out["manifest_sha256"] = sha(man)
    out["manifest_matches_expected"] = out["manifest_sha256"] == EXPECT_MANIFEST
    listed, bad = {}, []
    with open(man, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            digest, name = line.split("  ", 1)
            listed[name] = digest
            p = os.path.join(code, name)
            if not os.path.isfile(p) or sha(p) != digest:
                bad.append(name)
    out["manifest_entries"] = len(listed)
    out["manifest_mismatches"] = bad
    extra, latest = [], (0.0, None)
    for dp, dn, fn in os.walk(code):
        for f in fn:
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, code)
            mt = os.stat(p).st_mtime
            if mt > latest[0]:
                latest = (mt, rel)
            if rel not in listed and rel != "SOURCE.sha256":
                extra.append(rel)
    out["code_files_not_in_manifest"] = sorted(extra)
    out["code_latest_mtime_utc"] = iso(latest[0])
    out["code_latest_file"] = latest[1]
    out["run_dir_entries_utc"] = {n: iso(os.stat(os.path.join(RUN, n)).st_mtime)
                                  for n in sorted(os.listdir(RUN))}
    # bytecode caches written by the workers: does each cache hold exactly the frozen source?
    caches = {}
    for dp, dn, fn in os.walk(code):
        if os.path.basename(dp) != "__pycache__":
            continue
        for f in sorted(fn):
            if not f.endswith(".pyc"):
                continue
            p = os.path.join(dp, f)
            src = os.path.join(os.path.dirname(dp), f.split(".")[0] + ".py")
            with open(p, "rb") as fh:
                data = fh.read()
            with open(src, "rb") as fh:
                sb = fh.read()
            st = os.stat(src)
            rec = {"cache_written_utc": iso(os.stat(p).st_mtime), "flags": int.from_bytes(data[4:8], "little"),
                   "header_source_mtime": iso(int.from_bytes(data[8:12], "little")),
                   "source_mtime": iso(int(st.st_mtime)),
                   "header_source_size": int.from_bytes(data[12:16], "little"), "source_size": len(sb)}
            try:
                fresh = marshal.dumps(compile(sb, src, "exec", dont_inherit=True))
                rec["body_equals_compile_of_frozen_source"] = fresh == data[16:]
                rec["cache_co_filename"] = marshal.loads(data[16:]).co_filename
            except Exception:
                rec["error"] = traceback.format_exc()
            caches[os.path.relpath(p, code)] = rec
    out["bytecode_caches"] = caches
    key_files = (["analyze/estimands.csv", "analyze/long_table.csv", "analyze/estimands.json",
                  "eval/eval_summary.json", "eval/eval_plan.json", "dev_default/eval_summary.json",
                  "readback/readback_report.json"]
                 + ["tune/%s/tune_summary.json" % e for e in HOST_A_ENCODINGS]
                 + ["tune/%s/selection.json" % e for e in HOST_A_ENCODINGS]
                 + ["tune/%s/trials_export.csv" % e for e in HOST_A_ENCODINGS]
                 + ["tune/%s/study.sqlite" % e for e in HOST_A_ENCODINGS]
                 + ["selections_all/%s/selection.json" % e for e in ALL_ENCODINGS])
    out["sha256"] = {}
    for rel in key_files:
        p = os.path.join(RUN, rel)
        out["sha256"][rel] = sha(p) if os.path.isfile(p) else "<missing>"
    out["selection_copies_equal"] = {
        e: (out["sha256"].get("tune/%s/selection.json" % e) is not None
            and out["sha256"].get("tune/%s/selection.json" % e) == out["sha256"].get("selections_all/%s/selection.json" % e))
        for e in HOST_A_ENCODINGS}


# ------------------------------------------------------------------ A. seed history
def part_timing(out):
    classes = {"dev": set(DEV), "heldout_a": set(HELD_A), "heldout_b": set(HELD_B)}
    first = {k: None for k in classes}
    counts = {k: 0 for k in classes}
    for top in ("tune", "eval", "dev_default"):
        root = os.path.join(RUN, top)
        if not os.path.isdir(root):
            continue
        for dp, dn, fn in os.walk(root):
            for f in fn:
                if f.startswith("layout_") and f.endswith(".json"):
                    try:
                        s = int(f[7:-5])
                    except ValueError:
                        continue
                    for k, ss in classes.items():
                        if s in ss:
                            mt = os.stat(os.path.join(dp, f)).st_mtime
                            counts[k] += 1
                            if first[k] is None or mt < first[k][0]:
                                first[k] = (mt, os.path.relpath(os.path.join(dp, f), RUN))
    out["earliest_layout_record"] = {k: ([iso(v[0]), v[1]] if v else None) for k, v in first.items()}
    out["earliest_dev_after_freeze_and_launch"] = (
        first["dev"] is not None and first["dev"][0] > time.mktime(time.strptime(FREEZE_UTC, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
        and first["dev"][0] > time.mktime(time.strptime(LAUNCH_UTC, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone)
    try:
        out["earliest_dev_after_freeze_and_launch"] = (
            first["dev"][0] > calendar_time(FREEZE_UTC) and first["dev"][0] > calendar_time(LAUNCH_UTC))
    except Exception:
        pass
    out["layout_record_counts"] = counts
    disp = {}
    for p in sorted(glob.glob(RUN + "/tune/*/dispatcher.log")):
        enc = p.split("/")[-2]
        launched, ended, inflight, mx = [], None, 0, 0
        n_complete = n_fail = 0
        order = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                m = e["message"]
                if m.startswith("launched trial"):
                    inflight += 1
                    mx = max(mx, inflight)
                    launched.append(e["time"])
                    order.append(int(m.split()[2]))
                elif " COMPLETE objective " in m:
                    inflight -= 1
                    n_complete += 1
                    ended = e["time"]
                elif " FAIL " in m:
                    inflight -= 1
                    n_fail += 1
                    ended = e["time"]
                elif m.startswith("dispatcher end"):
                    ended = e["time"]
        disp[enc] = {"first_launch_utc": launched[0] if launched else None, "last_event_utc": ended,
                     "launched": len(launched), "complete": n_complete, "fail": n_fail,
                     "max_in_flight": mx, "numbers_sequential": order == list(range(len(order)))}
    out["dispatchers"] = disp
    pat = re.compile(r"(?<![\d.])(5931[0-7]|594[12][0-9]|991[1-9]|992[0-5])(?![\d.])")
    hits = defaultdict(list)
    scanned = 0
    root = os.path.join(RUN, "prerun")
    for dp, dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, RUN)
            if pat.search(f):
                hits["filename"].append(rel)
            if os.path.splitext(f)[1] not in (".json", ".csv", ".log", ".txt", ".sh", ".py", ".md"):
                continue
            try:
                if os.stat(p).st_size > 20000000:
                    continue
                with open(p, "r", errors="replace") as fh:
                    txt = fh.read()
                if "\x00" in txt:
                    continue
            except Exception:
                continue
            scanned += 1
            m = pat.findall(txt)
            if m:
                hits["content"].append([rel, sorted(set(m))])
    out["prerun_text_files_scanned"] = scanned
    out["prerun_seed_mentions"] = {k: {"count": len(v), "items": v[:40]} for k, v in hits.items()}
    out["prerun_layout_files_with_dev_or_B_or_A_except_9910"] = sorted(
        os.path.relpath(p, RUN) for p in glob.glob(root + "/**/layout_*.json", recursive=True)
        if int(os.path.basename(p)[7:-5]) in (set(DEV) | set(HELD_B) | (set(HELD_A) - {9910})))


def calendar_time(text):
    import calendar
    return calendar.timegm(time.strptime(text, "%Y-%m-%dT%H:%M:%SZ"))


# ------------------------------------------------------------------ B. search
def sqlite_summary(path):
    con = sqlite3.connect("file:%s?mode=ro&immutable=1" % path, uri=True)
    cur = con.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    cols = [c[1] for c in cur.execute("PRAGMA table_info(trials)")]
    if "value" in cols:
        tr = cur.execute("SELECT number, state, value FROM trials ORDER BY number").fetchall()
    else:
        tr = cur.execute("SELECT t.number, t.state, v.value FROM trials t LEFT JOIN trial_values v "
                         "ON v.trial_id = t.trial_id ORDER BY t.number").fetchall()
    studies = [r[0] for r in cur.execute("SELECT study_name FROM studies")]
    dists = sorted(set(cur.execute("SELECT param_name, distribution_json FROM trial_params")))
    sysattr = cur.execute("SELECT * FROM study_system_attributes").fetchall() if "study_system_attributes" in tables else []
    con.close()
    return {"trial_rows": tr, "studies": studies, "distributions": dists, "system_attributes": sysattr,
            "tables": tables}


def part_search(encs, out):
    out["encodings"] = {}
    dist_sets = {}
    for enc in encs:
        d = os.path.join(RUN, "tune", enc)
        summ = load(d + "/tune_summary.json")
        stamp(summ)
        sel = load(d + "/selection.json")
        stamp(sel)
        r = {"summary": {k: summ.get(k) for k in (
            "mode", "encoding", "layouts", "episodes", "warmup", "checkpoints", "trials_requested",
            "launched", "complete", "fail", "failed_trial_numbers", "extended", "min_complete_required",
            "workers", "sampler", "pruner", "status", "wall_seconds", "fail_cap_hit")}}
        if (summ.get("mode"), summ.get("encoding"), summ.get("layouts")) != ("scientific", enc, DEV):
            problem("tune_summary_header", enc)
        if (summ.get("episodes"), summ.get("warmup"), tuple(summ.get("checkpoints", ()))) != BUDGET:
            problem("tune_summary_budget", enc)
        if (summ.get("status") != "complete" or summ.get("extended") or summ.get("fail_cap_hit")
                or summ.get("launched") != summ.get("trials_requested") or summ.get("complete") != summ.get("launched")):
            problem("tune_summary_counts", enc)
        if os.path.exists(d + "/STOPPED.json"):
            problem("stopped_marker", enc)
        with open(d + "/trials_export.csv", newline="", encoding="utf-8") as f:
            csv_rows = {int(row["number"]): row for row in csv.DictReader(f)}
        nums = sorted(int(os.path.basename(p)[6:]) for p in glob.glob(d + "/trials/trial_*"))
        if nums != list(range(60)):
            problem("trial_numbers", enc)
        TRIALS[enc] = {}
        comp, max_obj_diff, max_csv_diff, nonfinite, cpu_s = [], 0.0, 0.0, 0, 0.0
        for n in nums:
            td = "%s/trials/trial_%06d" % (d, n)
            params = load(td + "/params.json")
            stamp(params)
            res = load(td + "/result.json")
            stamp(res)
            p = params["params"]
            tag = "%s/trial %d" % (enc, n)
            if not in_space(p):
                problem("params_outside_search_space", tag)
            if (params.get("mode"), params.get("encoding"), params.get("trial")) != ("scientific", enc, n):
                problem("params_record_header", tag)
            steps = {}
            for lp in glob.glob(td + "/layout_*.json"):
                rec = load(lp)
                stamp(rec)
                s = int(os.path.basename(lp)[7:-5])
                if rec.get("seed") != s:
                    problem("layout_record_seed", "%s %s" % (tag, lp))
                if (rec.get("mode"), rec.get("encoding")) != ("scientific", enc):
                    problem("layout_record_header", tag)
                if (rec.get("episodes"), rec.get("warmup"), tuple(rec.get("checkpoints", ()))) != BUDGET:
                    problem("layout_record_budget", tag)
                if not same_params(rec.get("config", {}), p):
                    problem("layout_config_differs_from_trial_params", tag)
                sc = rec["scores"][LAST]
                if sc["control"]["episodes"] != 198:
                    problem("evaluation_episodes", tag)
                m = res["layouts"][str(s)]
                for k in ("mean_steps", "success", "discounted_return"):
                    if m[k] != sc["control"][k]:
                        problem("result_differs_from_layout_record", "%s %s" % (tag, k))
                if not (math.isfinite(sc["control"]["mean_steps"]) and math.isfinite(sc["control"]["success"])
                        and math.isfinite(sc["control"]["discounted_return"])
                        and math.isfinite(sc["prediction"]["accuracy"]) and math.isfinite(sc["prediction"]["nll"])):
                    nonfinite += 1
                steps[s] = sc["control"]["mean_steps"]
            if sorted(steps) != DEV:
                problem("trial_layout_set", tag)
            obj = math.fsum(steps[s] for s in DEV) / len(DEV)
            max_obj_diff = max(max_obj_diff, abs(obj - res["objective"]))
            if res.get("state") != "COMPLETE":
                problem("trial_state", tag)
            if (res.get("mode"), res.get("encoding"), res.get("trial")) != ("scientific", enc, n):
                problem("result_record_header", tag)
            if (res.get("episodes"), res.get("warmup"), tuple(res.get("checkpoints", ()))) != BUDGET:
                problem("result_record_budget", tag)
            row = csv_rows.get(n)
            if row is None or row.get("state") != "COMPLETE" or row.get("mode") != "scientific":
                problem("export_row", tag)
            else:
                max_csv_diff = max(max_csv_diff, abs(float(row["value"]) - res["objective"]))
                for s in DEV:
                    if float(row["layout_%d_mean_steps" % s]) != steps[s]:
                        problem("export_layout_value", tag)
            if res.get("state") == "COMPLETE":
                comp.append((res["objective"], n))
            cpu_s += float(res.get("cpu_seconds", 0.0))
            TRIALS[enc][n] = {"value": res["objective"], "steps": steps, "params": p,
                              "state": res.get("state"), "sig": signature(p)}
        best = min(comp) if comp else None
        sel_ok = (best is not None and sel.get("trial_number") == best[1] and sel.get("value") == best[0]
                  and sel.get("mode") == "scientific" and sel.get("study_status") == "complete"
                  and sel.get("trial_counts") == {"COMPLETE": len(comp)}
                  and same_params(sel.get("params", {}), TRIALS[enc][best[1]]["params"]))
        if not sel_ok:
            problem("selection_rule", enc)
        db = sqlite_summary(d + "/study.sqlite")
        dbm = {r_[0]: r_ for r_ in db["trial_rows"]}
        db_values_ok = len(dbm) == 60 and all(
            dbm[n][1] == "COMPLETE" and TRIALS[enc][n]["state"] == "COMPLETE"
            and float(dbm[n][2]) == TRIALS[enc][n]["value"] for n in nums)
        db_states = defaultdict(int)
        for r_ in db["trial_rows"]:
            db_states[str(r_[1])] += 1
        dist_sets[enc] = [list(x) for x in db["distributions"]]
        ranked = sorted(comp)
        top = [{"trial": n, "value": v, "window": TRIALS[enc][n]["params"]["window_length"],
                "batch": TRIALS[enc][n]["params"]["batch_episodes"]} for v, n in ranked[:8]]
        windows = {}
        for w in CATEGORICAL["window_length"]:
            vals = [TRIALS[enc][n]["value"] for n in nums if TRIALS[enc][n]["params"]["window_length"] == w]
            windows[str(w)] = {"n": len(vals), "min": min(vals) if vals else None,
                               "median": statistics.median(vals) if vals else None}
        r.update({"trials": len(nums), "complete": len(comp),
                  "other_states": sorted(set(t["state"] for t in TRIALS[enc].values()) - {"COMPLETE"}),
                  "nonfinite_values": nonfinite, "export_rows": len(csv_rows),
                  "max_abs_diff_objective_recomputed_vs_stored": max_obj_diff,
                  "max_abs_diff_stored_vs_export_csv": max_csv_diff,
                  "selected_trial": best[1] if best else None, "selected_value": best[0] if best else None,
                  "second_best_value": ranked[1][0] if len(ranked) > 1 else None,
                  "selection_rule_holds": sel_ok, "cpu_hours": cpu_s / 3600.0,
                  "top8": top, "by_window": windows,
                  "distinct_param_sets": len(set(t["sig"] for t in TRIALS[enc].values())),
                  "sqlite": {"studies": db["studies"], "trial_rows": len(db["trial_rows"]),
                             "states": dict(db_states), "numbers_sequential": sorted(dbm) == list(range(len(dbm))),
                             "db_values_equal_result_values": db_values_ok,
                             "n_distinct_distributions": len(db["distributions"]),
                             "system_attributes": [list(map(str, x)) for x in db["system_attributes"]]}})
        out["encodings"][enc] = r
    out["search_space_identical_across_host_encodings"] = len(set(json.dumps(v) for v in dist_sets.values())) == 1
    out["distributions"] = dist_sets[encs[0]] if dist_sets else None
    out["cpu_hours_total_this_host"] = sum(e["cpu_hours"] for e in out["encodings"].values())


# ------------------------------------------------------------------ C. evaluation
def part_eval(out):
    plan = load(RUN + "/eval/eval_plan.json")
    stamp(plan)
    jobs = plan["jobs"]
    expected = set()
    for enc in ALL_ENCODINGS:
        for s in HELD:
            expected.add((enc, "selected", s))
            expected.add((enc, "default", s))
        for s in DEV:
            expected.add((enc, "default", s))
    got = [(j["encoding"], j["setting"], j["seed"]) for j in jobs]
    out["plan"] = {"jobs": len(jobs), "mode": plan.get("mode"), "episodes": plan.get("episodes"),
                   "warmup": plan.get("warmup"), "checkpoints": plan.get("checkpoints"), "workers": plan.get("workers"),
                   "n_heldout": len(plan.get("heldout", [])), "n_dev": len(plan.get("dev", [])),
                   "job_list_equals_protocol_set": sorted(got) == sorted(expected) and len(got) == len(set(got))}
    out["summary"] = load(RUN + "/eval/eval_summary.json")
    out["dev_default_summary"] = load(RUN + "/dev_default/eval_summary.json")
    sel = {}
    for enc in ALL_ENCODINGS:
        sel[enc] = load(RUN + "/selections_all/%s/selection.json" % enc)
        stamp(sel[enc])
    out["selection_sha256"] = {enc: sha(RUN + "/selections_all/%s/selection.json" % enc) for enc in ALL_ENCODINGS}
    envs = defaultdict(int)
    states = defaultdict(int)
    H = None
    for top in ("eval", "dev_default"):
        dirs = glob.glob(RUN + "/%s/*/*/layout_*" % top)
        cpu = 0.0
        hashes = {}
        for d in sorted(dirs):
            parts = d.split("/")
            setting, enc, seed = parts[-2], parts[-3], int(parts[-1][7:])
            res = load(d + "/result.json")
            stamp(res)
            params = load(d + "/params.json")
            stamp(params)
            rec = load(d + "/layout_%d.json" % seed)
            stamp(rec)
            states["%s|%s|%s" % (top, res.get("state"), res.get("mode"))] += 1
            exp_params = sel[enc]["params"] if setting == "selected" else DEFAULT_PARAMS
            ok = (res.get("encoding") == enc and (enc, setting, seed) in expected
                  and (res.get("episodes"), res.get("warmup"), tuple(res.get("checkpoints", ()))) == BUDGET
                  and list(res.get("layouts", {})) == [str(seed)]
                  and rec.get("seed") == seed and rec.get("encoding") == enc and rec.get("mode") == "scientific"
                  and (rec.get("episodes"), rec.get("warmup"), tuple(rec.get("checkpoints", ()))) == BUDGET
                  and same_params(rec.get("config", {}), exp_params)
                  and same_params(params.get("params", {}), exp_params)
                  and params.get("encoding") == enc and params.get("setting") == setting and params.get("seed") == seed
                  and len(rec["scores"]) == 5 and rec["scores"][LAST]["control"]["episodes"] == 198)
            if not ok:
                problem("eval_job_record", d)
            cpu += float(res.get("cpu_seconds", 0.0))
            e = rec.get("environment", {})
            envs[(e.get("hostname"), e.get("python"), e.get("numpy"),
                  json.dumps(e.get("threads"), sort_keys=True))] += 1
            sc = rec["scores"][LAST]
            m = res["layouts"][str(seed)]
            for k in ("mean_steps", "success", "discounted_return", "accuracy", "nll"):
                a = sc["prediction"][k] if k in ("accuracy", "nll") else sc["control"][k]
                if k in m and m[k] != a:
                    problem("eval_result_differs_from_layout_record", "%s %s" % (d, k))
            hashes[(enc, setting, seed)] = rec.get("final_weight_hashes")
            V[("mean_steps", enc, setting, seed)] = sc["control"]["mean_steps"]
            V[("success", enc, setting, seed)] = sc["control"]["success"]
            V[("discounted_return", enc, setting, seed)] = sc["control"]["discounted_return"]
            V[("accuracy_pct", enc, setting, seed)] = 100.0 * sc["prediction"]["accuracy"]
        out[top] = {"job_dirs": len(dirs), "cpu_hours": cpu / 3600.0}
        if top == "eval":
            H = hashes
        else:
            out["dev_default_vs_eval_final_weight_hashes_equal"] = (
                set(hashes) <= set(H) and all(hashes[k] == H[k] for k in hashes))
    out["states"] = dict(states)
    out["worker_environments"] = [{"hostname": k[0], "python": k[1], "numpy": k[2], "threads": k[3], "n": v}
                                  for k, v in envs.items()]
    rb = load(RUN + "/readback/readback_report.json")
    out["readback_report"] = {"runs": rb.get("runs"), "failed": rb.get("failed"), "pass": rb.get("pass"),
                              "mode": rb.get("mode"), "n_results": len(rb.get("results", [])),
                              "all_pass": all(x.get("pass") for x in rb.get("results", []))}


# ------------------------------------------------------------------ D. estimands
def t2_values(outcome, setting, seeds):
    return [0.5 * ((V[(outcome, "pair_presence", setting, s)] - V[(outcome, "cue_presence", setting, s)])
                   + (V[(outcome, "pair_count", setting, s)] - V[(outcome, "cue_count", setting, s)]))
            for s in seeds]


def estimand_rows():
    for outcome in OUTCOMES:
        for split, seeds in SPLITS:
            for enc in ALL_ENCODINGS:
                yield ("T1", outcome, enc, "default_minus_selected", split,
                       [V[(outcome, enc, "default", s)] - V[(outcome, enc, "selected", s)] for s in seeds])
            for setting in ("default", "selected"):
                yield ("T2", outcome, "pair_vs_cue", setting, split, t2_values(outcome, setting, seeds))
            yield ("T3", outcome, "pair_vs_cue", "tuned_minus_default", split,
                   [a - b for a, b in zip(t2_values(outcome, "selected", seeds), t2_values(outcome, "default", seeds))])
            for setting in ("default", "selected"):
                yield ("pair_count_minus_cue_count", outcome, "pair_count_vs_cue_count", setting, split,
                       [V[(outcome, "pair_count", setting, s)] - V[(outcome, "cue_count", setting, s)] for s in seeds])
                if outcome in ("mean_steps", "accuracy_pct"):
                    yield ("pair_presence_minus_cue_presence", outcome, "pair_presence_vs_cue_presence", setting, split,
                           [V[(outcome, "pair_presence", setting, s)] - V[(outcome, "cue_presence", setting, s)] for s in seeds])


def paired_key(est, outcome, enc, setting, split):
    if est == "T1":
        return "T1/%s/%s/%s" % (outcome, enc, split)
    if est == "T2":
        return "T2/%s/%s/%s" % (outcome, setting, split)
    if est == "T3":
        return "T3/%s/%s" % (outcome, split)
    return "%s/%s/%s/%s" % (est, outcome, setting, split)


def part_estimands(out):
    for df in (15, 31):
        own, sc = t_ppf_own(0.975, df), quantile(df)
        out.setdefault("student_t_0.975", {})[str(df)] = {"own_incomplete_beta": own, "scipy": sc,
                                                           "abs_diff": abs(own - sc)}
    with open(RUN + "/analyze/estimands.csv", newline="", encoding="utf-8") as f:
        csv_rows = {(r["estimand"], r["outcome"], r["encoding"], r["setting"], r["split"]): r
                    for r in csv.DictReader(f)}
    ej = load(RUN + "/analyze/estimands.json")
    stamp(ej)
    out["estimands_json_header"] = {k: ej.get(k) for k in ("mode", "n_heldout_a", "n_heldout_b", "encodings")}
    out["shortest_path_floor_in_estimands_json"] = ej.get("shortest_path_floor")
    out["pre_registered_reading_in_estimands_json"] = ej.get("T2_union_mean_steps_tuned", {}).get("pre_registered_reading")
    diffs = defaultdict(float)
    mine, n_rows, n_pd = {}, 0, 0
    for est, outcome, enc, setting, split, x in estimand_rows():
        c = ci(x)
        n_rows += 1
        key = (est, outcome, enc, setting, split)
        mine[key] = c
        row = csv_rows.get(key)
        if row is None:
            problem("estimand_row_missing", str(key))
            continue
        if int(row["n"]) != c["n"] or row["mode"] != "scientific":
            problem("estimand_row_n_or_mode", str(key))
        for k in ("mean", "ci_low", "ci_high"):
            diffs[k] = max(diffs[k], abs(float(row[k]) - c[k]))
        diffs["t_critical"] = max(diffs["t_critical"], abs(float(row["t_critical"]) - quantile(c["n"] - 1)))
        match = [r for r in ej["estimands"]
                 if (r["estimand"], r["outcome"], r["encoding"], r["setting"], r["split"]) == key]
        if len(match) != 1:
            problem("estimands_json_row", str(key))
        else:
            for k in ("mean", "ci_low", "ci_high"):
                diffs["json_" + k] = max(diffs["json_" + k], abs(float(match[0][k]) - c[k]))
        pd = ej.get("paired_differences", {}).get(paired_key(est, outcome, enc, setting, split))
        if pd is None or len(pd) != len(x):
            problem("paired_differences_missing", str(key))
        else:
            n_pd += 1
            diffs["paired_differences"] = max(diffs["paired_differences"],
                                              max(abs(a - b) for a, b in zip(sorted(pd), sorted(x))))
    out["rows_recomputed"] = n_rows
    out["csv_rows"] = len(csv_rows)
    out["keys_equal"] = set(csv_rows) == set(mine)
    out["paired_difference_vectors_compared"] = n_pd
    out["max_abs_discrepancy_vs_estimands_csv"] = dict(diffs)
    dq = {}
    for df in (15, 31):
        own, sc = t_ppf_own(0.975, df), quantile(df)
        worst = 0.0
        for key, c in mine.items():
            if c["n"] - 1 == df:
                worst = max(worst, abs((own - sc) * c["sd"] / math.sqrt(c["n"])))
        dq[str(df)] = worst
    out["bound_shift_if_own_quantile_used"] = dq
    try:
        chk = load(os.path.join(OUT_DIR, "checks_tuned.local-copy.json"))
        worst = 0.0
        for k, v in chk.get("arm_means", {}).items():
            enc, setting, field = k.split("|")
            c = ci([V[(field, enc, setting, s)] for s in HELD])
            worst = max(worst, abs(v[0] - c["mean"]), abs(v[1] - c["ci_low"]), abs(v[2] - c["ci_high"]))
        out["max_abs_diff_checks_tuned_arm_means_vs_recomputed"] = worst
        worst, n_pl = 0.0, 0
        for k, v in chk.get("plotted", {}).items():
            outcome = next((o for o in OUTCOMES if k.startswith(o + "_")), None)
            if k.startswith("T1_mean_steps_"):
                key = ("T1", "mean_steps", k[len("T1_mean_steps_"):], "default_minus_selected", "union")
            elif outcome is None:
                problem("plotted_key", k)
                continue
            else:
                rest = k[len(outcome) + 1:]
                label, setting = rest.rsplit("_", 1)
                est = {"pair_vs_cue": "T2", "pair_count_vs_cue_count": "pair_count_minus_cue_count",
                       "pair_presence_vs_cue_presence": "pair_presence_minus_cue_presence"}[label]
                key = (est, outcome, label, setting, "union")
            c = mine[key]
            n_pl += 1
            worst = max(worst, abs(v[0] - c["mean"]), abs(v[1] - c["ci_low"]), abs(v[2] - c["ci_high"]),
                        abs(v[3] - c["n"]))
        out["max_abs_diff_checks_tuned_plotted_vs_recomputed"] = worst
        out["n_plotted_values"] = n_pl
        e3 = chk.get("experiment3_layouts_default_trip_contrast")
        c = mine[("T2", "mean_steps", "pair_vs_cue", "default", "heldout_a")]
        out["max_abs_diff_checks_tuned_experiment3_vs_recomputed"] = max(
            abs(a - b) for a, b in zip(e3, [c["mean"], c["ci_low"], c["ci_high"], c["n"]]))
    except Exception:
        out["checks_tuned_comparison_error"] = traceback.format_exc()
    arms = {}
    for enc in ALL_ENCODINGS:
        for setting in ("default", "selected"):
            a = {}
            for field in OUTCOMES:
                c = ci([V[(field, enc, setting, s)] for s in HELD])
                a[field] = [c["mean"], c["ci_low"], c["ci_high"]]
            a["timeouts_pct_of_trips"] = 100.0 * (1.0 - a["success"][0])
            a["min_layout_success"] = min(V[("success", enc, setting, s)] for s in HELD)
            arms["%s|%s" % (enc, setting)] = a
    out["arm_means_union"] = arms
    out["max_timeouts_pct_over_32_arms"] = max(a["timeouts_pct_of_trips"] for a in arms.values())
    out["min_layout_success_over_512_rows"] = min(
        V[("success", e, s_, s)] for e in ALL_ENCODINGS for s_ in ("default", "selected") for s in HELD)
    out["selected_arms_ranked_by_trip_length"] = [[k, a["mean_steps"][0], a["mean_steps"][1], a["mean_steps"][2]]
                                                  for k, a in sorted(arms.items(), key=lambda kv: kv[1]["mean_steps"][0])
                                                  if k.endswith("|selected")]
    out["default_arms_ranked_by_accuracy"] = [[k, a["accuracy_pct"][0], a["accuracy_pct"][1], a["accuracy_pct"][2]]
                                              for k, a in sorted(arms.items(), key=lambda kv: -kv[1]["accuracy_pct"][0])
                                              if k.endswith("|default")]


# ------------------------------------------------------------------ D. floor and readback
def destination_table():
    side = 10
    moves = ((0, -1), (0, 1), (-1, 0), (1, 0))
    dest = [[0] * 4 for _ in range(side * side)]
    for s in range(side * side):
        r, c = divmod(s, side)
        for a, (dr, dc) in enumerate(moves):
            rr, cc = min(max(r + dr, 0), side - 1), min(max(c + dc, 0), side - 1)
            dest[s][a] = rr * side + cc
    return dest


def part_readback(out):
    import numpy as np
    dest = destination_table()
    rev = [[] for _ in range(100)]
    for s in range(100):
        for a in range(4):
            if dest[s][a] != s:
                rev[dest[s][a]].append(s)
    dist = {GOAL: 0}
    q = deque([GOAL])
    while q:
        c = q.popleft()
        for p in rev[c]:
            if p not in dist:
                dist[p] = dist[c] + 1
                q.append(p)
    cells = [c for c in range(100) if c != GOAL]
    out["floor"] = {"cells": len(cells), "reachable": all(c in dist for c in cells),
                    "sum_moves": sum(dist[c] for c in cells), "mean_moves": sum(dist[c] for c in cells) / len(cells),
                    "500_over_99": 500.0 / 99.0, "max_moves": max(dist[c] for c in cells),
                    "manhattan_check": sum(abs(c // 10 - GOAL // 10) + abs(c % 10 - GOAL % 10) for c in cells)}
    arch = sorted(glob.glob(RUN + "/prerun/eq_tuned_full_9910_v6/arrays.npz"))
    if arch:
        with np.load(arch[0], allow_pickle=False) as z:
            if "destinations" in z.files:
                out["floor"]["archived_destinations_equal_own_table"] = bool(
                    (z["destinations"].astype(int) == np.array(dest, dtype=int)).all())
    runs, bad = 0, 0
    max_steps = max_ret = max_coll = max_hits = 0.0
    pad_bad = start_bad = 0
    t0 = time.time()
    for d in sorted(glob.glob(RUN + "/eval/*/*/layout_*")):
        parts = d.split("/")
        enc, seed = parts[-3], int(parts[-1][7:])
        rec = load(d + "/layout_%d.json" % seed)
        ctl = rec["scores"][LAST]["control"]
        with np.load(d + "/tapes_%d.npz" % seed, allow_pickle=False) as z:
            actions, starts = z["%s__final_actions" % enc], z["evaluation_starts"]
        n = len(starts)
        steps, hits, coll = [0] * n, 0, 0
        rets = 0.0
        for i in range(n):
            cell = int(starts[i])
            if cell == GOAL:
                start_bad += 1
            st, ret = 0, 0.0
            for step in range(HORIZON):
                arr = dest[cell][int(actions[i, step])]
                wall, hit = arr == cell, arr == GOAL
                st += 1
                coll += wall
                ret += (GAMMA ** step) * ((1.0 if hit else 0.0) - 0.02 - (0.10 if wall else 0.0))
                cell = arr
                if hit:
                    hits += 1
                    break
            if not all(int(x) == 255 for x in actions[i, st:]):
                pad_bad += 1
            steps[i] = st
            rets += ret
        ms = math.fsum(steps) / n
        ok = (n == 198 and ctl["episodes"] == 198 and abs(ms - ctl["mean_steps"]) <= 1e-9
              and hits == ctl["hits"] and abs(hits / n - ctl["success"]) <= 1e-12
              and abs(rets / n - ctl["discounted_return"]) <= 1e-9
              and abs(coll - ctl["mean_collisions"] * n) <= 1e-6)
        if not ok:
            bad += 1
            problem("readback_mismatch", d)
        max_steps = max(max_steps, abs(ms - ctl["mean_steps"]))
        max_ret = max(max_ret, abs(rets / n - ctl["discounted_return"]))
        max_coll = max(max_coll, abs(coll - ctl["mean_collisions"] * n))
        max_hits = max(max_hits, abs(hits - ctl["hits"]))
        runs += 1
    out["readback_own"] = {"runs": runs, "mismatching_runs": bad, "max_abs_diff_mean_steps": max_steps,
                           "max_abs_diff_discounted_return": max_ret, "max_abs_diff_hits": max_hits,
                           "max_abs_diff_collisions_count": max_coll, "trips_starting_at_goal": start_bad,
                           "trips_with_bad_padding": pad_bad, "seconds": time.time() - t0}


# ------------------------------------------------------------------ F. fairness extras (exploratory)
def describe(x):
    xs = sorted(x)
    n = len(xs)
    c = ci(x)
    return {"n": n, "mean": c["mean"], "ci_low": c["ci_low"], "ci_high": c["ci_high"], "min": xs[0],
            "q1": xs[n // 4], "median": statistics.median(xs), "q3": xs[(3 * n) // 4], "max": xs[-1],
            "n_negative": sum(v < 0 for v in x), "n_positive": sum(v > 0 for v in x)}


def part_fairness(out):
    sel = t2_values("mean_steps", "selected", HELD)
    d = describe(sel)
    loo_mean, loo_lo, loo_hi = [], [], []
    for i in range(len(sel)):
        c = ci(sel[:i] + sel[i + 1:])
        loo_mean.append(c["mean"])
        loo_lo.append(c["ci_low"])
        loo_hi.append(c["ci_high"])
    d["leave_one_layout_out_mean_range"] = [min(loo_mean), max(loo_mean)]
    d["leave_one_layout_out_ci_low_range"] = [min(loo_lo), max(loo_lo)]
    d["leave_one_layout_out_ci_high_range"] = [min(loo_hi), max(loo_hi)]
    out["T2_mean_steps_selected_union"] = d
    for split, seeds in SPLITS[:2]:
        out["T2_mean_steps_selected_" + split] = describe(t2_values("mean_steps", "selected", seeds))
    out["T2_mean_steps_default_union"] = describe(t2_values("mean_steps", "default", HELD))
    out["pair_count_minus_cue_count_selected_union"] = describe(
        [V[("mean_steps", "pair_count", "selected", s)] - V[("mean_steps", "cue_count", "selected", s)] for s in HELD])
    out["pair_presence_minus_cue_presence_selected_union"] = describe(
        [V[("mean_steps", "pair_presence", "selected", s)] - V[("mean_steps", "cue_presence", "selected", s)] for s in HELD])
    fam = ("cue_presence", "cue_count", "pair_presence", "pair_count")
    if all(e in TRIALS for e in fam):
        selnum = {e: load(RUN + "/selections_all/%s/selection.json" % e)["trial_number"] for e in fam}
        dev_sel = {e: TRIALS[e][selnum[e]]["steps"] for e in fam}
        dev_def = {e: {s: V[("mean_steps", e, "default", s)] for s in DEV} for e in fam}

        def t2dev(tab, s):
            return 0.5 * ((tab["pair_presence"][s] - tab["cue_presence"][s])
                          + (tab["pair_count"][s] - tab["cue_count"][s]))

        out["dev_T2_selected_trials_selection_data"] = describe([t2dev(dev_sel, s) for s in DEV])
        out["dev_T2_default_arm"] = describe([t2dev(dev_def, s) for s in DEV])
        out["dev_pair_count_minus_cue_count_selected_trials"] = describe(
            [dev_sel["pair_count"][s] - dev_sel["cue_count"][s] for s in DEV])
        out["dev_pair_presence_minus_cue_presence_selected_trials"] = describe(
            [dev_sel["pair_presence"][s] - dev_sel["cue_presence"][s] for s in DEV])
        out["optimism_gap_heldout_minus_dev_selected"] = {
            e: math.fsum(V[("mean_steps", e, "selected", s)] for s in HELD) / 32.0 - TRIALS[e][selnum[e]]["value"]
            for e in fam}
        out["default_mean_dev_and_heldout"] = {
            e: [math.fsum(V[("mean_steps", e, "default", s)] for s in DEV) / 8.0,
                math.fsum(V[("mean_steps", e, "default", s)] for s in HELD) / 32.0] for e in fam}
        out["default_dev_objective_vs_trial_percentile"] = {
            e: [sum(1 for n in TRIALS[e] if TRIALS[e][n]["value"] <= math.fsum(V[("mean_steps", e, "default", s)] for s in DEV) / 8.0), 60]
            for e in fam}
        matched = {}
        for pair_e, cue_e in (("pair_count", "cue_count"), ("pair_presence", "cue_presence")):
            by_sig = defaultdict(dict)
            for e in (pair_e, cue_e):
                for n, t in TRIALS[e].items():
                    if t["state"] == "COMPLETE":
                        by_sig[t["sig"]][e] = n
            rows = []
            for sig, m in by_sig.items():
                if len(m) == 2:
                    n1, n0 = m[pair_e], m[cue_e]
                    diffs = [TRIALS[pair_e][n1]["steps"][s] - TRIALS[cue_e][n0]["steps"][s] for s in DEV]
                    p = TRIALS[pair_e][n1]["params"]
                    rows.append({"trial_pair": n1, "trial_cue": n0, "window": p["window_length"],
                                 "batch": p["batch_episodes"], "pair_value": TRIALS[pair_e][n1]["value"],
                                 "cue_value": TRIALS[cue_e][n0]["value"],
                                 "mean_diff": math.fsum(diffs) / len(diffs)})
            rows.sort(key=lambda r: r["trial_pair"])
            matched["%s_minus_%s" % (pair_e, cue_e)] = {
                "n_matched": len(rows), "rows": rows,
                "mean_of_trial_means": (math.fsum(r["mean_diff"] for r in rows) / len(rows)) if rows else None,
                "n_trials_pair_slower": sum(r["mean_diff"] > 0 for r in rows),
                "n_trials_pair_faster": sum(r["mean_diff"] < 0 for r in rows),
                "trial_numbers_shared": [r["trial_pair"] for r in rows]}
        out["matched_hyperparameter_trials_dev"] = matched
        out["by_window_dev_search_history"] = {e: out.get("_search", {}).get("encodings", {}).get(e, {}).get("by_window") for e in fam}


def main():
    tune_only = "--tune-only" in sys.argv
    encs = HOST_B_ENCODINGS if tune_only else HOST_A_ENCODINGS
    report = {"generated_utc": iso(time.time()), "host": os.uname().nodename, "argv": sys.argv[1:],
              "tune_only": tune_only, "script": "audit_tn1_v3.py"}
    parts = [("integrity", part_integrity), ("timing", part_timing), ("search", lambda o: part_search(encs, o))]
    if not tune_only:
        parts += [("evaluation", part_eval), ("readback_and_floor", part_readback),
                  ("estimands", part_estimands), ("fairness_exploratory", part_fairness)]
    for name, fn in parts:
        t0 = time.time()
        try:
            report[name] = {}
            fn(report[name])
        except Exception:
            report[name] = {"error": traceback.format_exc()}
        report[name]["_seconds"] = round(time.time() - t0, 1)
    report["manifest_sha_counts"] = dict(STAMPS)
    report["problems"] = PROBLEMS
    text = json.dumps(report, indent=1, sort_keys=True, default=str)
    if tune_only:
        sys.stdout.write(text + "\n")
    else:
        with open(os.path.join(OUT_DIR, OUT_NAME), "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print("written", os.path.join(OUT_DIR, OUT_NAME), "bytes", len(text))


if __name__ == "__main__":
    main()
