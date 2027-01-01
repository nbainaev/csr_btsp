"""Part W of protocol why-paircount-v1: window length under shared settings.

Dispatcher. One ``tuned_study.py run-trial`` process per job, at most ``--workers`` at a
time, launched exactly as the deployed ``run_pool`` launches them (same arguments, same
working directory, same environment). Jobs are every combination of

  encoding  the seven protocol encodings,
  window    3, 5, 9, 15, 25,
  layout    the sixteen layouts of Experiment 3,

with the ten archived defaults and only ``window_length`` changed; the cue and the pair
table of a run use the same window. Output, one directory per job:

  <out-root>/<encoding>/w<NN>/layout_<seed>/
      params.json, worker.log, layout_<seed>.json, tapes_<seed>.npz, result.json

Scientific mode requires the protocol layouts, the full budget, and refuses an existing
output root or job directory. ``--fixture`` is engineering only: layout 9900, a reduced
budget, records stamped ``smoke``, and an output path with a ``fixture`` path component.

Stops launching (and records why) when more than ten jobs fail, or when the processor
time projected from the completed jobs exceeds four hours (protocol section 7).

Usage:
  launch_window.py --code-root <deployed tree> --kernels-dir <dir with both .so files>
                   --out-root <new directory> --workers 10 [--fixture]
                   [--episodes 5000 --warmup 200 --checkpoints 200,500,1000,2500,5000]
"""
import argparse
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ENCODINGS = ("cue_count", "cue_presence", "pair_count", "pair_presence",
             "shuffled_pair_count", "bernoulli_half", "gaussian_norm_matched")
WINDOWS = (3, 5, 9, 15, 25)
SEEDS = tuple(range(9910, 9926))
FIXTURE_SEEDS = (9900,)
FAILURE_CAP = 10
CPU_HOUR_LIMIT = 4.0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def children_cpu():
    usage = os.times()
    return usage.children_user + usage.children_system


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code-root", required=True, type=Path)
    parser.add_argument("--kernels-dir", required=True, type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--checkpoints", default="200,500,1000,2500,5000")
    args = parser.parse_args()
    code_root = args.code_root.resolve()
    sys.path.insert(0, str(code_root))
    import tuned_study as ts                      # the deployed entry point, unchanged
    manifest_sha = ts.verify_manifest(code_root)
    out_root = args.out_root.resolve()
    kernels = args.kernels_dir.resolve()
    checkpoints = ts.parse_ints(args.checkpoints)
    mode = "smoke" if args.fixture else "scientific"
    seeds = list(FIXTURE_SEEDS if args.fixture else SEEDS)
    budget = (args.episodes, args.warmup, tuple(checkpoints))
    if args.fixture:
        require(budget != (ts.PROTOCOL_EPISODES, ts.PROTOCOL_WARMUP, ts.PROTOCOL_CHECKPOINTS),
                "Fixture mode requires a reduced budget")
        require(any("fixture" in part for part in out_root.parts),
                f"Fixture outputs must live under a fixture* path, got {out_root}")
    else:
        ts.require_protocol_budget(*budget)
    require(1 <= args.workers <= 10, "The process budget allows one dispatcher and at most ten workers")
    require(not out_root.exists(), f"Refusing to reuse existing output root {out_root}")
    for name in ("prototype_control.so", "transfer_kernel.so"):
        require((kernels / name).exists(), f"Missing kernel {kernels / name}")
    entry = Path(ts.__file__).resolve()
    jobs = []
    for encoding in ENCODINGS:
        for window in WINDOWS:
            params = ts.tc.TunedConfig().to_params()
            params["window_length"] = window
            params = ts.tc.TunedConfig.from_params(params).to_params()   # validated
            for seed in seeds:
                jobs.append({"encoding": encoding, "setting": "default", "seed": seed,
                             "window_length": window, "params": params})
    out_root.mkdir(parents=True)
    started_utc, started_clock, cpu_at_start = utc_now(), time.monotonic(), children_cpu()
    template = [sys.executable, str(entry), "run-trial", "--code-root", str(code_root),
                "--trial-dir", "<out-root>/<encoding>/w<NN>/layout_<seed>", "--encoding", "<encoding>",
                "--trial", "<job index>", "--layouts", "<seed>",
                "--params-file", "<job dir>/params.json", "--kernels-dir", str(kernels),
                "--episodes", str(args.episodes), "--warmup", str(args.warmup),
                "--checkpoints", ",".join(str(step) for step in checkpoints),
                "--save-tapes", "--mode", mode]
    plan = {"protocol": "why-paircount-v1 Part W", "mode": mode, "manifest_sha": manifest_sha,
            "encodings": list(ENCODINGS), "windows": list(WINDOWS), "seeds": seeds,
            "episodes": args.episodes, "warmup": args.warmup, "checkpoints": checkpoints,
            "workers": args.workers, "jobs": len(jobs), "job_order": "encoding, window, seed",
            "output_layout": "<out-root>/<encoding>/w<NN>/layout_<seed>/",
            "worker_command_template": template, "archived_defaults": ts.tc.TunedConfig().to_params(),
            "started_utc": started_utc, "python": platform.python_version(),
            "dispatcher_pid": os.getpid()}
    ts.dump_atomic(out_root / "window_plan.json", plan)
    print(json.dumps({"event": "start", "utc": started_utc, "jobs": len(jobs),
                      "workers": args.workers, "mode": mode}), flush=True)
    pending = list(enumerate(jobs))
    running, records, failures = {}, [], []
    stopped_reason, last_log, max_running = None, 0.0, 0
    manifest_unchanged = True
    while pending or running:
        if stopped_reason is None and pending and len(running) < args.workers:
            completed = sum(1 for item in records if item["ok"])
            if len(failures) > FAILURE_CAP:
                stopped_reason = "more than ten failed jobs"
            elif not args.fixture and completed >= 20:
                projected = children_cpu() - cpu_at_start
                projected = projected / completed * len(jobs) / 3600.0
                if projected > CPU_HOUR_LIMIT:
                    stopped_reason = f"projected processor time {projected:.2f} h exceeds {CPU_HOUR_LIMIT} h"
        while stopped_reason is None and pending and len(running) < args.workers:
            index, job = pending.pop(0)
            job_dir = out_root / job["encoding"] / f"w{job['window_length']:02d}" / f"layout_{job['seed']}"
            require(not job_dir.exists(), f"Refusing to reuse existing job directory {job_dir}")
            job_dir.mkdir(parents=True)
            ts.dump_atomic(job_dir / "params.json", job)
            log_file = (job_dir / "worker.log").open("w")
            command = [sys.executable, str(entry), "run-trial", "--code-root", str(code_root),
                       "--trial-dir", str(job_dir), "--encoding", job["encoding"], "--trial", str(index),
                       "--layouts", str(job["seed"]), "--params-file", str(job_dir / "params.json"),
                       "--kernels-dir", str(kernels), "--episodes", str(args.episodes),
                       "--warmup", str(args.warmup),
                       "--checkpoints", ",".join(str(step) for step in checkpoints),
                       "--save-tapes", "--mode", mode]
            clock = time.monotonic()
            started = utc_now()
            process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT,
                                       cwd=str(job_dir), env=ts.worker_environment())
            running[job_dir] = {"process": process, "log": log_file, "index": index, "job": job,
                                "started": started, "clock": clock}
            max_running = max(max_running, len(running))
        if stopped_reason and pending and not running:
            break
        time.sleep(1.0)
        for job_dir in list(running):
            info = running[job_dir]
            code = info["process"].poll()
            if code is None:
                continue
            info["log"].close()
            result_path = job_dir / "result.json"
            ok = code == 0 and result_path.exists()
            reason = None
            cpu_seconds = None
            if ok:
                try:
                    result = json.loads(result_path.read_text())
                    seed = str(info["job"]["seed"])
                    metrics = result["layouts"][seed]
                    ok = (result.get("state") == "COMPLETE" and result.get("mode") == mode and
                          result.get("encoding") == info["job"]["encoding"] and
                          set(result["layouts"]) == {seed} and
                          result["episodes"] == args.episodes and result["warmup"] == args.warmup and
                          result["checkpoints"] == checkpoints and
                          result["manifest_sha"] == manifest_sha and
                          math.isfinite(result["objective"]) and
                          all(math.isfinite(metrics[key]) for key in
                              ("mean_steps", "success", "accuracy", "nll", "discounted_return")) and
                          (job_dir / f"tapes_{info['job']['seed']}.npz").exists())
                    cpu_seconds = result.get("cpu_seconds")
                    if not ok:
                        reason = "result.json incomplete, inconsistent or nonfinite"
                except (ValueError, KeyError, TypeError, OSError) as error:
                    ok, reason = False, f"unreadable result.json: {error}"
            else:
                reason = f"return code {code}, result.json present: {result_path.exists()}"
            record = {"index": info["index"], "encoding": info["job"]["encoding"],
                      "window": info["job"]["window_length"], "seed": info["job"]["seed"],
                      "pid": info["process"].pid, "started_utc": info["started"], "ended_utc": utc_now(),
                      "wall_seconds": time.monotonic() - info["clock"], "returncode": code,
                      "ok": ok, "reason": reason, "cpu_seconds": cpu_seconds,
                      "mean_steps": metrics["mean_steps"] if ok else None}
            records.append(record)
            if not ok:
                failures.append(record)
            running.pop(job_dir)
        if time.monotonic() - last_log > 15.0:
            last_log = time.monotonic()
            print(json.dumps({"event": "progress", "utc": utc_now(), "running": len(running),
                              "done": len(records), "ok": sum(1 for item in records if item["ok"]),
                              "failed": len(failures), "pending": len(pending),
                              "children_cpu_seconds": round(children_cpu() - cpu_at_start, 1)}), flush=True)
        if stopped_reason and pending and not running:
            break
    ended_utc = utc_now()
    try:
        manifest_unchanged = ts.verify_manifest(code_root) == manifest_sha
    except ValueError:
        manifest_unchanged = False
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    completed = [item for item in records if item["ok"]]
    projected_cpu_hours = None
    if not args.fixture and completed:
        projected_cpu_hours = ((children_cpu() - cpu_at_start) / len(records) * len(jobs) / 3600.0)
    summary = {
        "protocol": "why-paircount-v1 Part W", "mode": mode, "manifest_sha": manifest_sha,
        "manifest_unchanged_at_end": manifest_unchanged, "python": platform.python_version(),
        "jobs": len(jobs), "completed_ok": len(completed), "failed": len(failures),
        "not_launched": len(pending), "stopped_reason": stopped_reason,
        "started_utc": started_utc, "ended_utc": ended_utc,
        "wall_seconds": time.monotonic() - started_clock,
        "children_cpu_seconds": children_cpu() - cpu_at_start,
        "rusage_children_cpu_seconds": usage.ru_utime + usage.ru_stime,
        "worker_cpu_seconds_sum": sum(item["cpu_seconds"] or 0.0 for item in records),
        "max_workers_running": max_running,
        "processes_caused": {"dispatcher": 1, "workers_at_most": max_running,
                            "note": "plus the tmux server that runs the dispatcher"},
        "projected_cpu_hours": projected_cpu_hours, "cpu_hour_limit": CPU_HOUR_LIMIT,
        "encodings": list(ENCODINGS), "windows": list(WINDOWS), "seeds": seeds,
        "episodes": args.episodes, "warmup": args.warmup, "checkpoints": checkpoints,
        "jobs_done": records,
    }
    ts.dump_atomic(out_root / "window_summary.json", summary)
    print(json.dumps({"event": "end", "utc": ended_utc, "completed_ok": len(completed),
                      "failed": len(failures), "not_launched": len(pending),
                      "stopped_reason": stopped_reason,
                      "children_cpu_seconds": summary["children_cpu_seconds"],
                      "wall_seconds": summary["wall_seconds"]}), flush=True)
    if failures or pending or not manifest_unchanged:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
