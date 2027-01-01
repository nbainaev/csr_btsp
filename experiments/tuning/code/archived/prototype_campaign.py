"""Execute the full per-root interface on a fresh directory, then analyze that complete set."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

PAPER = Path(__file__).resolve().parent
ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
ROOTS = {"transfer": (9800, 9810), "control": (9900, 9910)}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def cpu():
    accumulated = resource.getrusage(resource.RUSAGE_CHILDREN)
    return accumulated.ru_utime + accumulated.ru_stime


def invoke(script, arguments, log):
    command = [sys.executable, "-u", str(PAPER / script), *map(str, arguments)]
    start = time.monotonic()
    with log.open("x", encoding="utf-8") as file:
        print(json.dumps(command), file=file, flush=True)
        subprocess.run(command, cwd=PAPER, env=ENV, check=True, stdout=file, stderr=subprocess.STDOUT)
    return time.monotonic() - start


def run(study, design, jobs, out):
    start, base_cpu = time.monotonic(), cpu()
    small, first = ROOTS[study]
    seeds = [small] if design == "smoke" else list(range(first, first+16))
    script = f"prototype_{study}.py"
    analysis = f"prototype_{study}_analysis.py"
    names = [Path(__file__).name, script, analysis, "transfer_assay.py", "transfer_kernel.cpp", "assay.py",
             f"reviews/prototype-{study}-v1.md"]
    if study == "control":
        names.extend(["prototype_transfer.py", "prototype_control.cpp"])
    def source_hashes():
        return {name: digest(PAPER / name) for name in names}
    expected = source_hashes()
    out.mkdir(parents=True, exist_ok=False)
    (out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    campaign = {"study":study, "design":design, "workers":jobs, "numerical_threads":1,
                "roots":seeds, "started_utc":utc(), "python":platform.python_version(),
                "command":[sys.executable, *sys.argv], "source_sha256":expected}
    (out/"campaign.json").write_text(json.dumps(campaign, indent=2)+"\n")

    def fit(seed):
        if source_hashes() != expected:
            raise RuntimeError("The study source has changed")
        p = out/str(seed)
        duration = invoke(script, [design, "--seed", seed, "--out", p], out/f"{seed}.log")
        manifest = json.loads((p/"manifest.json").read_text())
        if manifest["seed"] != seed or manifest["design"] != design or source_hashes() != expected:
            raise ValueError(f"Unexpected manifest or source for {seed}")
        return {"seed":seed, "verified_utc":utc(), "wall_seconds":duration,
                "manifest_sha256":digest(p/"manifest.json")}

    def record(data):
        with (out/"progress.jsonl").open("a", encoding="utf-8") as file:
            print(json.dumps(data), file=file)
            file.flush()
            os.fsync(file.fileno())
        print(utc(), data, flush=True)

    try:
        # Keep at most jobs in flight. Any failure blocks subsequent submissions.
        todo = iter(seeds)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            active = {pool.submit(fit, next(todo)) for _ in range(min(jobs,len(seeds)))}
            while active:
                done, active = wait(active, return_when=FIRST_COMPLETED)
                for result in done:
                    record(result.result())
                if cpu() - base_cpu > (7.5*3600 if design == "full" else 900):
                    raise RuntimeError("Inspect cost before starting any more fits")
                for _ in done:
                    seed = next(todo, None)
                    if seed is not None:
                        active.add(pool.submit(fit, seed))
        if source_hashes() != expected:
            raise RuntimeError("Unexpected source change before analysis")
        args = [out/str(seed) for seed in seeds]
        seconds = invoke(analysis, [*args, "--out", out/"summary"], out/"analysis.log")
        if source_hashes() != expected:
            raise RuntimeError("Unexpected source change during analysis")
        finish = {"finished_utc": utc(), "roots": seeds, "analysis_wall_seconds":seconds,
                  "summary_sha256":digest(out/"summary"/"manifest.json"), "wall_seconds": time.monotonic()-start,
                  "child_cpu_seconds_including_compilation_and_readback": cpu()-base_cpu}
        (out/"finished.json").write_text(json.dumps(finish, indent=2)+"\n")
        print("Completed", finish, flush=True)
    except BaseException as exc:
        record({"error":str(exc), "time_utc":utc()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=tuple(ROOTS))
    parser.add_argument("design", choices=("smoke", "full"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1, choices=(1,2))
    args = parser.parse_args()
    run(args.study, args.design, args.jobs, args.out.resolve())


if __name__ == "__main__":
    main()
