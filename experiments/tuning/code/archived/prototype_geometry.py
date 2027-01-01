#!/usr/bin/env python3
"""Replay the prototype's cue-count Gram, fitted-discount and stride comparisons."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
from datetime import datetime, timezone

THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
for variable in THREADS:
    os.environ[variable] = "1"

import numpy as np

from assay import MOVES, STATES, SYMBOLS, grid, require


VERSION = "prototype-geometry-v1"
ROOTS = {"smoke": (9700,), "full": tuple(range(9710, 9726))}
LENGTHS = tuple(range(3, 51))
FIXED = (0.8, 0.9)
STRIDES = (1, 2, 5, 10, 15, 20)
PATH_LIMITS = (50, 100)
CODES = ("count", "binary")
PATHS, STEPS = 1000, 100
CAP, MATCHED = 50_000, 50
DISCOUNTS = np.arange(10_000, dtype=float) / 10_000
TOL = 1e-9
T_CRITICAL_16 = 2.131449545559323
FILES = ("prototype_geometry.py", "assay.py", "reviews/prototype-geometry-v1.md")
STREAMS = {"layout": 0, "starts": 1, "actions": 2}


def source_paths(base=Path(__file__).resolve().parent):
    return {name: base / name for name in FILES}


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for part in iter(lambda: file.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def hashes(paths):
    return {name: sha_file(path) for name, path in paths.items()}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def specification(design):
    return {
        "roots": list(ROOTS[design]), "paths_per_root": PATHS, "transitions_per_path": STEPS,
        "cue_count": SYMBOLS, "grid_states": STATES, "moves": [list(move) for move in MOVES],
        "lengths": list(LENGTHS), "fixed_discounts": list(FIXED),
        "nominal_discount": "1 - 1 / length", "stride_grid": list(STRIDES),
        "stride_path_prefixes": list(PATH_LIMITS), "path_major_window_cap": CAP,
        "matched_starts_per_path": MATCHED, "codes": list(CODES),
        "fit_grid": {"min_index": 0, "max_index": 9999, "divisor": 10000, "tie": "lower discount"},
        "target": "stationary cue-conditioned occupancy including lag zero",
        "metric": "unscaled Frobenius norm; mean natural-log KL estimated row versus true row at nominal discount",
        "missing_rows": "uniform row if cue is absent; no smoothing",
        "rng": {"generator": "numpy.default_rng", "seed_sequence": "[seed, stream_id]", "streams": STREAMS},
        "fit_direct_solve_atol": TOL,
        "sparse_payload": {
            "raw_positive_entries": "same positions for counts and presence",
            "binary_bits": "5 * nnz", "count_bits": "(4 + ceil(log2(length + 1))) * nnz",
            "excluded": ["row offsets", "alignment", "data structure overhead", "projection"],
        },
    }


def rng(seed, name):
    return np.random.default_rng(np.random.SeedSequence([seed, STREAMS[name]]))


def histories(seed, destinations):
    layout = rng(seed, "layout").permutation(np.repeat(np.arange(SYMBOLS, dtype=np.uint8), STATES // SYMBOLS))
    states = np.empty((PATHS, STEPS + 1), dtype=np.uint8)
    states[:, 0] = rng(seed, "starts").integers(STATES, size=PATHS, dtype=np.uint8)
    actions = rng(seed, "actions").integers(len(MOVES), size=(PATHS, STEPS), dtype=np.uint8)
    for t in range(STEPS):
        states[:, t + 1] = destinations[states[:, t], actions[:, t]]
    np.testing.assert_array_equal(np.bincount(layout), np.full(SYMBOLS, STATES // SYMBOLS))
    np.testing.assert_array_equal(states[:, 1:], destinations[states[:, :-1], actions])
    return {"layout": layout, "states": states, "actions": actions}


def exact_direct(transition, emission, discount):
    matrix = np.eye(len(transition)) - discount * transition
    value = np.linalg.solve(matrix, emission)
    return ((1 - discount) / (STATES // SYMBOLS)) * (emission.T @ value)


def spectral_targets(transition, layout):
    np.testing.assert_array_equal(transition, transition.T)
    np.testing.assert_allclose(transition.sum(1), 1.0, atol=1e-15, rtol=0)
    require(np.all(transition >= 0), "Negative transition probability")
    emission = np.eye(SYMBOLS)[layout]
    eigs, basis = np.linalg.eigh(transition)
    np.testing.assert_allclose((basis * eigs) @ basis.T, transition, atol=1e-13, rtol=0)
    weights = basis.T @ emission
    projectors = (weights[:, :, None] * weights[:, None, :]).reshape(len(eigs), -1)

    def evaluate(discounts):
        discounts = np.atleast_1d(discounts)
        coefficients = (1 - discounts[:, None]) / (1 - discounts[:, None] * eigs)
        flat = (coefficients @ projectors) / (STATES // SYMBOLS)
        return flat.reshape(len(discounts), SYMBOLS, SYMBOLS)

    error = 0.0
    for discount, spectral in zip((0, .8, .9, .98), evaluate((0, .8, .9, .98)), strict=True):
        direct = exact_direct(transition, emission, discount)
        error = max(error, float(abs(spectral - direct).max()))
    require(error <= TOL, "Spectral targets disagree with fixed direct-solve anchors")
    return evaluate, emission, error


def gram_rows(counts, length):
    count = counts.reshape(-1, SYMBOLS).astype(np.int64)
    binary = (count > 0).astype(np.int64)
    grams = np.stack((count.T @ count, binary.T @ binary))
    require(np.all(grams >= 0), "Negative integer Gram")
    np.testing.assert_array_equal(grams, grams.transpose(0, 2, 1))
    np.testing.assert_array_equal(grams[0].sum(axis=-1), length * count.sum(axis=0))
    nnz = int(binary.sum())
    payload = (nnz * (4 + length.bit_length()), 5 * nnz)
    return grams, nnz, payload


def row_normalize(grams):
    totals = grams.sum(axis=-1, keepdims=True)
    uniform = np.full(grams.shape, 1.0 / SYMBOLS)
    np.divide(grams, totals, out=uniform, where=totals != 0)
    return uniform, (totals[..., 0] == 0).sum(axis=-1)


def errors(estimated, targets):
    return np.linalg.norm(estimated[:, None] - targets[None, :], axis=(-2, -1))


def kl_error(estimate, target):
    require(np.all(target > 0), "KL target must be strictly positive")
    log_ratio = np.zeros(estimate.shape)
    np.log(estimate / target, out=log_ratio, where=estimate > 0)
    return np.sum(estimate * log_ratio, axis=(-2, -1)) / SYMBOLS


def integer_tally(cues, length, limit, stride=1, starts=None, cap=None):
    """Slow independent count and presence outer-product check on selected settings."""
    tally = np.zeros((2, SYMBOLS, SYMBOLS), dtype=np.int64)
    windows = 0
    for path in cues[:limit]:
        local_starts = range(0, len(path) - length + 1, stride)
        for t in local_starts if starts is None else local_starts[:starts]:
            count = np.bincount(path[t:t + length], minlength=SYMBOLS)
            present = (count > 0).astype(np.int64)
            tally[0] += np.outer(count, count)
            tally[1] += np.outer(present, present)
            windows += 1
            if windows == cap:
                return tally, windows
    return tally, windows


def validate_tally(cues, arrays):
    cases = (
        (5, PATHS, 1, None, CAP, arrays["gram_path_major"][LENGTHS.index(5)], CAP),
        (50, PATHS, 1, MATCHED, None, arrays["gram_matched"][LENGTHS.index(50)], PATHS * MATCHED),
        (5, 50, 2, None, None, arrays["gram_stride"][0, LENGTHS.index(5), 1],
         int(arrays["rows_stride"][0, LENGTHS.index(5), 1])),
        (25, 100, 15, None, None, arrays["gram_stride"][1, LENGTHS.index(25), STRIDES.index(15)],
         int(arrays["rows_stride"][1, LENGTHS.index(25), STRIDES.index(15)])),
    )
    for length, limit, stride, starts, cap, expected, rows in cases:
        observed, n_rows = integer_tally(cues, length, limit, stride, starts, cap)
        require(n_rows == rows, "Slow window tally disagrees on observed rows")
        np.testing.assert_array_equal(observed, expected)
    return len(cases)


def fit_discount(estimated, spectral_grid, direct, diagnostics):
    diff = spectral_grid - estimated
    distances = np.sqrt(np.einsum("ijk,ijk->i", diff, diff))
    index = int(np.argmin(distances))
    neighbors = tuple(k for k in (index - 1, index, index + 1) if 0 <= k < len(DISCOUNTS))
    direct_losses = {}
    for k in neighbors:
        reference = direct(k)
        diag = float(np.max(np.abs(reference - spectral_grid[k])))
        diagnostics["max_fit_direct_target_error"] = max(diagnostics["max_fit_direct_target_error"], diag)
        require(diag <= TOL, "Spectral target differs at fitted or adjacent discount")
        distance = float(np.linalg.norm(reference - estimated))
        discrepancy = abs(distance - distances[k])
        diagnostics["max_fit_direct_objective_error"] = max(diagnostics["max_fit_direct_objective_error"], discrepancy)
        require(discrepancy <= TOL, "Spectral objective differs at fitted or adjacent discount")
        direct_losses[k] = distance
    require(direct_losses[index] <= min(direct_losses.values()) + TOL,
            "An adjacent candidate beats the spectral minimizer under direct solve")
    return index, float(distances[index])


def allocate():
    length, code, limit, stride = len(LENGTHS), len(CODES), len(PATH_LIMITS), len(STRIDES)
    matrices = (SYMBOLS, SYMBOLS)
    arrays = {}
    for name in ("path_major", "matched"):
        arrays.update({
            f"gram_{name}": np.empty((length, code, *matrices), dtype=np.int64),
            f"rows_{name}": np.empty(length, dtype=np.int64),
            f"nnz_{name}": np.empty(length, dtype=np.int64),
            f"payload_bits_{name}": np.empty((length, code), dtype=np.int64),
            f"paths_{name}": np.empty(length, dtype=np.int16),
            f"missing_{name}": np.empty((length, code), dtype=np.uint8),
            f"frob_{name}": np.empty((length, code, 1 + len(FIXED))),
            f"kl_{name}": np.empty((length, code)),
        })
    arrays.update({
        "gram_stride": np.empty((limit, length, stride, code, *matrices), dtype=np.int64),
        "rows_stride": np.empty((limit, length, stride), dtype=np.int64),
        "nnz_stride": np.empty((limit, length, stride), dtype=np.int64),
        "payload_bits_stride": np.empty((limit, length, stride, code), dtype=np.int64),
        "missing_stride": np.empty((limit, length, stride, code), dtype=np.uint8),
        "frob_stride": np.empty((limit, length, stride, code)),
        "fit_index": np.empty((length, code), dtype=np.int16),
        "fit_frob": np.empty((length, code)),
    })
    return arrays


def compute(seed, destinations, transition):
    data = histories(seed, destinations)
    cues = data["layout"][data["states"][:, :-1]]
    require(cues.shape == (PATHS, STEPS), "Wrong pre-action window input shape")
    prefix = np.zeros((PATHS, STEPS + 1, SYMBOLS), dtype=np.int16)
    np.cumsum(np.eye(SYMBOLS, dtype=np.int16)[cues], axis=1, dtype=np.int16, out=prefix[:, 1:])
    evaluate, emission, anchor_error = spectral_targets(transition, data["layout"])
    spectral_grid = evaluate(DISCOUNTS)
    spectral_grid[0] = np.eye(SYMBOLS)
    nominal = 1.0 - 1.0 / np.array(LENGTHS)
    targets = evaluate(nominal)
    fixed_targets = evaluate(FIXED)
    for matrix in (*targets, *fixed_targets):
        require((matrix > 0).all(), "A comparison target has nonpositive entries")
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0, atol=1e-12, rtol=0)
    direct_cache = {}
    diagnostics = {"max_fixed_direct_target_error": anchor_error, "max_fit_direct_target_error": 0.0,
                   "max_fit_direct_objective_error": 0.0}

    def direct(index):
        if index not in direct_cache:
            direct_cache[index] = exact_direct(transition, emission, DISCOUNTS[index])
        return direct_cache[index]

    arrays = allocate() | data | {"targets_nominal": targets, "targets_fixed": fixed_targets}
    for lidx, length in enumerate(LENGTHS):
        count_windows = prefix[:, length:] - prefix[:, :-length]
        np.testing.assert_array_equal(count_windows.sum(axis=2), np.full(count_windows.shape[:2], length))
        n_starts = STEPS - length + 1
        require(count_windows.shape[1] == n_starts and (count_windows >= 0).all(), "Invalid window counts")
        targets_here = np.concatenate((targets[lidx, None], fixed_targets))
        full = count_windows.reshape(-1, SYMBOLS)[:CAP]
        matched = count_windows[:, :MATCHED].reshape(-1, SYMBOLS)
        require(len(full) == CAP and len(matched) == PATHS * MATCHED, "Incorrect window cap or matched starts")
        for name, counts, exposed in (("path_major", full, (CAP + n_starts - 1) // n_starts),
                                      ("matched", matched, PATHS)):
            gram, nnz, payload = gram_rows(counts, length)
            estimated, missing = row_normalize(gram)
            arrays[f"gram_{name}"][lidx] = gram
            arrays[f"rows_{name}"][lidx] = len(counts)
            arrays[f"nnz_{name}"][lidx] = nnz
            arrays[f"payload_bits_{name}"][lidx] = payload
            arrays[f"paths_{name}"][lidx] = exposed
            arrays[f"missing_{name}"][lidx] = missing
            arrays[f"frob_{name}"][lidx] = errors(estimated, targets_here)
            arrays[f"kl_{name}"][lidx] = kl_error(estimated, targets[lidx])
            if name == "path_major":
                for cidx, estimate in enumerate(estimated):
                    idx, value = fit_discount(estimate, spectral_grid, direct, diagnostics)
                    arrays["fit_index"][lidx, cidx], arrays["fit_frob"][lidx, cidx] = idx, value

        for pidx, limit in enumerate(PATH_LIMITS):
            for sidx, stride in enumerate(STRIDES):
                kept = count_windows[:limit, ::stride]
                expected_rows = limit * ((n_starts - 1) // stride + 1)
                require(len(kept.reshape(-1, SYMBOLS)) == expected_rows, "Stride starts differ")
                gram, nnz, payload = gram_rows(kept, length)
                estimated, missing = row_normalize(gram)
                arrays["gram_stride"][pidx, lidx, sidx] = gram
                arrays["rows_stride"][pidx, lidx, sidx] = expected_rows
                arrays["nnz_stride"][pidx, lidx, sidx] = nnz
                arrays["payload_bits_stride"][pidx, lidx, sidx] = payload
                arrays["missing_stride"][pidx, lidx, sidx] = missing
                arrays["frob_stride"][pidx, lidx, sidx] = errors(estimated, targets[lidx, None])[:, 0]
    arrays["fit_discount"] = DISCOUNTS[arrays["fit_index"]]
    arrays["fit_signed_deviation"] = arrays["fit_discount"] - nominal[:, None]
    arrays["fit_absolute_deviation"] = np.abs(arrays["fit_signed_deviation"])
    arrays["fit_lower_edge"] = arrays["fit_index"] == 0
    arrays["fit_upper_edge"] = arrays["fit_index"] == len(DISCOUNTS) - 1
    diagnostics["direct_fit_candidates_checked"] = len(direct_cache)
    diagnostics["independent_window_tallies"] = validate_tally(cues, arrays)
    return arrays, diagnostics


DISCOUNT_TAGS = ("nominal", "fixed_0.8", "fixed_0.9")
FIELDS = ("seed", "setting", "length", "code", "paths", "stride", "rows", "nnz", "payload_bits",
          "missing_rows", "discount_kind", "discount", "frob", "kl", "fit_index",
          "fit_signed_deviation", "fit_absolute_deviation", "fit_lower_edge", "fit_upper_edge")
METRICS = ("frob", "kl", "fit_signed_deviation", "fit_absolute_deviation", "rows", "nnz", "payload_bits",
           "missing_rows")


def metric_rows(seed, arrays):
    for lidx, length in enumerate(LENGTHS):
        nominal = 1.0 - 1.0 / length
        for cidx, code in enumerate(CODES):
            for name in ("path_major", "matched"):
                common = {
                    "seed": seed, "setting": name, "length": length, "code": code,
                    "paths": int(arrays[f"paths_{name}"][lidx]), "stride": 1,
                    "rows": int(arrays[f"rows_{name}"][lidx]), "nnz": int(arrays[f"nnz_{name}"][lidx]),
                    "payload_bits": int(arrays[f"payload_bits_{name}"][lidx, cidx]),
                    "missing_rows": int(arrays[f"missing_{name}"][lidx, cidx]),
                }
                for didx, (tag, discount) in enumerate(zip(DISCOUNT_TAGS, (nominal, *FIXED), strict=True)):
                    yield common | {"discount_kind": tag, "discount": discount,
                                    "frob": float(arrays[f"frob_{name}"][lidx, cidx, didx]),
                                    "kl": float(arrays[f"kl_{name}"][lidx, cidx]) if didx == 0 else None}
                if name == "path_major":
                    ix = (lidx, cidx)
                    yield common | {
                        "setting": "fit", "discount_kind": "fitted", "discount": float(arrays["fit_discount"][ix]),
                        "frob": float(arrays["fit_frob"][ix]), "fit_index": int(arrays["fit_index"][ix]),
                        "fit_signed_deviation": float(arrays["fit_signed_deviation"][ix]),
                        "fit_absolute_deviation": float(arrays["fit_absolute_deviation"][ix]),
                        "fit_lower_edge": bool(arrays["fit_lower_edge"][ix]),
                        "fit_upper_edge": bool(arrays["fit_upper_edge"][ix]),
                    }
            for pidx, limit in enumerate(PATH_LIMITS):
                for sidx, stride in enumerate(STRIDES):
                    ix, entry = (pidx, lidx, sidx), (pidx, lidx, sidx, cidx)
                    yield {
                        "seed": seed, "setting": "stride", "length": length, "code": code, "paths": limit,
                        "stride": stride, "rows": int(arrays["rows_stride"][ix]), "nnz": int(arrays["nnz_stride"][ix]),
                        "payload_bits": int(arrays["payload_bits_stride"][entry]),
                        "missing_rows": int(arrays["missing_stride"][entry]),
                        "discount_kind": "nominal", "discount": nominal,
                        "frob": float(arrays["frob_stride"][entry]),
                    }


def contrast_name(row, *, code=None, stride=None):
    family = row["setting"]
    exposure = f"{row['paths']}paths" if family == "stride" else "path_major_bank" if family == "fit" else "bank"
    suffix = row["code"] if code is None else code
    step = row["stride"] if stride is None else stride
    return f"{family}/L{row['length']}/{exposure}/stride{step}/{row['discount_kind']}/{suffix}"


def estimate(values, design):
    require(len(values) == len(ROOTS[design]), "Incomplete paired root vector")
    series = np.array(values)
    mean = float(series.mean())
    radius = None if design == "smoke" else float(T_CRITICAL_16 * series.std(ddof=1) / np.sqrt(len(series)))
    return {"values": values, "mean": mean, "ci95": None if radius is None else [mean - radius, mean + radius]}


def summarize(rows, design):
    conditions = {}
    contrasts = {}
    for seed in ROOTS[design]:
        selected = {contrast_name(row): row for row in rows if row["seed"] == seed}
        for name, row in selected.items():
            parsed = {metric: row[metric] for metric in METRICS if row.get(metric) is not None}
            if row["setting"] == "fit":
                parsed["fitted_discount"] = row["discount"]
                parsed["fit_lower_edge"] = int(row["fit_lower_edge"])
                parsed["fit_upper_edge"] = int(row["fit_upper_edge"])
            for metric, value in parsed.items():
                conditions.setdefault(name, {}).setdefault(metric, []).append(value)
            if row["code"] == "count":
                other = selected[contrast_name(row, code="binary")]
                difference = contrast_name(row, code="count_minus_binary")
                compared = TERMS if row["setting"] != "fit" else FIT_TERMS
                for metric in compared:
                    if row.get(metric) is not None:
                        contrasts.setdefault(difference, {}).setdefault(metric, []).append(row[metric] - other[metric])
            if row["setting"] == "stride" and row["stride"] != 1:
                one = selected[contrast_name(row, stride=1)]
                difference = f"{name}/minus_stride1"
                for metric in TERMS:
                    if row.get(metric) is not None:
                        contrasts.setdefault(difference, {}).setdefault(metric, []).append(row[metric] - one[metric])
    return {
        "version": VERSION, "design": design, "roots": list(ROOTS[design]),
        "conditions": {kind: {k: estimate(v, design) for k, v in metrics.items()} for kind, metrics in conditions.items()},
        "contrasts": {kind: {k: estimate(v, design) for k, v in metrics.items()} for kind, metrics in contrasts.items()},
        "focal_contrast": "path_major/L5/bank/stride1/nominal/count_minus_binary",
        "unit": "independent balanced layout and path bank",
        "ci_description": "none for engineering" if design == "smoke" else "two-sided 95% Student interval across roots",
    }


TERMS = ("frob", "kl", "rows", "nnz", "payload_bits", "missing_rows")
FIT_TERMS = ("frob", "fit_signed_deviation", "fit_absolute_deviation", "missing_rows")


def rows_as_text(rows):
    for row in rows:
        yield {key: "" if row.get(key) is None else str(row[key]) for key in FIELDS}


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows_as_text(rows))


def copy_sources(out):
    original = source_paths()
    for name, path in original.items():
        dest = out / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)


def log_event(out, event, **values):
    with (out / "run.log").open("a", encoding="utf-8") as file:
        file.write(json.dumps({"time_utc": utc_now(), "event": event, **values}, allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def atomic_npz(path, arrays):
    temporary = path.with_suffix(".npz.partial")
    with temporary.open("xb") as file:
        np.savez_compressed(file, **arrays)
        file.flush()
        os.fsync(file.fileno())
    temporary.rename(path)


def run(design, out):
    out.mkdir(parents=True)
    (out / "roots").mkdir()
    source_digest = hashes(source_paths())
    copy_sources(out)
    require(source_digest == hashes(source_paths(out / "source")), "Source snapshot copy differs")
    config = specification(design)
    write_json(out / "invocation.json", {
        "version": VERSION, "design": design, "status": "started", "config": config,
        "invocation": [sys.executable, *sys.argv], "source_sha256": source_digest,
    })
    log_event(out, "started", design=design, roots=list(ROOTS[design]))
    start, cpu_start = time.monotonic(), time.process_time()
    root_records, rows = {}, []
    try:
        destinations, transition, _ = grid()
        for seed in ROOTS[design]:
            root_time = time.monotonic()
            log_event(out, "root_start", seed=seed)
            arrays, diagnostics = compute(seed, destinations, transition)
            path = out / "roots" / f"{seed}.npz"
            atomic_npz(path, arrays)
            rows.extend(metric_rows(seed, arrays))
            record = {"elapsed_seconds": time.monotonic() - root_time, "checks": diagnostics,
                      "artifact_sha256": sha_file(path)}
            root_records[str(seed)] = record
            log_event(out, "root_complete", seed=seed, **record)
            print(f"{design} prototype geometry root {seed} completed", flush=True)
        write_csv(out / "metrics.csv", rows)
        write_json(out / "summary.json", summarize(rows, design))
        require(hashes(source_paths()) == source_digest, "Active source changed during execution")
        for filename in ("metrics.csv", "summary.json", "invocation.json"):
            require((out / filename).stat().st_size > 0, f"Missing required archive file {filename}")
        manifest = {
            "version": VERSION, "design": design, "status": "complete", "config": config,
            "source_sha256": source_digest, "root_records": root_records,
            "artifact_sha256": {name: sha_file(out / name) for name in ("metrics.csv", "summary.json", "invocation.json")},
            "elapsed_seconds": time.monotonic() - start, "cpu_seconds": time.process_time() - cpu_start,
            "environment": {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(),
                            "platform": platform.platform(), "thread_variables": {name: os.environ[name] for name in THREADS}},
        }
        # The completion marker is finalized only after a full readback.
        readback_start, readback_cpu = time.monotonic(), time.process_time()
        check_archive(out, manifest)
        manifest["readback_elapsed_seconds"] = time.monotonic() - readback_start
        manifest["readback_cpu_seconds"] = time.process_time() - readback_cpu
        write_json(out / "manifest.partial.json", manifest)
        log_event(out, "verified", roots=list(ROOTS[design]))
        (out / "manifest.partial.json").rename(out / "manifest.json")
    except (Exception, KeyboardInterrupt) as error:
        log_event(out, "failed", error_type=type(error).__name__, error=str(error),
                  completed_roots=list(root_records))
        raise
    print(json.dumps({"design": design, "roots": len(root_records), "elapsed_seconds": manifest["elapsed_seconds"],
                      "cpu_seconds": manifest["cpu_seconds"], "verified": True}), flush=True)


def compare_arrays(recorded, actual):
    require(set(recorded.files) == set(actual), "Incomplete numerical root shard")
    for name, value in actual.items():
        stored = recorded[name]
        require(stored.shape == value.shape and stored.dtype == value.dtype, f"Wrong array schema for {name}")
        if np.issubdtype(value.dtype, np.floating):
            np.testing.assert_allclose(stored, value, atol=1e-12, rtol=0, err_msg=name)
        else:
            np.testing.assert_array_equal(stored, value, err_msg=name)


def check_archive(out, manifest):
    require(manifest["version"] == VERSION and manifest["status"] == "complete", "Incomplete geometry archive")
    design = manifest["design"]
    require(manifest["config"] == specification(design), "Geometry config differs")
    stored_source_hashes = manifest["source_sha256"]
    require(stored_source_hashes == hashes(source_paths(out / "source")) == hashes(source_paths()),
            "Use the intact archived runner, assay and protocol")
    require(set(manifest["artifact_sha256"]) == {"metrics.csv", "summary.json", "invocation.json"},
            "Missing geometry documents")
    for name, digest in manifest["artifact_sha256"].items():
        require(sha_file(out / name) == digest, f"Changed geometry document {name}")
    invocation = json.loads((out / "invocation.json").read_text())
    require(invocation["design"] == design and invocation["config"] == manifest["config"] and
            invocation["source_sha256"] == stored_source_hashes, "Invocation provenance mismatch")
    root_set = {str(seed) for seed in ROOTS[design]}
    require(set(manifest["root_records"]) == root_set and
            {path.stem for path in (out / "roots").glob("*.npz")} == root_set, "Incomplete geometry root set")
    destinations, transition, _ = grid()
    rows = []
    for seed in ROOTS[design]:
        path = out / "roots" / f"{seed}.npz"
        root_record = manifest["root_records"][str(seed)]
        require(sha_file(path) == root_record["artifact_sha256"], f"Changed geometry root {seed}")
        actual, checks = compute(seed, destinations, transition)
        require(set(checks) == set(root_record["checks"]), "Missing geometry checks")
        for key, value in checks.items():
            stored = root_record["checks"][key]
            if isinstance(value, int):
                require(stored == value, f"Geometry audit count differs: {key}")
            else:
                require(abs(stored - value) <= TOL, f"Geometry numerical audit differs: {key}")
        with np.load(path, allow_pickle=False) as archive:
            compare_arrays(archive, actual)
            metrics_arrays = {name: archive[name] for name in actual
                              if not name.startswith("gram_") and name not in ("states", "actions", "layout")}
            rows.extend(metric_rows(seed, metrics_arrays))
    with (out / "metrics.csv").open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        require(tuple(reader.fieldnames) == FIELDS and list(reader) == list(rows_as_text(rows)),
                "CSV metrics differ from verified arrays")
    recorded = json.loads((out / "summary.json").read_text())
    require(recorded == summarize(rows, design), "Paired summary differs from verified root vectors")
    return recorded


def report(out, emit=True):
    manifest = json.loads((out / "manifest.json").read_text())
    result = check_archive(out, manifest)
    if emit:
        print(json.dumps({"design": manifest["design"], "roots": len(result["roots"]), "verified": True,
                          "elapsed_seconds": manifest["elapsed_seconds"],
                          "readback_elapsed_seconds": manifest["readback_elapsed_seconds"]}), flush=True)
    return result, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for design in ROOTS:
        command = commands.add_parser(design)
        command.add_argument("--out", type=Path, required=True, help="new archive directory")
    commands.add_parser("report").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "report":
        report(args.out)
    else:
        run(args.command, args.out)


if __name__ == "__main__":
    main()
