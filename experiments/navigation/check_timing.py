"""Independent read-only verification of CSR's observation-access intervention."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import numpy as np

CODES = ('cue_count', 'cue_presence', 'pair_count', 'pair_presence')
PHASES = (200, 500, 1000, 2500, 5000)
METRICS = ('moves', 'success', 'returns', 'collisions', 'accuracy', 'nll')
SEEDS = {'grid': range(69100, 69116), 'graph': range(69200, 69216)}
T = 2.131449545559323


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def same(a, b, label):
    require(math.isclose(float(a), float(b), rel_tol=2e-12, abs_tol=2e-12), (label, a, b))


def read_arrays(path, record):
    require(digest(path) == record['sha256'], path)
    with np.load(path, allow_pickle=False) as archive:
        a = {name: archive[name] for name in archive.files}
    require({k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in a.items()} == record['array_hashes'], path)
    return a


def score(a, ep, destinations, starts):
    """Reconstruct valid prefixes using terminal-state transitions."""
    actions, steps, hits, returns, collisions, probes = [a[f'checkpoint_{ep}_{k}'] for k in
        ('actions', 'steps', 'hits', 'returns', 'collisions', 'probe_totals')]
    require(actions.shape == (198, 100) and steps.shape == (198,), 'shape')
    require(np.all((steps >= 1) & (steps <= 100)), 'lengths')
    length = steps.astype(int)
    loc = starts.astype(int)
    wall_count = np.zeros(198, dtype=int)
    reward = np.zeros(198)
    for t in range(100):
        active = t < length
        require(np.all(loc[active] != 54) and np.all(actions[active, t] < 4)
                and np.all(actions[~active, t] == 255), 'terminal or padding')
        nxt = destinations[loc[active], actions[active, t]]
        wall = nxt == loc[active]
        wall_count[active] += wall
        reward[active] += .99**t * ((nxt == 54).astype(float) - .02 - .1 * wall)
        loc[active] = nxt
    arrived = loc == 54
    require(np.all(arrived | (length == 100)), 'short timeout')
    np.testing.assert_array_equal(arrived, hits)
    np.testing.assert_array_equal(wall_count, collisions)
    np.testing.assert_allclose(reward, returns, atol=2e-12, rtol=2e-12)
    require(probes.shape == (48, 2) and np.isfinite(probes).all() and np.all(probes >= 0)
            and np.all(probes[:, 1] <= 100) and np.all(probes[:, 1] % 1 == 0), 'probe totals')
    values = (math.fsum(length) / 198, math.fsum(arrived) / 198, math.fsum(reward) / 198,
              math.fsum(wall_count) / 198, math.fsum(probes[:, 1]) / 4800, math.fsum(probes[:, 0]) / 4800)
    return dict(zip(METRICS, values))


def interval(v):
    require(len(v) == 16 and all(map(math.isfinite, v)), 'sample')
    mean = math.fsum(v) / 16
    sd = math.sqrt(math.fsum((x - mean)**2 for x in v) / 15)
    half = T * sd / 4
    return {'mean': mean, 'lower': mean - half, 'upper': mean + half, 'sd': sd}



def main(root):
    prod = root / 'production'
    check = root / 'production-check'
    manifest = read_json(prod / 'manifest.json')
    done = read_json(prod / 'finished.json')
    roots = [(f, s) for f, seeds in SEEDS.items() for s in seeds]
    access = ('delayed', 'current')
    pairs = list(itertools.product(CODES, access))
    arm_names = {f'{e}__{a}' for e, a in pairs}
    require(manifest['roots'] == [list(k) for k in roots] and manifest['checkpoints'] == list(PHASES), 'roots or checkpoints')
    require(manifest['protocol'] == 'CSR-TIMING-20270101-v1' and manifest['mode'] == 'production'
            and manifest['total_fits'] == 256 and manifest['head_input'] == 138, 'manifest')
    require(sorted((r['task'], r['seed']) for r in done['completed']) == sorted(roots)
            and all(r['fits'] == 8 for r in done['completed']), 'finished')
    for file in ('timing.py', 'timing_kernel.cpp', 'protocol.md'):
        require(digest(root / file) == manifest[file.split('.')[0] + '_sha256'], file)
    require(done['source_manifest'] == manifest['source_manifest'], 'source manifest')
    sol = root.parent / 'sol'
    require(digest(sol / 'SOURCE.sha256') == manifest['source_manifest']['sha256'], 'source hash')
    for name, sha in manifest['source_manifest']['files'].items():
        require(digest(sol / name) == sha, name)
    selected = {c: read_json(sol / 'selections' / c / 'selection.json')['params'] for c in CODES}
    require(selected == manifest['selected_configs'], 'settings mismatch')
    data = {}
    for family, seed in roots:
        base = prod / family / f'seed_{seed}'
        info = read_json(base / 'finished.json')
        require(set(info['arms']) == arm_names and info['initial_zero_suffix'], 'root completion')
        shared = read_arrays(base / 'data.npz', read_json(base / 'data.json')['data_receipt'])
        records = {}
        for enc, condition in pairs:
            arm = f'{enc}__{condition}'
            record = read_json(base / arm / 'result.json')
            records[enc, condition] = record
            require(record['encoder'] == enc and record['arm'] == arm and record['config'] == selected[enc], arm)
            require(not record['frozen_recurrent'] and record['initial_weight_hashes'] == info['shared_initial_weight_hashes'], arm)
            require(record['episodes'] == 5000 and record['warmup'] == 200 and record['checkpoints'] == list(PHASES), arm)
            require(digest(base / arm / 'result.json') == info['arm_checks'][arm]['result_sha256'], arm)
            diagnostics_path = base / arm / 'timing_checks.json'
            require(digest(diagnostics_path) == info['arm_checks'][arm]['timing_checks_sha256'], arm)
            diagnostics = read_json(diagnostics_path)
            require(diagnostics['condition'] == condition and diagnostics['head_input'] == 138 and
                    not diagnostics['fixture_hidden_replay'], arm)
            expected_updates = 4800 // int(selected[enc]['batch_episodes'])
            require(len(record['updates']) == expected_updates, arm)
            require(diagnostics['acting_checks']['episodes'] == 5000 + 5 * 198, arm)
            expected_steps = record['training']['all']['transitions'] + sum(record['scores'][str(ep)]['control']['transitions'] for ep in PHASES)
            require(diagnostics['acting_checks']['steps'] == expected_steps, arm)
            for head in ('actor', 'critic'):
                observed = diagnostics['optimizer_checks'][head]
                require(observed['updates'] == expected_updates, (arm, head, 'update count'))
                values = (observed['max_cue_gradient'], observed['max_cue_weight'])
                require(all(map(math.isfinite, values)), (arm, head, 'finite'))
                require(all(v == 0 for v in values) if condition == 'delayed' else all(v > 0 for v in values),
                        (seed, arm, head, 'cue channel'))
            a = read_arrays(base / arm / 'evaluation.npz', record['evaluation_receipt'])
            for ep in PHASES:
                values = score(a, ep, shared['destinations'], shared['evaluation_starts'])
                require(family == 'grid' or values['collisions'] == 0, 'graph collision')
                data[family, seed, enc, condition, ep] = values
                reported = record['scores'][str(ep)]
                expected = [reported['control'][k] for k in ('mean_steps', 'success', 'discounted_return', 'mean_collisions')]
                expected += [reported['prediction'][k] for k in ('accuracy', 'nll')]
                for k, v in zip(METRICS, expected):
                    same(values[k], v, (seed, arm, ep, k))
        for enc in CODES:
            d, c = (records[enc, condition] for condition in access)
            require(d['training']['warmup'] == c['training']['warmup'] and d['scores']['200'] == c['scores']['200'], (seed, enc, 'warmup'))
            require(d['checkpoint_weight_hashes']['200'] == c['checkpoint_weight_hashes']['200'], (seed, enc, 'warmup weights'))
            h1, h2 = (record['evaluation_receipt']['array_hashes'] for record in (d, c))
            require(all(h1[k] == h2[k] for k in h1 if k == 'feature_table' or k.startswith('checkpoint_200_')), (seed, enc, 'warmup tapes'))
    verified = rows(check / 'scores.csv')
    require(len(data) == len(verified) == 1280, 'score count')
    seen = set()
    for row in verified:
        k = row['family'], int(row['seed']), row['encoding'], row['access'], int(row['episode'])
        require(k not in seen, ('duplicate score', k))
        seen.add(k)
        for metric in METRICS:
            same(data[k][metric], row[metric], (k, metric))
    require(read_json(check / 'audit.json')['scores_sha256'] == digest(check / 'scores.csv'), 'score SHA')

    def value(f, s, e, a, ep, metric):
        return data[f, s, e, a, ep][metric]

    def vector(f, ep, metric, name, enc, mean):
        result = []
        for s in SEEDS[f]:
            current = value(f, s, enc, 'current', ep, metric)
            delayed = value(f, s, enc, 'delayed', ep, metric)
            pc_c = value(f, s, 'pair_count', 'current', ep, metric)
            pc_d = value(f, s, 'pair_count', 'delayed', ep, metric)
            if mean:
                v = current if name == 'current' else delayed
            elif name == 'current':
                v = pc_c - current
            elif name == 'delayed':
                v = pc_d - delayed
            elif name == 'current_minus_delayed':
                v = current - delayed
            else:
                require(name == 'change_in_pair_contrast', name)
                v = (pc_c - current) - (pc_d - delayed)
            result.append(v)
        return result

    primary = {f: {} for f in SEEDS}
    paired_values = {}
    for name, count in (('means', 480), ('contrasts', 780)):
        table = rows(check / f'{name}.csv')
        require(len(table) == count, name)
        seen = set()
        for r in table:
            f, ep, metric, enc = r['family'], int(r['episode']), r['metric'], r['encoding']
            contrast = r['access'] if name == 'means' else r['contrast']
            key = f, ep, metric, contrast, enc
            require(key not in seen and int(r['n']) == 16, key)
            seen.add(key)
            values = vector(f, ep, metric, contrast, enc, name == 'means')
            computed = interval(values)
            for field, v in computed.items():
                same(v, r[field], (key, field))
            if name == 'contrasts':
                for seed, v in zip(SEEDS[f], values):
                    paired_values[key + (seed,)] = v
                if metric == 'moves' and ep == 5000:
                    print(f'{f} {contrast} {enc}: {computed["mean"]:.6f} [{computed["lower"]:.6f}, {computed["upper"]:.6f}]')
                    if contrast == 'current':
                        primary[f][enc] = computed['upper']
    paired = rows(check / 'paired.csv')
    require(len(paired) == len(paired_values) == 12480, 'paired count')
    seen = set()
    for r in paired:
        k = r['family'], int(r['episode']), r['metric'], r['contrast'], r['encoding'], int(r['seed'])
        require(k not in seen, k)
        seen.add(k)
        same(paired_values[k], r['difference'], k)
    decision = read_json(check / 'decision.json')
    for f, bounds in primary.items():
        require(set(bounds) == set(CODES) - {'pair_count'}, f)
        for e, upper in bounds.items():
            same(upper, decision[f]['upper_endpoints'][e], (f, e, 'decision'))
        require(decision[f]['conjunction'] == all(v < 0 for v in bounds.values()), f)
    require(decision['both_families'] == all(all(v < 0 for v in bounds.values()) for bounds in primary.values()), 'conjunction')
    print('PASS: 32 roots, 256 timing fits, 1280 raw arm-checkpoints; all optimizer-channel checks, warm-up, means, contrasts, paired values and decisions verified.')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
