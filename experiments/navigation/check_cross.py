"""Independent read-only verification of CSR's complete crossed evaluation."""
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
SEEDS = {'grid': range(68100, 68116), 'graph': range(68200, 68216)}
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
    pairs = list(itertools.product(CODES, repeat=2))
    arm_names = {f'{e}__{b}' for e, b in pairs}
    require(manifest['roots'] == [list(k) for k in roots] and manifest['checkpoints'] == list(PHASES), 'roots or checkpoints')
    require(manifest['protocol'] == 'CSR-CROSS-20270101-v1' and manifest['mode'] == 'production'
            and manifest['total_fits'] == 512, 'manifest')
    require(sorted((r['task'], r['seed']) for r in done['completed']) == sorted(roots)
            and all(r['fits'] == 16 for r in done['completed']), 'finished')
    for file in ('cross.py', 'protocol.md'):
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
        root_info = read_json(base / 'finished.json')
        require(set(root_info['arms']) == arm_names and root_info['shared_data_unchanged'], 'root completion')
        shared = read_arrays(base / 'data.npz', read_json(base / 'data.json')['data_receipt'])
        features = {}
        for enc, block in pairs:
            arm = f'{enc}__{block}'
            record = read_json(base / arm / 'result.json')
            require(record['encoder'] == enc and record['arm'] == arm and record['config'] == selected[block], arm)
            require(not record['frozen_recurrent'] and record['initial_weight_hashes'] == root_info['shared_initial_weight_hashes'], arm)
            require(record['episodes'] == 5000 and record['warmup'] == 200 and record['checkpoints'] == list(PHASES), arm)
            require(digest(base / arm / 'result.json') == root_info['arm_checks'][arm]['result_sha256'], arm)
            a = read_arrays(base / arm / 'evaluation.npz', record['evaluation_receipt'])
            f = a['feature_table'][..., :64]
            key = enc, selected[block]['window_length']
            if key in features:
                np.testing.assert_array_equal(f, features[key])
            features[key] = f
            if enc.startswith('cue_'):
                np.testing.assert_array_equal(f, np.repeat(f[:, :1], 4, axis=1))
            for episode in PHASES:
                values = score(a, episode, shared['destinations'], shared['evaluation_starts'])
                require(family == 'grid' or values['collisions'] == 0, 'graph collision')
                data[family, seed, enc, block, episode] = values
                reported = record['scores'][str(episode)]
                expected = [reported['control'][k] for k in ('mean_steps', 'success', 'discounted_return', 'mean_collisions')]
                expected += [reported['prediction'][k] for k in ('accuracy', 'nll')]
                for k, v in zip(METRICS, expected):
                    same(values[k], v, (seed, arm, episode, k))
        for window in (3, 5, 25):
            np.testing.assert_allclose(features['cue_count', window][:, 0], features['pair_count', window].sum(axis=1), atol=2e-12, rtol=2e-12)
    verified = rows(check / 'scores.csv')
    require(len(data) == len(verified) == 2560, 'score count')
    seen = set()
    for row in verified:
        k = row['family'], int(row['seed']), row['encoding'], row['block'], int(row['episode'])
        require(k not in seen, ('duplicate score', k))
        seen.add(k)
        for metric in METRICS:
            same(data[k][metric], row[metric], (k, metric))
    require(read_json(check / 'audit.json')['scores_sha256'] == digest(check / 'scores.csv'), 'score SHA')

    def value(f, s, e, b, ep, m):
        return data[f, s, e, b, ep][m]

    def vector(f, ep, metric, b, e, other=None):
        """Calculate block contrasts first, then average the four within-root differences."""
        out = []
        for seed in SEEDS[f]:
            if b == 'equal':
                d = [value(f, seed, e, block, ep, metric) - (value(f, seed, other, block, ep, metric) if other else 0)
                     for block in CODES]
                out.append(math.fsum(d) / 4)
            else:
                left = value(f, seed, e, e if b == 'diagonal' else b, ep, metric)
                right = value(f, seed, other, other if b == 'diagonal' else b, ep, metric) if other else 0
                out.append(left - right)
        return out

    primary = {f: {} for f in SEEDS}
    paired_values = {}
    for name, count in (('means', 1440), ('contrasts', 1080)):
        table = rows(check / f'{name}.csv')
        require(len(table) == count, name)
        seen = set()
        for r in table:
            f, ep, m, b = r['family'], int(r['episode']), r['metric'], r['block']
            left = r['encoding'] if name == 'means' else r['left']
            right = None if name == 'means' else r['right']
            key = f, ep, m, b, left, right
            require(key not in seen and int(r['n']) == 16, key)
            seen.add(key)
            values = vector(f, ep, m, b, left, right)
            computed = interval(values)
            for field, v in computed.items():
                same(v, r[field], (key, field))
            if right:
                for seed, v in zip(SEEDS[f], values):
                    paired_values[key + (seed,)] = v
                if m == 'moves' and ep == 5000:
                    print(f'{f} {b}: {left} - {right}: {computed["mean"]:.6f} [{computed["lower"]:.6f}, {computed["upper"]:.6f}]')
                    if b == 'equal':
                        primary[f][right] = computed['upper']
    paired = rows(check / 'paired.csv')
    require(len(paired) == len(paired_values) == 17280, 'paired count')
    seen = set()
    for r in paired:
        k = r['family'], int(r['episode']), r['metric'], r['block'], r['left'], r['right'], int(r['seed'])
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
    print('PASS: 32 roots, 512 full crossed fits, 2560 raw arm-checkpoints; all means, contrasts, paired values and decisions verified.')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
