"""Independent read-only audit of frozen CSR data; run on the authorized host."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

CHECKPOINTS = (200, 500, 1000, 2500, 5000)
SEEDS = {'grid': range(67100, 67116), 'graph': range(67200, 67216)}
SELECTED = ('raw', 'cue_count', 'cue_presence', 'pair_count', 'pair_presence',
            'shuffled_pair_count', 'bernoulli_half', 'gaussian_norm_matched')
MATCHED = ('shuffled_pair_count_matched', 'gaussian_norm_matched_pair_settings')
TRANSFER = ('transfer_learned_frozen', 'transfer_matched_random_frozen')
METRICS = ('moves', 'success', 'returns', 'collisions', 'accuracy', 'nll')
T = 2.131449545559323  # t(15) two-sided 95% critical value


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def same(x, y, label):
    require(math.isclose(float(x), float(y), rel_tol=2e-12, abs_tol=2e-12),
            (label, x, y))


def receipt(path, meta):
    require(digest(path) == meta['sha256'], path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    require({k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()}
            == meta['array_hashes'], path)
    return arrays


def measure(arrays, destinations, starts, episode):
    """Use stored lengths to replay each trip along its valid prefix."""
    prefix = f'checkpoint_{episode}_'
    actions, steps, hits, returns, collisions, probes = [arrays[prefix + key] for key in
        ('actions', 'steps', 'hits', 'returns', 'collisions', 'probe_totals')]
    require(actions.shape == (198, 100) and steps.shape == (198,), 'tape schema')
    require(np.all((steps >= 1) & (steps <= 100)), 'invalid length')
    loc = starts.astype(int)
    lengths = steps.astype(int)
    accumulated = np.zeros(198)
    walls = np.zeros(198, dtype=int)
    for t in range(100):
        active = t < lengths
        require(np.all(loc[active] != 54), 'early arrival')
        require(np.all(actions[active, t] < 4) and np.all(actions[~active, t] == 255), 'padding')
        arrival = destinations[loc[active], actions[active, t]]
        wall = arrival == loc[active]
        walls[active] += wall
        accumulated[active] += .99**t * ((arrival == 54).astype(float) - .02 - .1 * wall)
        loc[active] = arrival
    arrived = loc == 54
    require(np.all(arrived | (lengths == 100)), 'early timeout')
    np.testing.assert_array_equal(arrived, hits)
    np.testing.assert_array_equal(walls, collisions)
    np.testing.assert_allclose(accumulated, returns, rtol=2e-12, atol=2e-12)
    require(probes.shape == (48, 2) and np.isfinite(probes).all() and np.all(probes >= 0)
            and np.all(probes[:, 1] <= 100) and np.all(probes[:, 1] % 1 == 0), 'probe totals')
    return dict(zip(METRICS, (statistics.mean(map(int, lengths)), statistics.mean(map(int, arrived)),
        statistics.mean(map(float, accumulated)), statistics.mean(map(int, walls)),
        math.fsum(probes[:, 1]) / 4800, math.fsum(probes[:, 0]) / 4800)))


def stats(values):
    require(len(values) == 16 and all(map(math.isfinite, values)), 'root sample')
    mean = math.fsum(values) / 16
    sd = math.sqrt(math.fsum((v - mean)**2 for v in values) / 15)
    half = T * sd / 4
    return {'mean': mean, 'lower': mean - half, 'upper': mean + half, 'sd': sd}


def main(root):
    prod = root / 'production'
    analysis = root / 'analysis'
    verified = root / 'verified'
    manifest = load(prod / 'manifest.json')
    finish = load(prod / 'finished.json')
    roots = [(family, seed) for family, seeds in SEEDS.items() for seed in seeds]
    require(manifest['roots'] == [list(k) for k in roots], 'registered roots')
    require(sorted((r['task'], r['seed']) for r in finish['completed']) == sorted(roots), 'finished roots')
    require(manifest['mode'] == 'production' and manifest['checkpoints'] == list(CHECKPOINTS), 'manifest')
    manifest_hash = digest(root / 'sol/SOURCE.sha256')
    require(finish['source_manifest_sha'] == manifest_hash == manifest['source_manifest']['sha256'], 'manifest hash')
    for name, sha in manifest['source_manifest']['files'].items():
        require(digest(root / 'sol' / name) == sha, name)
    selected = {name: load(root / 'sol/selections' / name / 'selection.json')['params'] for name in SELECTED}
    require(selected == manifest['selected_configs'], 'selected configs')
    data = {}
    for family, seed in roots:
        base = prod / family / f'seed_{seed}'
        shared = receipt(base / 'data.npz', load(base / 'data.json')['data_receipt'])
        arms = SELECTED + MATCHED + (TRANSFER if family == 'grid' else ())
        require(set(load(base / 'finished.json')['arms']) == set(arms), 'root arms')
        records = {}
        features = {}
        for arm in arms:
            record = load(base / arm / 'result.json')
            records[arm] = record
            require(record['config'] == selected.get(arm, selected['pair_count']), (seed, arm, 'settings'))
            require(record['checkpoints'] == list(CHECKPOINTS) and record['episodes'] == 5000
                    and record['warmup'] == 200 and record['arm'] == arm, (seed, arm, 'budget'))
            arrays = receipt(base / arm / 'evaluation.npz', record['evaluation_receipt'])
            features[arm] = arrays['feature_table']
            for episode in CHECKPOINTS:
                scores = measure(arrays, shared['destinations'], shared['evaluation_starts'], episode)
                data[family, seed, arm, episode] = scores
                result = record['scores'][str(episode)]
                values = [result['control'][key] for key in ('mean_steps', 'success', 'discounted_return', 'mean_collisions')]
                values += [result['prediction'][key] for key in ('accuracy', 'nll')]
                for key, value in zip(METRICS, values):
                    same(scores[key], value, (family, seed, arm, episode, key))
                require(family == 'grid' or scores['collisions'] == 0, 'graph collision')
        if family == 'grid':
            donor = load(base / 'donor.json')
            require(donor['seed'] == seed + 30000 and donor['paths'] == 2500, 'donor identifier')
            learned, random = (records[a] for a in TRANSFER)
            for arm, rec in zip(TRANSFER, (learned, random)):
                require(rec['frozen_recurrent'], arm)
                initial = rec['initial_weight_hashes']
                baseline = records['pair_count']['initial_weight_hashes']
                for group in ('actor', 'critic'):
                    require(initial[group] == baseline[group], (seed, arm, group))
                for k, value in baseline['rnn'].items():
                    if k != 'Wh':
                        require(initial['rnn'][k] == value, (seed, arm, k))
                for ep in CHECKPOINTS:
                    require(initial['rnn']['Wh'] == rec['checkpoint_weight_hashes'][str(ep)]['rnn']['Wh'], arm)
                same(rec['initial_recurrent_norm'], rec['final_recurrent_norm'], arm)
                np.testing.assert_array_equal(features[arm], features['pair_count'])
            require(learned['initial_weight_hashes']['rnn']['Wh'] == donor['final_parameter_hashes']['Wh'], 'donor linkage')
            require(learned['initial_weight_hashes']['rnn']['Wh'] != random['initial_weight_hashes']['rnn']['Wh'], 'cores')
            same(learned['initial_recurrent_norm'], donor['final_core_norm'], 'donor norm')
            same(learned['initial_recurrent_norm'], random['initial_recurrent_norm'], 'matched norm')
        np.testing.assert_allclose(np.linalg.norm(features[MATCHED[1]][..., :64], axis=-1),
                                   np.linalg.norm(features['pair_count'][..., :64], axis=-1))
    scores = rows(verified / 'scores.csv')
    require(len(data) == len(scores) == 1760, 'score count')
    require(len({(r['family'], r['seed'], r['arm'], r['episode']) for r in scores}) == len(data), 'score uniqueness')
    for r in scores:
        k = (r['family'], int(r['seed']), r['arm'], int(r['episode']))
        for metric in METRICS:
            same(data[k][metric], r[metric], (k, metric))
    require(load(verified / 'audit.json')['scores_sha256'] == digest(verified / 'scores.csv'), 'replay checksum')
    for name in ('means', 'contrasts'):
        table = rows(analysis / f'{name}.csv')
        keys = set()
        for row in table:
            family, ep, metric = row['family'], int(row['episode']), row['metric']
            left = row['arm'] if name == 'means' else row['left']
            right = None if name == 'means' else row['right']
            key = family, ep, metric, left, right
            require(key not in keys, ('duplicate', key))
            keys.add(key)
            values = [data[family, seed, left, ep][metric] - (data[family, seed, right, ep][metric] if right else 0)
                      for seed in SEEDS[family]]
            require(int(row['n']) == 16, key)
            result = stats(values)
            for field, value in result.items():
                same(row[field], value, (key, field))
            if right and metric == 'moves' and (ep == 5000 or left in TRANSFER):
                print(f'{family} {ep} {left} - {right}: {result["mean"]:.6f} [{result["lower"]:.6f}, {result["upper"]:.6f}]')
            if right:
                require(int(row['negative']) == sum(v < 0 for v in values) and
                        int(row['positive']) == sum(v > 0 for v in values), key)
        require(len(table) == (660 if name == 'means' else 570), name)
    print('PASS: 32 independent roots, 352 fits, 1760 arm-checkpoints; raw action tapes, donor linkages, all means and contrasts verified.')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
