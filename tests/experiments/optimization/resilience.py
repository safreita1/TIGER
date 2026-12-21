"""Score saved designs and run paired disruptions and recovery experiments."""

import argparse
import csv
import gzip
from itertools import combinations
import json
import math
from pathlib import Path
from random import Random

import networkx as nx
import numpy as np
from joblib import Parallel, delayed, parallel_config

from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures
from ...accuracy.test_graph_order import spectral_reference
from .spectral import BUDGETS, FAMILIES, OBJECTIVES, REPLICATES, keys, modified, network


DRAWS = 30
SIR_TRIALS = 3
PAIR = 'reachable_pair_retention'


def scenarios(reference, seed):
    nodes = sample_failures(reference, count=10, trials=DRAWS, seed=seed + 20000)
    # A connected neighborhood in the original graph receives a common shock.
    centers = sample_failures(reference, count=1, trials=DRAWS, seed=seed + 30000)
    groups = []
    for case in centers:
        center = case['remove_nodes'][0]
        nearby = list(nx.bfs_tree(reference, center, sort_neighbors=sorted))[:10]
        groups.append({'remove_nodes': nearby})
    # Couple edge draws by ranking all possible endpoints, including new links.
    pairs = list(combinations(reference, 2))
    rng = Random(seed + 40000)
    orders = [rng.sample(pairs, len(pairs)) for _ in range(DRAWS)]
    return nodes, groups, orders


def pair_fraction(graph, total):
    return sum(len(c) * (len(c) - 1) for c in nx.connected_components(graph)) / (total * (total - 1))


def run_cases(graph, shocks, seed):
    nodes, groups, orders = shocks
    n = len(graph)
    outputs = {}

    def run(metrics, cases, **options):
        return evaluate(graph, metrics=metrics, scenarios=cases, aggregate='mean',
                        seed=seed, **options)['cases']

    # Six observations at equal repair intervals, including both endpoints.
    recover = []
    for case in nodes:
        removed = case['remove_nodes']
        repairs = [{'actions': [{'repaired_nodes': removed[i:i + 2]}]} for i in range(0, 10, 2)]
        recover.append({'timeline': [case] + repairs})
    curves = []
    efficiency = []
    for case in run(PAIR, recover, trace='graph'):
        snapshots = [record['graph'] for record in case['trace']]
        assert [len(g) for g in snapshots] == list(range(n - 10, n + 1, 2))
        assert nx.utils.graphs_equal(snapshots[-1], graph) and case['scores'][PAIR] == 1
        curves.append([pair_fraction(g, n) for g in snapshots])
        first = snapshots[0]
        efficiency.append(nx.global_efficiency(first) * len(first) * (len(first) - 1) / (n * (n - 1)))
    outputs['outage_efficiency'] = efficiency
    for i, values in enumerate(zip(*curves)):
        outputs['pairs_' + str(i)] = list(values)
    outputs['recovery_area'] = [(sum(row) - .5 * (row[0] + row[-1])) / 5 for row in curves]
    outputs['group_pairs'] = [row['scores'][PAIR] for row in run(PAIR, groups)]
    count = round(.2 * graph.number_of_edges())
    edges = [{'remove_edges': [e for e in order if graph.has_edge(*e)][:count]} for order in orders]
    outputs['edge_pairs'] = [row['scores'][PAIR] for row in run(PAIR, edges)]

    # Calibrate shortest-path capacities on each intact design before any loss.
    cascades = [{'timeline': [dict(start='motter_lai', r=.2), dict(remove_nodes=[v]), dict(advance=10)]}
                for v in graph]
    reports = run([PAIR, 'operating_fraction'], cascades)
    outputs['cascade_pairs'] = [row['scores'][PAIR] for row in reports]
    outputs['operating'] = [row['scores']['operating_fraction'] for row in reports]
    outputs['stable'] = [int(row['termination'] == 'stable') for row in reports]

    # Fixed initial loads and capacities are identical across all designs.
    start = dict(start='local_load_sharing', initial_load=dict.fromkeys(graph, 1.),
                 capacities=dict.fromkeys(graph, 1.8), beta=0, overload_tolerance=1e-10)
    load = [{'timeline': [start, case, dict(advance=n)]} for case in nodes]
    outputs['load'] = []
    for row in run(['served_load', 'lost_load', 'pending_load'], load):
        scores = row['scores']
        assert abs(sum(scores.values()) - n) < 1e-8 and scores['pending_load'] == 0
        outputs['load'].append(scores['served_load'] / n)

    spread = [{'timeline': [dict(start='SIR', infected=[v], b=.12, d=.3), dict(advance=30)]} for v in graph]
    reports = run(['infected_count', 'recovered_count', 'peak_infected'], spread, trials=SIR_TRIALS)
    trials = [trial['scores'] for row in reports for trial in row['trials']]
    outputs['sir_reached'] = [(t['infected_count'] + t['recovered_count']) / n for t in trials]
    outputs['sir_peak'] = [t['peak_infected'] / n for t in trials]
    assert all(-1e-12 <= x <= 1 + 1e-12 for values in outputs.values() for x in values)
    return outputs


def replay(folder, family, replicate, edit, objective):
    reference, seed = network(family, replicate)
    name = f'{family}-{replicate}-{edit}-{objective}'
    if edit == 'base':
        actions = []
    else:
        design = json.loads((folder / 'designs' / (name + '.json')).read_text(encoding='utf8'))
        assert design['seed'] == seed and design['edges'] == [list(edge) for edge in reference.edges]
        actions = design['actions']
    shocks = scenarios(reference, seed)
    rows = []
    raw = {}
    for budget in BUDGETS if actions else (0,):
        subset = actions[:budget]
        graph = reference.copy()
        for move in subset:
            graph = modified(graph, move)
        metrics = {key: {} for key in OBJECTIVES}
        metrics['log_count'] = dict(measure='number_spanning_trees', log=True)
        scores = evaluate(reference, {'actions': subset}, metrics=metrics, connectivity='require', seed=seed)['scores']
        expected = spectral_reference(graph)
        expected['log_count'] = math.log(expected['number_spanning_trees'])
        error = max(abs(scores[k] - expected[k]) / max(abs(expected[k]), 1e-12) for k in metrics)
        assert error < 1e-8, (name, error)
        if objective in OBJECTIVES and budget == max(BUDGETS):
            assert math.isclose(scores[objective], design['after'], rel_tol=1e-9)
        values = run_cases(graph, shocks, seed + 50000)
        raw[budget] = values
        row = dict(family=family, replicate=replicate, seed=seed, edit=edit, objective=objective,
                   budget=budget, edges=graph.number_of_edges(), reference_error=error, **scores)
        row.update({k: float(np.mean(v)) for k, v in values.items()})
        rows.append(row)
    with gzip.open(folder / 'trials' / (name + '.json.gz'), 'wt', encoding='utf8') as stream:
        json.dump(raw, stream, allow_nan=False)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    folder = args.output
    tasks = [(f, i, 'base', 'original') for f in FAMILIES for i in range(REPLICATES)] + list(keys())
    (folder / 'trials').mkdir(exist_ok=False)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        data = Parallel(n_jobs=args.jobs, batch_size=1, verbose=10)(
            delayed(replay)(folder, *key) for key in tasks)
    with (folder / 'scores.csv').open('x', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0][0]), lineterminator='\n')
        writer.writeheader()
        for rows in data:
            writer.writerows(rows)
    print(sum(map(len, data)), 'independently scored designs and baselines')


if __name__ == '__main__':
    main()
