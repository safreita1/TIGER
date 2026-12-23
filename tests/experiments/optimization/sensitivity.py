"""Check the capacity assumption and compare direct service optimization out of sample."""

import argparse
import csv
import json
from pathlib import Path
from random import Random

import networkx as nx
from joblib import Parallel, delayed, parallel_config

from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures
from graph_tiger.optimization import optimize, _pool
from .spectral import FAMILIES, OBJECTIVES, REPLICATES, keys, modified, network
from .resilience import PAIR


def fixed_capacity(folder, family, replicate, edit, objective):
    graph, seed = network(family, replicate)
    path = folder / 'designs' / f'{family}-{replicate}-{edit}-{objective}.json'
    actions = [] if edit == 'base' else json.loads(path.read_text(encoding='utf8'))['actions']
    # The process starts before the design is applied. No time elapses before the shock.
    start = [dict(start='motter_lai', r=.2), dict(decision='design')]
    timelines = [start + [dict(remove_nodes=[v]), dict(advance=10)] for v in graph]
    timelines.append(start + [dict(advance=10)])
    results = evaluate(graph, {'actions': actions}, metrics=PAIR, aggregate='mean', seed=seed,
                       scenarios=[dict(timeline=events) for events in timelines])['cases']
    values = [case['scores'][PAIR] for case in results]
    return dict(family=family, replicate=replicate, seed=seed, edit=edit, objective=objective,
                fixed_pairs=sum(values[:-1]) / len(graph), no_trigger=values[-1],
                unstable=sum(case['termination'] != 'stable' for case in results[:-1]))


def held_out(family, replicate, edit):
    graph, seed = network(family, replicate)
    action, mode = ('add_edge', None) if edit == 'add' else ('rewire_edge', 'degree_preserving')
    pool = list(_pool(graph, action, mode, None))
    Random(seed + 60000).shuffle(pool)
    moves = []
    for move in pool:
        if nx.is_connected(modified(graph, move)):
            moves.append(move)
            if len(moves) == 100:
                break
    assert len(moves) == 100
    candidates = moves if mode else [move['added'][0] for move in moves]
    train = sample_failures(graph, count=10, trials=50, seed=seed + 70000)
    test = sample_failures(graph, count=10, trials=200, seed=seed + 80000)
    rows = []
    for objective in OBJECTIVES + (PAIR, 'random', 'original'):
        if objective == 'original':
            plan = None
        elif objective == 'random':
            plan = {'actions': [moves[0]]}
        else:
            plan = optimize(graph, action, 1, objective,
                            'minimize' if objective == 'effective_resistance' else 'maximize',
                            mode=mode, candidates=candidates, seed=seed, spend='exact', connectivity='require',
                            budget_unit='swaps' if mode else 'replacements',
                            scenarios=train if objective == PAIR else None, aggregate='mean')
            assert plan['spent'] == 1
        score = evaluate(graph, plan, metrics=PAIR, scenarios=test, seed=seed, aggregate='mean')['scores'][PAIR]
        rows.append(dict(family=family, replicate=replicate, seed=seed, edit=edit, objective=objective,
                         test_pairs=score, actions=json.dumps(plan['actions'] if plan else [])))
    return rows


def save(path, rows):
    with path.open('x', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    originals = [(f, i, 'base', 'original') for f in FAMILIES for i in range(REPLICATES)]
    with parallel_config(backend='loky', inner_max_num_threads=1):
        run = Parallel(n_jobs=args.jobs, batch_size=1, verbose=10)
        fixed = run(delayed(fixed_capacity)(args.output, *key) for key in originals + list(keys()))
        save(args.output / 'fixed.csv', fixed)
        checks = run(delayed(held_out)(f, i, edit) for f, i, _, _ in originals for edit in ('add', 'swap'))
        save(args.output / 'held-out.csv', [row for rows in checks for row in rows])


if __name__ == '__main__':
    main()
