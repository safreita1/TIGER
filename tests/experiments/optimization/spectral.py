"""Generate the shared, fixed-budget spectral design panel. See README.md."""

import argparse
import json
from pathlib import Path
from random import Random

import networkx as nx
from joblib import Parallel, delayed, parallel_config

from graph_tiger.optimization import optimize, _pool


OBJECTIVES = ('spectral_radius', 'spectral_gap', 'natural_connectivity',
              'algebraic_connectivity', 'effective_resistance', 'number_spanning_trees')
FAMILIES = ('er', 'ba', 'ws', 'sbm')
BUDGETS = (1, 3, 5)
REPLICATES = 5
CONTROLS = 5


def network(family, replicate):
    """Draw connected graphs without dropping vertices. Preserve seed and edge order."""
    seed = 12000 + 1000 * FAMILIES.index(family) + 100 * replicate
    for number in range(seed, seed + 100):
        if family == 'er':
            graph = nx.gnm_random_graph(50, 100, seed=number)
        elif family == 'ba':
            graph = nx.barabasi_albert_graph(50, 2, seed=number)
        elif family == 'ws':
            graph = nx.watts_strogatz_graph(50, 4, .15, seed=number)
        else:
            graph = nx.stochastic_block_model([25, 25], [[.15, .016], [.016, .15]], seed=number)
        if nx.is_connected(graph):
            result = nx.empty_graph(50)
            result.add_edges_from(sorted(tuple(sorted(edge)) for edge in graph.edges))
            return result, number
    raise RuntimeError('no connected draw')


def modified(graph, move):
    """Replay a single complete move independently of the TIGER scorer."""
    new = graph.copy()
    old = move.get('removed', [])
    added = move['added']
    assert all(new.has_edge(*e) for e in old)
    assert all(u != v and not new.has_edge(u, v) for u, v in added)
    new.remove_edges_from(old)
    new.add_edges_from(added)
    return new


def random_moves(graph, action, mode, budget, seed):
    rng = Random(seed)
    moves = []
    for _ in range(budget):
        pool = list(_pool(graph, action, mode, None))
        rng.shuffle(pool)
        for move in pool:
            changed = modified(graph, move)
            if nx.is_connected(changed):
                moves.append(move)
                graph = changed
                break
        else:
            raise RuntimeError('no feasible control')
    return moves


def design(folder, family, replicate, edit, objective):
    path = folder / f'{family}-{replicate}-{edit}-{objective}.json'
    graph, seed = network(family, replicate)
    degree = dict(graph.degree)
    action, mode = ('rewire_edge', 'degree_preserving') if edit == 'swap' else ('add_edge', None)
    limit = max(BUDGETS)
    row = dict(family=family, replicate=replicate, seed=seed, edit=edit, objective=objective,
               nodes=len(graph), edges=list(graph.edges))
    if objective.startswith('random'):
        draw = seed * 100 + int(objective[6:])
        row.update(actions=random_moves(graph, action, mode, limit, draw), selection_seed=draw)
    else:
        direction = 'minimize' if objective == 'effective_resistance' else 'maximize'
        plan = optimize(graph, action, limit, objective, direction, mode=mode, method='greedy',
                        budget_unit='swaps' if mode else 'replacements', max_evaluations=500000,
                        connectivity='require', spend='exact', seed=seed)
        assert plan['spent'] == limit and plan['metadata']['skipped'] == 0, plan
        row.update(actions=plan['actions'], selection_seed=seed, before=plan['before'], after=plan['after'],
                   evaluations=plan['metadata']['evaluations'], direction=direction)
    assert len(row['actions']) == limit
    for move in row['actions']:
        graph = modified(graph, move)
        assert nx.is_connected(graph)
        if mode:
            assert dict(graph.degree) == degree
    path.write_text(json.dumps(row, indent=1), encoding='utf8')
    return path.name


def keys():
    methods = OBJECTIVES + tuple(f'random{i}' for i in range(CONTROLS))
    for edit in ('swap', 'add'):
        for objective in methods:
            for i in range(REPLICATES):
                for family in FAMILIES:
                    yield family, i, edit, objective


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    folder = args.output / 'designs'
    folder.mkdir(parents=True, exist_ok=False)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        files = Parallel(n_jobs=args.jobs, batch_size=1, verbose=10)(
            delayed(design)(folder, *key) for key in keys())
    print(len(files), 'validated five-step sequences')


if __name__ == '__main__':
    main()
