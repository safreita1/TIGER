"""Black-box usage checks. Run as a script from outside the checkout with a wheel installed."""

from itertools import combinations
import math
from random import Random

import networkx as nx
import numpy as np

from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures
from graph_tiger.optimization import optimize
from graph_tiger.service import delivery


def check_atlas(order):
    """Compare every candidate pair with independent full adjacency and Laplacian spectra."""

    checked = 0
    largest_error = 0
    for graph in nx.graph_atlas_g():
        if not 3 <= len(graph) <= order or not nx.is_connected(graph):
            continue
        missing = list(nx.non_edges(graph))
        if len(missing) < 2:
            continue
        original = nx.to_numpy_array(graph)
        scores = []
        for (i, j), (a, b) in combinations(missing, 2):
            matrix = original.copy()
            matrix[i, j] = matrix[j, i] = matrix[a, b] = matrix[b, a] = 1
            lap = np.diag(matrix.sum(axis=1)) - matrix
            scores.append([np.linalg.eigvalsh(lap)[1], np.linalg.eigvalsh(matrix)[-1],
                           math.log(np.exp(np.linalg.eigvalsh(matrix)).mean())])
        for column, metric in enumerate(['algebraic_connectivity', 'spectral_radius', 'natural_connectivity']):
            for direction in ['maximize', 'minimize']:
                expected = (max if direction == 'maximize' else min)(s[column] for s in scores)
                plan = optimize(graph, 'add_edge', 2, metric, direction, spend='exact',
                                candidates=missing, method='joint', seed=17)
                assert plan['spent'] == 2 and plan['metadata']['optimal']
                assert plan['metadata']['evaluations'] == len(scores)
                assert np.array_equal(nx.to_numpy_array(graph), original)
                error = abs(expected - plan['after'])
                assert error < 1e-9, (graph.edges, metric, plan, expected)
                checked += 1
                largest_error = max(largest_error, error)
    return checked, largest_error


def check_portfolios(trials):
    """Enumerate all affordable bundles, including empty and jointly useful pairs."""

    rng = Random(711)
    for _ in range(trials):
        graph = nx.cycle_graph(6)
        candidates = rng.sample(sorted(nx.non_edges(graph)), 5)
        costs = [rng.randint(1, 4) for e in candidates]
        cases = [rng.sample(list(graph.edges), 3) for _ in range(3)]
        pool = [dict(added=[e], cost=c) for e, c in zip(candidates, costs)]
        budget = rng.randint(1, 6)
        expected = []
        for mask in range(1 << len(pool)):
            chosen = [i for i in range(len(pool)) if mask & (1 << i)]
            if sum(costs[i] for i in chosen) > budget:
                continue
            service = []
            for outage in cases:
                current = graph.copy()
                current.add_edges_from(candidates[i] for i in chosen)
                current.remove_edges_from(outage)
                service.append(sum(nx.has_path(current, u, v) for u, v in combinations(graph, 2)))
            expected.append(min(service))
        for solver in ['enumerate', 'beam']:
            plan = optimize(graph, 'portfolio', budget, 'reachable_pairs', 'maximize', method='joint',
                            solver=solver, beam_width=32, candidates=pool, aggregate='min',
                            scenarios=[{'remove_edges': s} for s in cases], seed=29)
            assert plan['after'] == max(expected) and plan['spent'] <= budget
            assert plan['metadata']['optimal'] == (solver == 'enumerate')
    return 2 * trials


def check_timelines():
    checked = 0
    for seed in [3, 19, 41]:
        graph = nx.watts_strogatz_graph(12, 4, 0.15, seed=seed)
        for model in ['SIS', 'SIR', 'independent_cascade']:
            start = ({'start': model, 'seeds': [0], 'probability': 1} if model == 'independent_cascade'
                     else {'start': model, 'infected': [0], 'b': 1, 'd': 0})
            metric = 'active_count' if model == 'independent_cascade' else 'infected_count'
            for before in range(4):
                for cut in [1, 3, 7]:
                    current = graph.copy()
                    active = frontier = {0}
                    for step in range(5):
                        if step == before:
                            current.remove_node(cut)
                            active = active - {cut}
                            frontier = frontier - {cut}
                        frontier = {v for u in frontier for v in current[u]} - active
                        active = active | frontier
                    case = {'timeline': [start, {'advance': before}, {'remove_nodes': [cut]}, {'advance': 5 - before}]}
                    report = evaluate(graph, metrics=metric, scenarios=case, trace=True, seed=seed)
                    assert report['scores'][metric] == len(active)
                    assert report['cases'][0]['trace'][-1]['time'] == 5
                    checked += 1
    return checked


def check_delivery(trials):
    rng = Random(7112)
    for seed in range(trials):
        graph = nx.random_tree(10, seed=seed) if hasattr(nx, 'random_tree') else nx.random_labeled_tree(10, seed=seed)
        for a, b in graph.edges:
            graph[a][b]['capacity'] = rng.randint(1, 15)
        trips = [(a, b, rng.randint(1, 9)) for a, b in rng.sample(list(combinations(graph, 2)), 10)]
        result = delivery(graph, trips)
        limits = [1.] * len(trips)
        for a, b, data in graph.edges(data=True):
            trial = graph.copy()
            trial.remove_edge(a, b)
            left = nx.node_connected_component(trial, a)
            ids = [i for i, (x, y, units) in enumerate(trips) if (x in left) != (y in left)]
            load = sum(trips[i][2] for i in ids)
            for i in ids:
                limits[i] = min(limits[i], data['capacity'] / load)
        expected = sum(limit * t[2] for limit, t in zip(limits, trips))
        assert abs(expected - result['delivered']) < 1e-10
    return trials


def test_independent_usage():
    assert check_atlas(5)[0] > 80
    check_portfolios(10)
    check_delivery(15)
    assert check_timelines() == 108


def main():
    print('Atlas comparisons and maximum error', check_atlas(6))
    print('Portfolio comparisons', check_portfolios(250))
    print('Weighted demand comparisons', check_delivery(500))
    print('Timed interventions', check_timelines())
    regimes = sample_failures(nx.path_graph(10), regimes=[(3, 0), (1, 1)], trials=20000, seed=29)
    probability = sum(bool(case['remove_nodes']) for case in regimes) / len(regimes)
    assert abs(probability - 0.25) < .015
    print('Shared-regime empirical rate', probability)


if __name__ == '__main__':
    main()
