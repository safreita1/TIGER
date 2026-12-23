from itertools import combinations

import networkx as nx
import numpy as np
from scipy.linalg import expm
from scipy.special import logsumexp

from graph_tiger.evaluation import evaluate
from graph_tiger.measures import get_measures
from graph_tiger.optimization import optimize
from ..fixtures.graphs import joined_cliques


def actions(graph):
    edges = sorted(tuple(sorted(e)) for e in graph.edges)
    missing = sorted(tuple(sorted(e)) for e in nx.non_edges(graph))
    for v in graph:
        yield 'remove_node', (v,), (), ()
    for e in edges:
        yield 'remove_edge', (), (e,), ()
    for f in missing:
        yield 'add_edge', (), (), (f,)
    for e in edges:
        for f in missing:
            yield 'replacement', (), (e,), (f,)
            if set(e) & set(f):
                yield 'fixed_endpoint', (), (e,), (f,)
    for e, f in combinations(edges, 2):
        if set(e) & set(f):
            continue
        for a, b in (f, f[::-1]):
            new = (tuple(sorted((e[0], a))), tuple(sorted((e[1], b))))
            if all(pair in missing for pair in new):
                yield 'degree_preserving', (), (e, f), tuple(sorted(new))


def min_vertex_cut(graph):
    for k in range(len(graph) - 1):
        for cut in combinations(graph, k):
            if not nx.is_connected(graph.subgraph(set(graph) - set(cut))):
                return k
    return len(graph) - 1


def min_edge_cut(graph):
    nodes = list(graph)
    best = len(nodes) - 1
    for k in range(1, len(nodes)):
        for side in combinations(nodes[:-1], k):
            best = min(best, sum((u in side) != (v in side) for u, v in graph.edges))
    return best


def reference(graph):
    # The fixture and its permitted successors are connected and nonbipartite.
    n, m = len(graph), graph.size()
    assert nx.is_connected(graph) and not nx.is_bipartite(graph)
    d = np.asarray(nx.floyd_warshall_numpy(graph, weight=None))[np.triu_indices(n, 1)]
    a = nx.to_numpy_array(graph, weight=None)
    lap = np.diag(a.sum(axis=0)) - a
    vals, vecs = np.linalg.eigh(a)
    mu = np.linalg.eigvalsh(lap)
    odd = np.diag((expm(a) - expm(-a)) / 2)
    err = np.log10(np.abs(vecs[:, -1])) - 0.5 * np.log10(odd / np.sinh(vals[-1]))
    scaling = np.sqrt(np.mean(err**2))
    triangles = np.diag(a @ a @ a)
    deg = a.sum(axis=0)
    clustering = np.mean(triangles / np.maximum(1, deg * (deg - 1)))
    # The generalized index is requested at full rank for this coverage case.
    return {
        'node_connectivity': min_vertex_cut(graph),
        'edge_connectivity': min_edge_cut(graph),
        'diameter': int(d.max()),
        'average_distance': d.mean(),
        'average_inverse_distance': np.mean(1 / d),
        'average_vertex_betweenness': (d - 1).sum() / n,
        'average_edge_betweenness': d.sum() / m,
        'average_clustering_coefficient': clustering,
        'largest_connected_component': n,
        'spectral_radius': vals[-1],
        'spectral_gap': vals[-1] - vals[-2],
        'natural_connectivity': logsumexp(vals) - np.log(n),
        'spectral_scaling': scaling,
        'generalized_robustness_index': scaling,
        'algebraic_connectivity': mu[1],
        'number_spanning_trees': round(np.linalg.det(lap[:-1, :-1])),
        'effective_resistance': n * np.trace(np.linalg.pinv(lap)),
    }


def same(x, y):
    return abs(x - y) <= 1e-10 + 1e-10 * max(abs(x), abs(y))


def test_objective_matrix():
    graph = joined_cliques()
    baseline = reference(graph)
    assert set(get_measures()) == set(baseline)
    cases = {}
    cache = {}
    for name, nodes, old, new in actions(graph):
        target = graph.copy()
        target.remove_nodes_from(nodes)
        target.remove_edges_from(old)
        target.add_edges_from(new)
        key = tuple(target), tuple(sorted(target.edges))
        if key not in cache:
            cache[key] = reference(target)
        cases.setdefault(name, []).append(cache[key])

    assert [len(v) for v in cases.values()] == [8, 15, 13, 195, 94, 49]
    count = 0
    for name, targets in cases.items():
        mode = name if name in ['replacement', 'fixed_endpoint', 'degree_preserving'] else None
        action = 'rewire_edge' if mode else name
        cost = 2 if mode == 'degree_preserving' else 1
        for metric in baseline:
            for direction, select in [('minimize', min), ('maximize', max)]:
                expected = select(values[metric] for values in targets)
                plan = optimize(graph, action, cost, metric, direction, mode=mode,
                                seed=29, spend='exact', connectivity='require')
                case = name, metric, direction
                assert plan['spent'] == cost, case
                assert same(plan['before'], baseline[metric]), case
                assert same(plan['after'], expected), (case, plan['after'], expected)
                if metric == 'largest_connected_component' and action in ('add_edge', 'remove_edge'):
                    # Every connected result has all eight nodes. Verify one construction.
                    assert plan['metadata']['optimal'] and plan['metadata']['evaluations'] == 1, case
                    assert plan['after'] == len(graph), case
                else:
                    assert plan['metadata']['evaluations'] == len(targets), case
                report = evaluate(graph, plan, metrics=metric)
                assert same(report['scores'][metric], expected), case
                count += 1
    assert count == 204


def main():
    test_objective_matrix()


if __name__ == '__main__':
    main()
