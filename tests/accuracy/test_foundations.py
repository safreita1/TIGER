"""Small algebraic and route references for the introductory chapters."""

from itertools import product

import networkx as nx
import numpy as np

from graph_tiger.attacks import run_attack_method
from graph_tiger.evaluation import evaluate
from graph_tiger.measures import run_measure
from graph_tiger.optimization import optimize
from graph_tiger.service import alternative_paths, delivery


def test_routes_and_order():
    graph = nx.cycle_graph([1, 2, 3, 6])
    assert alternative_paths(graph, 2, 3) == [[2, 3], [2, 1, 6, 3]]
    graph.remove_edge(2, 3)
    assert delivery(graph, [(2, 3, 8)])['delivered'] == 8
    assert delivery(graph, [(2, 3, 8)])['paths'] == [[2, 1, 6, 3]]
    graph.remove_edge(1, 6)
    assert delivery(graph, [(2, 3, 8)])['delivered'] == 0
    graph = nx.path_graph(3)
    for first, second, reached in [((1, 2), (0, 1), 2), ((0, 1), (1, 2), 3)]:
        events = [dict(start='SIS', infected=[0], b=1, d=0),
                  dict(actions=[dict(removed=[second])]), dict(advance=1),
                  dict(actions=[dict(removed=[first], added=[second])]), dict(advance=1)]
        result = evaluate(graph, metrics='infected_count', scenarios={'timeline': events}, seed=29)
        assert result['scores']['infected_count'] == reached


def test_grounded_and_projected_identities():
    graph = nx.path_graph(4)
    lap = nx.laplacian_matrix(graph).toarray().astype(float)
    inverse = np.linalg.pinv(lap)
    for signal in [np.ones(4), np.arange(4), np.array([1., -1., 1., -1.])]:
        energy = sum((signal[u] - signal[v]) ** 2 for u, v in graph.edges)
        assert abs(signal @ lap @ signal - energy) < 1e-12
    probes = np.asarray(list(product([-1., 1.], repeat=4)))
    assert abs(np.mean(np.sum((probes @ inverse) * probes, axis=1)) - np.trace(inverse)) < 1e-12
    assert abs(np.mean(np.sum((probes @ inverse) ** 2, axis=1)) - np.linalg.norm(inverse) ** 2) < 1e-12
    for u, v in nx.non_edges(graph):
        b = np.eye(4)[u] - np.eye(4)[v]
        x = np.r_[np.linalg.solve(lap[:-1, :-1], b[:-1]), 0.]
        assert np.allclose(x - x.mean(), inverse @ b)
        current = graph.copy()
        current.add_edge(u, v)
        rebuilt = nx.laplacian_matrix(current).toarray()
        assert np.allclose(lap + np.outer(b, b), rebuilt)
        for metric, direction in [('effective_resistance', 'minimize'), ({'number_spanning_trees': dict(log=True)}, 'maximize')]:
            plan = optimize(graph, 'add_edge', 1, metric, direction, candidates=[(u, v)],
                            numerics={'update': 'low_rank'})
            expected = (4 * np.trace(np.linalg.pinv(rebuilt)) if direction == 'minimize'
                        else np.linalg.slogdet(rebuilt[:-1, :-1])[1])
            assert plan['metadata']['updates'] == 1 and abs(plan['after'] - expected) < 1e-10


def test_dense_sparse_boundary():
    for n in [99, 100, 101]:
        for graph, frequency, resistance in [(nx.path_graph(n), 1, n * (n ** 2 - 1) / 6),
                                             (nx.cycle_graph(n), 2, n * (n ** 2 - 1) / 12)]:
            expected = 2 - 2 * np.cos(frequency * np.pi / n)
            assert abs(run_measure(graph, 'algebraic_connectivity', raw=True) - expected) < 1e-9
            assert abs(run_measure(graph, 'effective_resistance', raw=True) / resistance - 1) < 1e-9


def test_disruption_and_target_selection():
    ring = nx.cycle_graph('ABCD')
    metrics = ['reachable_pairs', 'retained_efficiency']
    loss = evaluate(ring, {'actions': [{'removed': [('A', 'D')]}]}, metrics=metrics)['scores']
    assert loss['reachable_pairs'] == 6
    assert abs(loss['retained_efficiency'] - (3 + 1 + 1 / 3) / 5) < 1e-12

    path = nx.path_graph('ABCDEF')
    for count, edges, lost in [(1, [('C', 'D')], 9), (2, [('B', 'C'), ('D', 'E')], 12)]:
        result = optimize(path, 'remove_edge', count, 'reachable_pairs', 'minimize', method='joint')
        assert result['actions'][0]['removed'] == edges
        assert result['before'] - result['after'] == lost
    ring.add_edge('A', 'E')
    for method, expected in [('id_node', ['A', 'B']), ('rd_node', ['A', 'C'])]:
        assert run_attack_method(ring.copy(), method=method, k=2, seed=29) == expected


def test_graph_atlas_measures():
    """Check connected, fragmented and singleton graphs through seven nodes."""

    for graph in nx.graph_atlas_g():
        n = len(graph)
        if not n:
            continue
        components = list(nx.connected_components(graph))
        connected = len(components) == 1
        distances = [d for _, paths in nx.all_pairs_shortest_path_length(graph) for d in paths.values() if d]
        pairs = len(distances) // 2
        adjacency = nx.to_numpy_array(graph)
        lap = np.diag(adjacency.sum(axis=0)) - adjacency
        values = np.linalg.eigvalsh(adjacency)
        expected = {
            'diameter': max(distances, default=0) if connected else None,
            'average_distance': sum(distances) / max(1, len(distances)) if connected else None,
            'average_inverse_distance': sum(1 / d for d in distances) / max(1, n * (n - 1)),
            'spectral_radius': values[-1],
            'spectral_gap': values[-1] - values[-2] if n > 1 else 0.,
            'natural_connectivity': np.log(np.exp(values).mean()),
            'algebraic_connectivity': np.linalg.eigvalsh(lap)[1] if n > 1 else 0.,
            'number_spanning_trees': round(np.linalg.det(lap[1:, 1:])),
            'effective_resistance': n * np.trace(np.linalg.pinv(lap)) if connected else np.inf,
            'largest_connected_component': max(map(len, components)),
            'component_count': len(components),
            'reachable_pairs': pairs,
            'average_vertex_betweenness': (sum(distances) / 2 - pairs) / n,
            'average_edge_betweenness': sum(distances) / (2 * max(1, graph.size())),
            'average_clustering_coefficient': np.mean([
                graph.subgraph(graph[v]).size() / max(1, len(graph[v]) * (len(graph[v]) - 1) / 2)
                for v in graph])
        }
        result = evaluate(graph, metrics=list(expected), seed=9)
        for name, value in expected.items():
            actual = result['scores'][name]
            if value is None:
                assert actual is None
            else:
                assert np.isclose(actual, value, rtol=1e-8, atol=1e-9), (name, graph.edges, actual, value)


def main():
    test_graph_atlas_measures()
    test_routes_and_order()
    test_grounded_and_projected_identities()
    test_dense_sparse_boundary()
    test_disruption_and_target_selection()


if __name__ == '__main__':
    main()
