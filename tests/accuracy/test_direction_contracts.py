"""Check the graph conventions in MEA-06, UTL-03 and TST-01 on small exact examples."""

import networkx as nx
import numpy as np

from graph_tiger.measures import run_measure
from graph_tiger.service import delivery, pair_service
from graph_tiger.structure import specified_pair_reachability
from graph_tiger.utils import get_adjacency_spectrum, get_laplacian_spectrum


def test_radius_by_direction_and_order():
    fields = {'strength': 'flow'}
    for nodes in ('ABC', 'CBA'):
        graph = nx.DiGraph()
        graph.add_nodes_from(nodes)
        graph.add_weighted_edges_from([('A', 'B', 1), ('B', 'C', 2), ('C', 'A', 4)], weight='flow')
        assert np.isclose(run_measure(graph, 'spectral_radius', edge_fields=fields, raw=True), 2)
        assert np.isclose(run_measure(graph, 'spectral_radius', edge_fields=fields,
                                      raw=True, normalized=True, weight_bound=4), .25)
        graph.add_edge('C', 'D', flow=100)
        assert np.isclose(run_measure(graph, 'spectral_radius', edge_fields=fields, raw=True), 2)
        graph['A']['B']['flow'] = 0
        assert run_measure(graph, 'spectral_radius', edge_fields=fields, raw=True) == 0
    for n in (99, 100, 101):
        graph = nx.cycle_graph(n, create_using=nx.DiGraph)
        assert np.isclose(run_measure(graph, 'spectral_radius', raw=True), 1)


def test_weighted_cycle_and_sparse_component():
    opts = dict(edge_fields={'strength': 'flow'}, raw=True)
    for n in (99, 101, 500):
        graph = nx.cycle_graph(n, create_using=nx.DiGraph)
        for u, v in graph.edges():
            graph[u][v]['flow'] = 2.0 if u < n // 2 else .5
        exact = 2 ** ((2 * (n // 2) - n) / n)
        assert np.isclose(run_measure(graph, 'spectral_radius', **opts), exact)
    graph = nx.cycle_graph(110, create_using=nx.DiGraph)
    graph.add_edges_from((i, (i + 7) % 110) for i in range(110))
    assert np.isclose(run_measure(graph, 'spectral_radius', raw=True), 2)


def test_symmetric_domain():
    graph = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    for routine in (get_adjacency_spectrum, get_laplacian_spectrum):
        for backend in ('cpu', 'gpu', 'auto'):
            with np.testing.assert_raises_regex(ValueError, 'undirected'):
                routine(graph, backend=backend)
    for method in ('natural_connectivity', 'algebraic_connectivity', 'spectral_gap'):
        with np.testing.assert_raises_regex(ValueError, 'undirected'):
            run_measure(graph, method)
    with np.testing.assert_raises_regex(ValueError, 'CPU'):
        run_measure(graph, 'spectral_radius', backend='gpu')


def test_directed_distance_scale():
    graph = nx.cycle_graph(4, create_using=nx.DiGraph)
    for length in [2, 120]:
        nx.set_edge_attributes(graph, length, 'minutes')
        options = dict(edge_fields={'distance': 'minutes'}, raw=True, normalized=True)
        assert run_measure(graph, 'average_distance', weight_bound=length, **options) == 1
        assert np.isclose(run_measure(graph, 'average_inverse_distance',
                                      ideal_efficiency=1/length, **options), 11/18)
    graph.remove_edge(3, 0)
    with np.testing.assert_raises(nx.NetworkXError):
        run_measure(graph, 'average_distance', raw=True)


def test_directed_requests():
    graph = nx.DiGraph([(1, 2), (2, 1), (2, 3)])
    assert specified_pair_reachability(graph, [(1, 3, 8), (3, 1, 2)]) == .8
    assert specified_pair_reachability(graph, [(3, 1), (9, 2), (1, 3)]) == 1/3
    after = graph.copy()
    after.remove_node(3)
    assert pair_service(graph, after, block_size=1)['reachable_pair_retention'] == .5
    with np.testing.assert_raises(ValueError):
        pair_service(graph, graph.to_undirected())


def test_capacity_per_direction():
    requests = [('A', 'B', 8), ('B', 'A', 8)]
    g = nx.Graph()
    g.add_edge('A', 'B', capacity=10)
    assert delivery(g, requests)['delivered'] == 10
    h = g.to_directed()
    assert delivery(h, requests)['delivered'] == 16
    assert delivery(h, requests, shared_capacity=True)['delivered'] == 10
    assert delivery(h, requests, blocked_edges=[('A', 'B')])['delivered'] == 8
    assert h.has_edge('A', 'B')
    h['A']['B']['capacity'] = 3
    assert delivery(h, requests)['delivered'] == 11
    with np.testing.assert_raises(ValueError):
        delivery(h, requests, shared_capacity=True)


def main():
    test_radius_by_direction_and_order()
    test_weighted_cycle_and_sparse_component()
    test_symmetric_domain()
    test_directed_distance_scale()
    test_directed_requests()
    test_capacity_per_direction()


if __name__ == '__main__':
    main()
