"""Generator families, degenerate parameter choices and downstream contracts."""

import random

import networkx as nx
import pytest

from graph_tiger.evaluation import evaluate
from graph_tiger.graphs import graph_loader, models


def test_registered_generators():
    for seed in [0, 17]:
        cases = {
            'ER': (dict(n=24, p=.2), nx.gnp_random_graph(24, .2, seed=seed)),
            'WS': (dict(n=24, m=4, p=.2), nx.watts_strogatz_graph(24, 4, .2, seed=seed)),
            'BA': (dict(n=24, m=2), nx.barabasi_albert_graph(24, 2, seed=seed)),
            'CSF': (dict(n=24, m=2, p=.5), nx.powerlaw_cluster_graph(24, 2, .5, seed=seed)),
            'SWAP': (dict(graph=nx.cycle_graph(12), swaps=2),
                     nx.double_edge_swap(nx.cycle_graph(12).copy(), nswap=2, max_tries=100, seed=seed)),
            'GNM': (dict(n=24, m=36), nx.gnm_random_graph(24, 36, seed=seed)),
            'RR': (dict(n=24, d=4), nx.random_regular_graph(4, 24, seed=seed)),
            'CL': (dict(weights=[2, 5] * 12), nx.expected_degree_graph([2, 5] * 12, selfloops=False, seed=seed)),
            'RGG': (dict(n=24, radius=.3), nx.random_geometric_graph(24, .3, seed=seed)),
            'SBM': (dict(sizes=[2, 2], p=[[1, 0], [0, 1]]), nx.Graph([(0, 1), (2, 3)])),
            'DCSBM': (dict(sizes=[2, 2], p=[[0, .25], [.25, 0]], theta=[0, 2, 2, 0]),
                      nx.empty_graph(4))
        }
        cases['DCSBM'][1].add_edge(1, 2)
        assert set(models) == set(cases) | {'ENT'}
        for key, (options, expected) in cases.items():
            state = random.getstate()
            g = graph_loader(key, seed=seed, **options)
            assert random.getstate() == state
            assert set(g) == set(expected)
            assert set(map(frozenset, g.edges)) == set(map(frozenset, expected.edges))
            assert set(g.edges) == set(graph_loader(key, seed=seed, **options).edges)
            assert not g.is_multigraph() and nx.number_of_selfloops(g) == 0
            pairs = sum(len(c) * (len(c) - 1) // 2 for c in nx.connected_components(g))
            assert evaluate(g, metrics='reachable_pairs')['scores']['reachable_pairs'] == pairs


def test_directed_generators():
    for key, options in [('ER', dict(n=4, p=1)), ('GNM', dict(n=4, m=12))]:
        graph = graph_loader(key, directed=True, seed=17, **options)
        assert graph.is_directed() and graph.size() == 12 and not nx.number_of_selfloops(graph)
    for key, options in [('SBM', {}), ('DCSBM', {'theta': [1] * 4})]:
        graph = graph_loader(key, sizes=[2, 2], p=[[0, 1], [0, 0]], directed=True, seed=17, **options)
        assert graph.is_directed() and set(graph.edges) == {(0, 2), (0, 3), (1, 2), (1, 3)}
    for key, options in [('ER', dict(n=4)), ('GNM', dict(n=4, m=2)), ('SBM', dict(sizes=[4], p=[[1]]))]:
        with pytest.raises(TypeError, match='directed'):
            graph_loader(key, directed='no', **options)
    with pytest.raises(ValueError):
        graph_loader('GNM', n=4, m=13, directed=True)


def test_enterprise():
    state = random.getstate()
    graph = graph_loader('ENT', n=3000, seed=17)
    assert graph.is_directed()
    assert random.getstate() == state
    assert nx.utils.graphs_equal(graph, graph_loader('ENT', n=3000, seed=17))
    assert list(graph) == list(range(3000)) and nx.number_of_selfloops(graph) == 0
    received = [graph.in_degree(v) / 3000 for v in graph]
    for rank, chance in [(0, .9), (9, .45), (27, .09)]:
        assert abs(received[rank] - chance) < .04
    assert max(received[90:]) < .01
    peers = [sum(v >= 90 for v in graph[u]) for u in graph]
    assert max(peers) <= 2 and sum(peers) / 3000 > 1.9

    assert graph.is_directed() and not graph.is_multigraph()
    assert graph_loader('ENT', n=0, peers=0).size() == 0
    complete = graph_loader('ENT', n=4, peers=4, simple=True, seed=17)
    assert set(complete.edges) == set(nx.complete_graph(4, create_using=nx.DiGraph).edges)
    assert graph_loader('ENT', n=5, servers=0, peers=0).size() == 0
    sparse = graph_loader('ENT', n=40, servers=0, peers=1, largest_component=True, seed=17)
    assert 1 < len(sparse) < 40 and nx.is_weakly_connected(sparse)
    for options in [dict(n=-1), dict(servers=1.5), dict(hubs=0), dict(peers=11), dict(peers=-1)]:
        with pytest.raises(ValueError):
            graph_loader('ENT', **{'n': 10, **options})


def test_generator_boundaries():
    for k in [0, 1]:
        graph = graph_loader('WS', n=8, m=k)
        assert len(graph) == 8 and graph.size() == 0
    for name, opts in [('ER', {'p': -1}), ('ER', {'p': float('nan')}), ('WS', {'m': -1}),
                       ('WS', {'p': 1.1}), ('CSF', {'m': 8}), ('BA', {'m': 0}),
                       ('GNM', {'m': 29}), ('RR', {'d': 8}), ('RGG', {'radius': -1})]:
        try:
            graph_loader(name, n=8, **opts)
        except ValueError:
            continue
        raise AssertionError((name, opts))
    assert graph_loader('CL', weights=[0, 0]).size() == 0
    for key, opts in [('CL', dict(weights=[-1, 1])), ('RR', dict(n=5, d=3)),
                      ('SBM', dict(sizes=[1, 2], p=[[.2]])),
                      ('SBM', dict(sizes=[1, 1], p=[[0, .2], [.3, 0]])),
                      ('DCSBM', dict(sizes=[2], p=[[.1]], theta=[1])), ('SBM', dict(sizes=[2], p=[[2]])),
                      ('DCSBM', dict(sizes=[3], p=[[1]], theta=[1.5, 1.5, 0])),
                      ('DCSBM', dict(sizes=[2], p=[[.5]], theta=[1, 0]))]:
        try:
            graph_loader(key, **opts)
        except ValueError:
            continue
        raise AssertionError(key)


def test_swap_ensemble():
    graph = nx.cycle_graph(12)
    nx.set_edge_attributes(graph, 4, 'minutes')
    fields = {'distance': 'minutes'}
    changed = graph_loader('SWAP', graph=graph, swaps=1, seed=17, edge_fields=fields,
                           edge_attributes=lambda u, v: {'minutes': 7})
    assert dict(graph.degree()) == dict(changed.degree())
    assert sum(not graph.has_edge(u, v) for u, v in changed.edges) == 2
    assert all(data['minutes'] == (4 if graph.has_edge(u, v) else 7) for u, v, data in changed.edges(data=True))
    assert nx.utils.graphs_equal(graph_loader('SWAP', graph=graph, swaps=0), graph)
    for invalid in [nx.empty_graph(5), nx.complete_graph(5), nx.MultiGraph(graph), graph]:
        with pytest.raises(ValueError):
            graph_loader('SWAP', graph=invalid, swaps=1, seed=17, max_tries=10)
    assert all(graph.has_edge(i, (i + 1) % 12) for i in range(12))


def test_component_selection():
    assert len(graph_loader('c4_no_bridge')) == 8
    assert set(graph_loader('c4_no_bridge', largest_component=True)) == {0, 1, 2, 3}
    assert len(graph_loader('o4', largest_component=True)) == 1
    assert not graph_loader('ER', n=0, largest_component=True)
    assert len(graph_loader('ER', n=4, p=0, largest_component=True)) == 1
    graph = nx.path_graph(['x', 'y', 'z'])
    graph['x']['y']['minutes'] = 3
    graph.add_node('isolated')
    part = graph_loader('SWAP', graph=graph, swaps=0, largest_component=True)
    assert set(part) == {'x', 'y', 'z'} and part['x']['y']['minutes'] == 3
    assert 'isolated' in graph
    with pytest.raises(ValueError, match='largest_component'):
        graph_loader('o4', largest_component='False')


def test_parallel_bridge_projection():
    for k in [2, 3]:
        key = 'c4_{}_bridge'.format(k)
        graph = graph_loader(key, simple=True)
        assert not graph.is_multigraph() and graph.size() == 9
        assert graph[2][4]['multiplicity'] == k
        assert nx.utils.graphs_equal(graph, graph_loader(key, simple=True, largest_component=True))
        assert graph_loader(key).number_of_edges(2, 4) == k
        assert evaluate(graph, metrics='reachable_pairs', edge_fields={'strength': 'multiplicity'})['scores'] == {
            'reachable_pairs': 28}


def main():
    test_registered_generators()
    test_directed_generators()
    test_enterprise()
    test_generator_boundaries()
    test_component_selection()
    test_parallel_bridge_projection()
    test_swap_ensemble()


if __name__ == '__main__':
    main()
