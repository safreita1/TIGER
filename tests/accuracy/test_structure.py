"""Hand counts, exact cuts, analytic spectra and reference populations."""

import networkx as nx
import numpy as np
import pytest

from graph_tiger.evaluation import evaluate
from graph_tiger.indices import resistance_estimates
from graph_tiger.optimization import optimize
from graph_tiger.structure import structural_scores


def score(graph, name, **options):
    return evaluate(graph, metrics=name, measure_options={name: options})['scores'][name]


def test_three_pair_populations_and_repair():
    graph = nx.Graph([(0, 1), (2, 3)])
    names = ['reachable_pairs', 'reference_pair_fraction', 'reachable_pair_retention',
             'largest_connected_component', 'binary_connectivity', 'reference_efficiency_ratio']
    settings = dict(reachable_pairs=dict(normalized=True), largest_connected_component=dict(normalized=True))
    removed = evaluate(graph, scenarios={'timeline': [{'remove_nodes': [3]}]}, metrics=names,
                       measure_options=settings)
    assert removed['scores'] == dict(zip(names, [1/3, 1/6, .5, 2/3, 0, .5]))
    plan = optimize(graph, 'add_edge', 1, 'reference_pair_fraction', 'maximize', method='joint')
    result = evaluate(graph, plan, metrics=names, measure_options=settings)
    assert result['scores'] == pytest.approx(dict(zip(names, [1, 1, 1, 1, 1, 13/6])))
    assert score(graph, 'specified_pair_reachability', pairs=[(1, 0, 2), (0, 3), (1, 9)]) == .5
    assert score(graph, 'specified_pair_reachability', pairs=[]) is None
    for n in (0, 1):
        g = nx.empty_graph(n)
        assert score(g, 'reachable_pairs', normalized=True) == score(g, 'reference_pair_fraction') == 0
        assert score(g, 'binary_connectivity') == score(g, 'largest_connected_component', normalized=True) == n
        assert score(g, 'reference_efficiency_ratio') is None


def test_new_relays_can_route_but_do_not_enlarge_the_reference_population():
    plan = {'actions': [dict(relays=[3], added=[(0, 3), (2, 3)])]}
    scores = evaluate(nx.path_graph(3), plan, metrics=['reference_pair_fraction',
                                                       'reference_efficiency_ratio'])['scores']
    assert scores == dict(reference_pair_fraction=1, reference_efficiency_ratio=1)


def test_structural_scores_and_replay():
    graph = nx.cycle_graph(4)
    options = dict(triangle_support=dict(edge=(0, 1)), specified_pair_reachability=dict(pairs=[(0, 2)]),
                   eccentricity=dict(node=0), vertex_score=dict(node=0, kind='degree'),
                   edge_score=dict(edge=(1, 0), kind='betweenness'),
                   alternative_betweenness=dict(node=0, k=2),
                   modularity=dict(communities=[[0, 1], [2, 3]]),
                   boundary_size=dict(group=[1, 2]), subgraph_size=dict(kind='core', k=2),
                   disjoint_paths=dict(source=0, target=1),
                   fault_tolerant_routes=dict(hops=2, failures=1))
    options.update(largest_connected_component=dict(normalized=True),
                   algebraic_connectivity=dict(laplacian='normalized'))
    expected = dict(binary_connectivity=1, largest_connected_component=1, specified_pair_reachability=1,
                    eccentricity=2, radius=2, vertex_score=2/3, edge_score=1/3, alternative_betweenness=.5,
                    modularity=0, boundary_size=2, subgraph_size=4, disjoint_paths=2,
                    fault_tolerant_routes=1, transitivity=0, conductance=.5,
                    triangle_support=0, weighted_transitivity=0, algebraic_connectivity=1)
    assert set(expected) == set(structural_scores) | {'largest_connected_component', 'algebraic_connectivity'}
    assert evaluate(graph, metrics=list(expected), measure_options=options)['scores'] == pytest.approx(expected)
    for name in expected:
        plan = optimize(graph, 'add_edge', 1, name, 'maximize', measure_options=options, spend='exact')
        assert plan['before'] == pytest.approx(expected[name])
        assert plan['after'] == pytest.approx(evaluate(graph, plan, metrics=name)['scores'][name])


def test_local_scores_and_regions():
    graph = nx.path_graph(4)
    for kind, value in zip(['degree', 'product', 'sum', 'min', 'max'], [1, 2, 3, 1, 2]):
        assert score(graph, 'edge_score', kind=kind, edge=(0, 1)) == value
    for kind, value in zip(['betweenness', 'harmonic', 'core'], [2/3, 2.5, 1]):
        assert score(graph, 'vertex_score', node=1, kind=kind) == pytest.approx(value)
    cycle = nx.cycle_graph(4)
    for kind, value in zip(['eigenvector', 'katz', 'pagerank'], [.5, .5, .25]):
        assert score(cycle, 'vertex_score', node=1, kind=kind) == pytest.approx(value)
    assert score(graph, 'alternative_betweenness', node=1, k=5, normalized=False) == 2
    graph.add_node(4)
    assert score(graph, 'alternative_betweenness', node=1, k=5) == pytest.approx(1/3)
    assert score(graph, 'conductance', group=[4]) is None
    assert score(graph, 'conductance', group=[0, 1]) == pytest.approx(1/3)
    assert score(graph, 'fault_tolerant_routes', failures=1, hops=3) == 0
    assert score(graph, 'fault_tolerant_routes', failures=5, hops=3) == 0
    assert score(graph, 'disjoint_paths', kind='edge', source=0, target=2) == 1
    assert score(graph, 'disjoint_paths', source=0, target=4) == 0
    assert score(graph, 'edge_score', kind='sum', edge=(0, 4)) is None
    assert score(graph, 'vertex_score', kind='degree', node=6) is None
    assert score(graph, 'alternative_betweenness', node=6, k=3) is None
    graph.add_edge(0, 2)
    for kind in ['core', 'shell', 'edge', 'vertex', 'truss']:
        assert score(graph, 'subgraph_size', kind=kind, k=3 if kind == 'truss' else 2) == 3


@pytest.mark.parametrize('name,options', [
    ('alternative_betweenness', dict(node=0, k=0)), ('specified_pair_reachability', dict(pairs=[(1,)])),
    ('specified_pair_reachability', dict(pairs=[(1, 2, -1)])), ('subgraph_size', dict(kind='unknown', k=2)),
    ('modularity', dict(communities=[[0, 1], [1, 2]])), ('disjoint_paths', dict(source=1, target=1)),
    ('conductance', dict(limit=2)), ('fault_tolerant_routes', dict(limit=2, hops=3, failures=1)),
    ('vertex_score', dict(node=0, kind='unknown')), ('edge_score', dict(edge=(1, 2), kind='unknown')),
    ('eccentricity', {})])
def test_reject_invalid_options(name, options):
    with pytest.raises(TypeError if name == 'eccentricity' else ValueError):
        score(nx.path_graph(4), name, **options)


def test_hybrid_resistance_on_paths():
    for n in (9, 80):
        graph = nx.path_graph(n)
        expected = n * (n ** 2 - 1) / 6
        options = dict(graph=graph, edges=[(0, n - 1)], seed=19, probes=32)
        plain = resistance_estimates(**options)
        hybrid = resistance_estimates(**options, modes=6)
        full = resistance_estimates(**options, modes=n - 1)
        assert full['total'] == pytest.approx(expected)
        assert hybrid['total'] == pytest.approx(expected, rel=.03)
        np.testing.assert_allclose(hybrid['decrease'], plain['decrease'])
        with pytest.raises(ValueError):
            resistance_estimates(**options, modes=n)
