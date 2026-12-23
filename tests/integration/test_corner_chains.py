"""Exercise weighted decisions and observations as components split or disappear."""

import math

import networkx as nx
import pytest

from graph_tiger.attacks import run_attack_method
from graph_tiger.defenses import run_defense_method
from graph_tiger.evaluation import evaluate
from graph_tiger.structure import conductance, modularity, vertex_score


def test_disconnected_response():
    graph = nx.path_graph(5)
    graph.add_node('isolated')
    fields = {'strength': 'traffic', 'probability': 'p', 'distance': 'time'}
    link = dict(traffic=1e-180, p=1., time=2.)
    for u, v in graph.edges:
        graph[u][v].update(link)

    events = [{'start': 'independent_cascade', 'seeds': [1]}, {'remove_edges': [(0, 1)]},
              {'actions': [{'repaired': [(1, 0)]}]}, {'attack': 'id_edge'},
              {'defense': 'add_edge_deg'}, {'advance': 3}]
    result = evaluate(graph, scenarios={'timeline': events}, trace=True, edge_fields=fields,
                      edge_attributes=link, metrics=['component_count', 'reachable_pairs',
                                                     'diameter', 'active_count', 'radius'])
    history = result['cases'][0]['trace']
    assert history[3]['failed'] == [(1, 2)]
    assert history[4]['event']['selected'][0]['added'] == [(0, 3)]
    assert [row['outcomes']['active_count'] for row in history[-3:]] == [2, 3, 5]
    assert result['scores'] == dict(component_count=2, reachable_pairs=10, diameter=None,
                                    active_count=5, radius=None)
    assert graph.has_edge(1, 2) and not graph.has_edge(0, 3)


def test_degree_products():
    graph = nx.path_graph(5)
    fields = {'strength': 's'}
    for s in [1e-9, 1e-180, 1e180]:
        nx.set_edge_attributes(graph, s, 's')
        move = run_defense_method(graph, 'add_edge_deg', 1, edge_fields=fields, edge_attributes={'s': s})
        assert move['added'] == [(1, 3)]
        assert run_attack_method(graph, 'rd_edge', 1, edge_fields=fields) == [(1, 2)]


def test_equal_strength_products():
    graph = nx.complete_graph(4)
    for edge, value in zip(graph.edges, [2, 2, 3, 2, 1, 3]):
        graph.edges[edge]['s'] = value
    # Nodes 0, 2 and 3 have strength seven in different summation orders.
    assert run_attack_method(graph, 'id_edge', 1, edge_fields={'strength': 's'}) == [(0, 2)]


def test_connected_by_zero_strength():
    graph = nx.path_graph(6)
    fields = {'strength': 's'}
    for edge, value in zip(graph.edges, [1., 0., 1., 0., .99]):
        graph.edges[edge]['s'] = value
    # Two equally strong components share the leading mode.
    assert run_attack_method(graph, 'eig_node', 1, edge_fields=fields) == [0]
    for node in graph:
        score = vertex_score(graph, node, 'eigenvector', edge_fields=fields)
        assert abs(score - (.5 if node < 4 else 0.)) < 1e-10


def test_small_cut_volume():
    graph = nx.path_graph(3)
    graph[0][1]['s'] = 1e17
    graph[1][2]['s'] = 1.
    for side in [[0, 1], [2]]:
        assert conductance(graph, side, edge_fields={'strength': 's'}) == 1.


def test_partition_units():
    graph = nx.disjoint_union(nx.path_graph(2), nx.path_graph(2))
    for scale in [1e-200, 1e200]:
        nx.set_edge_attributes(graph, scale, 's')
        assert modularity(graph, [[0, 1], [2, 3]], edge_fields={'strength': 's'}) == .5


def test_last_site_failure():
    graph = nx.path_graph(2)
    graph[0][1].update(load=2., capacity=2.)
    events = [{'start': 'local_load_sharing'}, {'remove_nodes': [0]}, {'advance': 2}]
    result = evaluate(graph, edge_fields={'strength': 'load', 'capacity': 'capacity'},
                      scenarios={'timeline': events},
                      metrics=['lost_load', 'reachable_pairs', 'toughness', 'vertex_integrity'])
    assert result['scores'] == dict(lost_load=4., reachable_pairs=0, toughness=None, vertex_integrity=None)
    assert result['cases'][0]['status']['toughness'] == 'undefined'


def test_rare_disconnection():
    graph = nx.path_graph(3)
    cases = [{'weight': 1e300}, {'weight': 1e-300, 'remove_edges': [(0, 1)]}]
    result = evaluate(graph, scenarios=cases, aggregate='mean', metrics=['effective_resistance', 'diameter'])
    assert result['scores'] == dict(effective_resistance=math.inf, diameter=None)


def test_large_trial_scores():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 1e200, 'load')
    result = evaluate(graph, scenarios={'timeline': [{'attack': 'rnd_node'}]}, seed=1, trials=4,
                      metrics='spectral_radius', edge_fields={'strength': 'load'})
    case = result['cases'][0]
    samples = [row['scores']['spectral_radius'] / 1e200 for row in case['trials']]
    expected = math.sqrt(sum((v - sum(samples) / 4) ** 2 for v in samples) / 12)
    assert math.isclose(case['standard_error']['spectral_radius'] / 1e200, expected)


def test_extreme_aggregates():
    graph = nx.path_graph(2)
    largest = float.fromhex('0x1.fffffffffffffp+1023')

    def constant(g):
        return largest

    def signed(g):
        return math.inf if 0 in g else -math.inf

    result = evaluate(graph, metrics=constant, trials=3)
    assert result['scores']['constant'] == largest
    assert result['cases'][0]['standard_error']['constant'] == 0
    result = evaluate(graph, metrics=constant, scenarios=[{}] * 7, aggregate='mean')
    assert result['scores']['constant'] == largest
    cases = [{'remove_nodes': [0], 'weight': 3}, {'remove_nodes': [1], 'weight': 1}]
    result = evaluate(nx.path_graph(4), metrics='reachable_pairs', scenarios=cases, aggregate='mean')
    assert result['scores']['reachable_pairs'] == 2.5
    result = evaluate(graph, metrics=signed, trials=10, seed=5,
                      scenarios={'timeline': [{'attack': 'rnd_node'}]})
    case = result['cases'][0]
    assert {run['scores']['signed'] for run in case['trials']} == {-math.inf, math.inf}
    assert case['scores']['signed'] is None and result['scores']['signed'] is None
    assert 'signed' not in case['standard_error']


def test_unrepresentable_attribute():
    graph = nx.path_graph(2)
    graph[0][1]['minutes'] = 10 ** 500
    with pytest.raises(ValueError, match='distance'):
        evaluate(graph, metrics='diameter', edge_fields={'distance': 'minutes'})


def main():
    test_extreme_aggregates()
    test_disconnected_response()
    test_degree_products()
    test_equal_strength_products()
    test_connected_by_zero_strength()
    test_small_cut_volume()
    test_partition_units()
    test_last_site_failure()
    test_rare_disconnection()
    test_large_trial_scores()
    test_unrepresentable_attribute()


if __name__ == '__main__':
    main()
