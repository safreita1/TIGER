"""Cross-interface contracts for named measures and policies."""

from copy import deepcopy
from unittest.mock import patch

import networkx as nx
import numpy as np

from graph_tiger.attacks import Attack, get_attack_methods, run_attack_method
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense, get_defense_methods, run_defense_method
from graph_tiger.diffusion import Diffusion
from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures
from graph_tiger.influence import Influence
from graph_tiger.lateral import LateralMovement
from graph_tiger.measures import get_measures, run_measure
from graph_tiger.optimization import optimize


def test_inline_options():
    graph = nx.path_graph(4)
    settings = {'largest_connected_component': {'normalized': True}, 'degree': {'node': 0}}
    original = deepcopy(settings)
    report = evaluate(graph, metrics=settings, scenarios={'remove_nodes': [2]})
    assert report['scores'] == dict(largest_connected_component=2/3, degree=1)
    assert evaluate(graph, metrics=list(settings), measure_options=settings,
                    scenarios={'remove_nodes': [2]})['scores'] == report['scores']

    score = {'degree': {'node': 0}}
    plan = optimize(graph, 'add_edge', 1, score, 'maximize')
    assert plan['before'] == 1 and plan['after'] == 2
    assert evaluate(graph, plan, metrics='degree')['scores']['degree'] == 2
    override = {'degree': {'node': 0, 'normalized': True}}
    assert evaluate(graph, plan, metrics=override)['scores']['degree'] == 2/3
    assert evaluate(graph, plan, metrics='degree')['scores']['degree'] == 2
    for cls in (Attack, Defense, Cascading):
        sim = cls(graph, steps=0, runs=1, attack=None, robust_measure=score)
        assert sim.run_simulation()[0] == 1
    assert settings == original and score == {'degree': {'node': 0}}

    trips = iter([(0, 3, 5)])
    shared = {'requested': {'trips': trips}, 'reachable_demand': {'trips': trips}}
    assert evaluate(graph, metrics=shared)['scores'] == dict(requested=5, reachable_demand=5)
    delivery = {'delivered': {'trips': [(0, 3, 5)]}, 'lost_demand': {}}
    report = evaluate(graph, metrics=delivery, scenarios={'remove_nodes': [1]})
    assert report['scores'] == dict(delivered=0, lost_demand=5)


def test_invalid_inline_options():
    graph = nx.path_graph(3)
    for wrong in [{'degree': 2}, {'degree': {'ndoe': 2}}, {'degree': None}]:
        for fn in (lambda: evaluate(graph, metrics=wrong),
                   lambda: optimize(graph, 'add_edge', 1, wrong, 'maximize'),
                   lambda: Attack(graph, robust_measure=wrong)):
            with np.testing.assert_raises((TypeError, ValueError)):
                fn()
    with np.testing.assert_raises(ValueError):
        evaluate(graph, metrics={'degree': {'node': 0}}, measure_options={'degree': {'node': 1}})
    for wrong in [{}, {'degree': {'node': 0}, 'pagerank': {'node': 1}}]:
        with np.testing.assert_raises(ValueError):
            optimize(graph, 'add_edge', 1, wrong, 'maximize')
        with np.testing.assert_raises(ValueError):
            Defense(graph, robust_measure=wrong)


def test_ambiguous_collections():
    graph = nx.path_graph(['a', 'b', 'c', 'd'])
    for bad in ({'b': False}, 'bc'):
        with np.testing.assert_raises((TypeError, ValueError)):
            evaluate(graph, scenarios={'remove_nodes': bad})
        with np.testing.assert_raises((TypeError, ValueError)):
            evaluate(graph, plan={'actions': [{'removed_nodes': bad}]})
        with np.testing.assert_raises((TypeError, ValueError)):
            optimize(graph, 'remove_node', 1, 'reachable_pairs', 'minimize', candidates=bad)
    for bad in (['ab'], [('a', 'b', 1)], {('a', 'b'): False}):
        with np.testing.assert_raises((TypeError, ValueError)):
            evaluate(graph, scenarios={'remove_edges': bad})
        with np.testing.assert_raises((TypeError, ValueError)):
            optimize(graph, 'remove_edge', 1, 'reachable_pairs', 'minimize', candidates=bad)
    with np.testing.assert_raises((TypeError, ValueError)):
        run_measure(graph, 'degree', node={'a': 1})
    for assets in (graph.nodes, iter(graph), list(graph)):
        report = evaluate(graph, metrics='reachable_pairs', scenarios={'remove_nodes': assets})
        assert report['scores']['reachable_pairs'] == 0
    assert graph.number_of_edges() == 3


def test_collection_values():
    graph = nx.path_graph(['a', 'b', 'ab'])
    for bad in ('ab', {'a': False, 'b': True}):
        with np.testing.assert_raises((TypeError, ValueError)):
            Influence(graph, seeds=bad)
        with np.testing.assert_raises((TypeError, ValueError)):
            evaluate(graph, metrics='infected_count', scenarios={'timeline': [dict(start='SIR', infected=bad)]})
        with np.testing.assert_raises((TypeError, ValueError)):
            sample_failures(graph, groups=[bad], count=1)
        with np.testing.assert_raises((TypeError, ValueError)):
            run_measure(graph, 'boundary_size', group=bad)
        with np.testing.assert_raises((TypeError, ValueError)):
            run_measure(graph, 'delivered', trips=[('a', 'b', 1)], blocked_nodes=bad)
    with np.testing.assert_raises((TypeError, ValueError)):
        run_measure(graph, 'specified_pair_reachability', pairs={('a', 'b'): 10, ('a', 'c'): 1})
    with np.testing.assert_raises((TypeError, ValueError)):
        run_measure(graph, 'requested', trips={('a', 'b', 1): 0})
    with np.testing.assert_raises((TypeError, ValueError)):
        run_measure(graph, 'alternative_betweenness', edge='ab', k=2)
    with np.testing.assert_raises((TypeError, ValueError)):
        run_measure(graph, 'harmonic', sources='ab')
    assert Influence(graph, seeds=['ab']).prm['seeds'] == {'ab'}
    assert run_measure(graph, 'delivered', trips=[('a', 'b', 1)], blocked_nodes=['ab']) == 1
    assert run_measure(graph, 'delivered', trips=[('a', 'b', 1)], blocked_edges=iter([('a', 'b')])) == 0
    line = nx.path_graph(2)
    for options in [dict(probability={0: 1, 1: 0}), dict(count=1, weights={0: 1, 1: 0})]:
        with np.testing.assert_raises((TypeError, ValueError)):
            sample_failures(line, **options)
    assert sample_failures(line, probability=[1, 0]) == [{'remove_nodes': [0]}]


def test_all_targets():
    graph = nx.path_graph(['a', 2, ('test',), 4])
    nx.set_edge_attributes(graph, 2, 'visits')
    fields = {'strength': 'visits'}
    with patch.object(nx, 'pagerank', wraps=nx.pagerank) as rank:
        scores = run_measure(graph, 'pagerank')
        assert len(scores) == 4 and rank.call_count == 1
    assert run_measure(graph, 'degree') == {'a': 1, 2: 2, ('test',): 2, 4: 1}
    for target, keys in [('node', graph.nodes), ('edge', graph.edges)]:
        for name in get_measures(target=target):
            opts = {'k': 2} if name == 'alternative_betweenness' else {}
            if name == 'alternative_betweenness' and target == 'edge':
                # Omitting the selector gives a node vector. Each edge cuts i * (4-i) pairs.
                for i, edge in enumerate(keys, 1):
                    assert np.isclose(run_measure(graph, name, edge=edge, **opts), i * (4 - i) / 6)
                continue
            values = run_measure(graph, name, edge_fields=fields, **opts)
            assert set(values) == set(keys), name
            for key, value in values.items():
                scalar = run_measure(graph, name, edge_fields=fields, **opts, **{target: key})
                assert np.isclose(scalar, value), (name, key)
            assert run_measure(nx.Graph(), name, **opts) == {}
            with np.testing.assert_raises((TypeError, ValueError)):
                evaluate(graph, metrics=name)
    assert run_measure(graph, 'weighted_edge_degree', edge_fields=fields,
                       normalized=True, weight_bound=2)[2, ('test',)] == .5


def test_named_structural_measures():
    graph = nx.complete_graph(4)
    for name in ['k_core_size', 'k_shell_size', 'k_truss_size', 'k_vertex_connected_size', 'k_edge_connected_size']:
        assert run_measure(graph, name, k=3) == 4
        assert evaluate(graph, metrics={name: {'k': 3}})['scores'][name] == 4
    for name in ['node_disjoint_paths', 'edge_disjoint_paths']:
        assert run_measure(graph, name, source=0, target=1) == 3
    directed = nx.DiGraph([(0, 1)])
    keys = get_measures(graph=directed)
    assert 'k_core_size' in keys and 'k_truss_size' not in keys
    assert 'eigenvector' not in keys and 'pagerank' in keys
    assert 'reachable_pairs' in get_measures(target='graph')
    assert 'weighted_degree' in get_measures(target='node', graph=graph)
    assert 'degree' not in get_measures(target='edge')
    assert 'edge_betweenness' in get_measures(target='edge')
    assert 'vertex_score' in get_measures(target='node', include_options=True)
    assert 'edge_score' in get_measures(target='edge', include_options=True)


def test_named_policies():
    graph = nx.Graph()
    graph.add_weighted_edges_from([('a', 'b', 1), ('a', 'c', 1), ('a', 'd', 1), ('d', 'e', 10)])
    fields = dict(strength='weight')
    for fn in (run_attack_method, run_defense_method):
        assert fn(graph, 'degree', k=1, edge_fields=fields) == ['a']
        assert fn(graph, 'weighted_degree', k=1, edge_fields=fields) == ['d']
        assert fn(graph, 'id_node', k=1, edge_fields=fields) == ['d']
        assert fn(graph, 'degree', k=2, recalculate=True) == fn(graph, 'rd_node', k=2)
        assert fn(graph, 'betweenness', k=2, recalculate=True) == fn(graph, 'rb_node', k=2)
        with np.testing.assert_raises(ValueError):
            fn(graph, 'pagerank', k=1, recalculate=True)
    assert run_attack_method(graph, 'edge_degree_product', k=1, edge_fields=fields) == [('a', 'd')]
    assert run_attack_method(graph, 'weighted_edge_degree_product', k=1, edge_fields=fields) == [('d', 'e')]
    assert 'netshield' in get_attack_methods(target='node')
    assert 'netgel' in get_defense_methods(target='edge')
    assert 'netmelt' in get_attack_methods(target='edge')
    assert 'netshield' not in get_attack_methods(target='node', directed=True)
    sim = Attack(graph, runs=1, steps=2, attack='degree', recalculate=True, edge_fields=fields)
    assert sim.attacked == ['a', 'd']
    assert set(Diffusion(graph, diffusion='min', method='degree', k=2, recalculate=True).vaccinated) == {'a', 'd'}
    timeline = [{'defense': 'weighted_degree'}, {'attack': 'degree', 'budget': 2, 'recalculate': True}]
    result = evaluate(graph, scenarios={'timeline': timeline}, metrics={'degree': {'node': 'd'}}, edge_fields=fields)
    assert result['scores']['degree'] == 1
    assert graph.number_of_edges() == 4


def test_recalculated_rankings():
    graph = nx.path_graph(5)
    assert Attack(graph, attack='degree', steps=2, runs=1).attacked == [1, 2]
    settings = dict(recalculate=True, runs=1)
    assert Attack(graph, attack='degree', steps=2, **settings).attacked == [1, 3]
    assert Defense(graph, defense='degree', k_d=2, attack=None, **settings).protected == [1, 3]
    assert Cascading(graph, attack='degree', k_a=2, **settings).failed == {1, 3}


def test_movement_names():
    graph = nx.path_graph(4, create_using=nx.DiGraph)
    for name, original in [('degree', 'id_node'), ('pagerank', 'pr_node'), ('random_node', 'rnd_node')]:
        settings = dict(runs=1, steps=1, seed=2)
        current = LateralMovement(graph, method=name, **settings)
        previous = LateralMovement(graph, method=original, **settings)
        assert current.weights == previous.weights


def main():
    test_inline_options()
    test_invalid_inline_options()
    test_ambiguous_collections()
    test_collection_values()
    test_all_targets()
    test_named_structural_measures()
    test_named_policies()
    test_recalculated_rankings()
    test_movement_names()


if __name__ == '__main__':
    main()
