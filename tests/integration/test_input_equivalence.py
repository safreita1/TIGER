"""Equivalent data and units should give the same experiment and plan."""

from collections import UserDict
from types import MappingProxyType
import warnings

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.attacks import run_attack_method
from graph_tiger.defenses import run_defense_method
from graph_tiger.service import alternative_paths, delivery, service_over_time
from graph_tiger.simulations import Simulation


def test_threshold_rounds():
    # One neighbor contributes in the first round and two in the second.
    for cls in (nx.Graph, nx.DiGraph):
        for a, b, c, target in [(.1, .2, .7, 1), (.2, .7, .1, 1), (1, 2, 7, 10)]:
            graph = nx.empty_graph(4, create_using=cls)
            graph.add_weighted_edges_from([(0, 3, a), (0, 1, target), (0, 2, target), (1, 3, b), (2, 3, c)])
            options = dict(seeds=[0], threshold=target)
            settings = dict(edge_fields={'strength': 'weight'}, seed=8)
            for network in (graph, Simulation.prepare_graph(graph)):
                run = tiger.simulate(network, 'linear_threshold', steps=2, trials=1, **options, **settings)
                assert run.history() == [1, 3, 4]
            events = [tiger.decision(), tiger.start('linear_threshold', **options), tiger.advance(2)]
            plan = tiger.optimize(graph, 'protect_node', 0, maximize='process', timeline=events, **settings)
            assert tiger.evaluate(graph, plan).scores['active_count'] == plan['after'] == 4


def test_threshold_neighbors():
    graph = nx.path_graph(2)
    for weight, target, count in [(np.nextafter(1., 0.), 1, 1), (1, 1, 2), (np.nextafter(1., 2.), 1, 2),
                                  (2**53, 2**53 + 1, 1), (2**53 + 1, 2**53 + 1, 2)]:
        graph[0][1]['w'] = weight
        fields = {'strength': 'w'}
        options = dict(seeds=[0], threshold=target)
        run = tiger.simulate(graph, 'linear_threshold', steps=1, trials=1, edge_fields=fields, **options)
        events = [tiger.start('linear_threshold', **options), tiger.advance(1)]
        result = tiger.evaluate(graph, timeline=events, metrics='process', edge_fields=fields)
        assert run.scores['active_count'] == result.scores['active_count'] == count


def test_snapshot_mappings():
    graph = nx.path_graph(3)
    for wrapper in (dict, UserDict, MappingProxyType):
        original = {0: [[0, 1, 2]]}
        settings = dict(trips=[(0, 2, 3)], routes=wrapper(original))
        plan = tiger.optimize(graph, 'protect_node', 1, maximize={'delivered': settings},
                              scenarios=dict(remove_nodes=[1]))
        original[0][0][:] = [0, 2]
        assert tiger.evaluate(graph, plan).scores['delivered'] == plan['after'] == 3


def test_dependency_supply():
    graph = nx.path_graph(3)
    for wrapper in (dict, UserDict, MappingProxyType):
        for supply, minimum, survivors in [(2, 2, 2), (2**53, 2**53 + 1, 1)]:
            rule = dict(target=2, providers=wrapper({0: supply, 1: 1}), minimum=minimum)
            events = [tiger.start('coupled', dependencies=[rule]), {'remove_nodes': [1]}, tiger.advance(1)]
            for trace in (False, True):
                report = tiger.evaluate(graph, timeline=events, metrics=len, trace=trace)
                assert report.scores['len'] == survivors


def test_swap_annotations():
    graph = nx.gnp_random_graph(9, .28, seed=1)
    options = dict(maximize='algebraic_connectivity', method='edgerewire', mode='degree_preserving',
                   budget_unit='swaps', max_evaluations=10, seed=7)
    plain = tiger.optimize(graph, 'rewire_edge', 1, **options)
    assert plain['spent'] == 1
    for role, scale in [(None, 1), ('capacity', 1), ('conductance', 1), ('conductance', 2)]:
        fields = {role: 'x'} if role else {}
        nx.set_edge_attributes(graph, scale, 'x')
        label = {'x': scale, 'label': 'new'}
        for attrs in (label, lambda u, v: label):
            plan = tiger.optimize(graph, 'rewire_edge', 1, edge_fields=fields, edge_attributes=attrs, **options)
            report = tiger.evaluate(graph, plan, trace='graph')
            assert plan['actions'][0]['added'] == plain['actions'][0]['added']
            assert np.isclose(scale * plain['after'], report.scores['algebraic_connectivity'])
            assert all(report.graph()[u][v]['label'] == 'new' for u, v in plan['actions'][0]['added'])

    # Changing only the proposed conductances changes the Laplacian of a swap.
    options.pop('max_evaluations')
    nx.set_edge_attributes(graph, 1, 'x')
    for attrs in ({'x': 2}, lambda u, v: {'x': 2}):
        plan = tiger.optimize(graph, 'rewire_edge', 1, edge_fields={'conductance': 'x'},
                              edge_attributes=attrs, **options)
        edited = tiger.evaluate(graph, plan, trace='graph').graph()
        adjacency = nx.to_numpy_array(edited, weight='x')
        expected = np.linalg.eigvalsh(np.diag(adjacency.sum(axis=1)) - adjacency)[1]
        assert plan['spent'] == 1 and np.isclose(plan['after'], expected)
        assert all(edited[u][v]['x'] == 2 for u, v in plan['actions'][0]['added'])


def test_connecting_components_with_attributes():
    for cls in (nx.Graph, nx.DiGraph):
        graph = nx.empty_graph(3, create_using=cls)
        for method in ('greedy', 'ranked', 'joint'):
            plan = tiger.optimize(graph, 'add_edge', 2, minimize='component_count', method=method,
                                  connectivity='require', edge_fields={'distance': 'minutes'},
                                  edge_attributes=lambda u, v: {'minutes': 2})
            assert plan['feasible'] and plan['spent'] == 2 and plan['metadata']['optimal']
            result = tiger.evaluate(graph, plan, trace='graph')
            assert result.scores['component_count'] == 1
            assert list(nx.get_edge_attributes(result.graph(), 'minutes').values()) == [2, 2]


def test_no_edit_with_attributes():
    graph = nx.path_graph(8)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', tiger.OptimizationWarning)
        plan = tiger.optimize(graph, 'add_edge', 1, minimize='reachable_pairs', max_evaluations=1,
                              edge_attributes=lambda u, v: {'label': 'new'})
    assert plan['spent'] == 0 and plan['metadata']['evaluations'] == 0


def test_fractional_capacity():
    for scale in (1, 4):
        graph = nx.path_graph(2)
        n = scale * 2**53
        graph[0][1]['capacity'] = n
        trips = [(0, 1, n), (0, 1, 2 * scale)]
        for increase in (.5, 1.5):
            offer = dict(capacity=[(0, 1, scale * increase)])
            plan = tiger.optimize(graph, 'portfolio', 1, minimize={'lost_demand': dict(trips=trips)},
                                  method='joint', candidates=[offer])
            result = tiger.evaluate(graph, plan, trace='graph')
            assert plan['spent'] == 1 and result.scores['lost_demand'] == plan['after'] == (2 - increase) * scale
            assert result.graph()[0][1]['capacity'] - n == scale * increase
            assert graph[0][1]['capacity'] == n


def test_service_units():
    assert service_over_time([1.5, 1.5], [.5, .75], target=.5)['availability'] == .5
    n = 2**53
    for cast in (int, float, np.float64):
        a = service_over_time([n + 1], [cast(n)], target=1)
        b = service_over_time([n + 1], [cast(n // 2)], target=.5)
        assert a['unmet_demand'] == 1
        assert b['availability'] == 0 and b['recovery_time'] is None


def test_route_inputs():
    graph = nx.path_graph(3)
    trips = [(0, 2, 1)] * 2

    def metric():
        rows = iter([[0, 1, 2]])
        return dict(delivered=dict(trips=trips, routes=[rows, rows]))

    assert tiger.measure(graph, metric()) == tiger.evaluate(graph, metrics=metric()).scores['delivered'] == 2
    assert tiger.simulate(graph, 'attack', attack_budget=0, metric=metric(), trials=1).scores['delivered'] == 2
    a = dict(trips=trips, routes=[[[0, 1, 2]]] * 2)
    b = dict(trips=trips, routes={1: [[0, 1, 2]], 0: [[0, 1, 2]]})
    metrics = dict(requested=a, reachable_demand=b, lost_demand={})
    assert tiger.evaluate(graph, metrics=metrics).scores['lost_demand'] == 0
    for index in (1, -1, False, '0'):
        with np.testing.assert_raises(ValueError):
            delivery(graph, trips[:1], routes={index: [[0, 1, 2]]})


def test_graph_inputs():
    graph = Simulation.prepare_graph(nx.path_graph(3))
    for call in (lambda g: tiger.sample_failures(g, count=1), lambda g: run_attack_method(g, 'degree', 1),
                 lambda g: run_defense_method(g, 'degree', 1), lambda g: delivery(g, [(0, 1, 1)]),
                 lambda g: alternative_paths(g, 0, 1)):
        with np.testing.assert_raises_regex(TypeError, 'NetworkX'):
            call(graph)


def main():
    test_threshold_rounds()
    test_threshold_neighbors()
    test_snapshot_mappings()
    test_dependency_supply()
    test_swap_annotations()
    test_connecting_components_with_attributes()
    test_no_edit_with_attributes()
    test_fractional_capacity()
    test_service_units()
    test_route_inputs()
    test_graph_inputs()


if __name__ == '__main__':
    main()
