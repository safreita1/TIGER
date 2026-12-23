"""Equivalent units, inputs and graph representations must preserve the decision."""

from collections import UserDict
from fractions import Fraction
from types import MappingProxyType

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.attacks import run_attack_method
from graph_tiger.defenses import run_defense_method
from graph_tiger.service import delivery, service_over_time
from graph_tiger.structure import specified_pair_reachability, structural_scores


def test_service_floor_units():
    for cls in (nx.Graph, nx.DiGraph):
        for unit in (1, 10, 100, 128):
            graph = cls()
            demand, capacity = 4 / unit, 3 / unit
            graph.add_edge(0, 1, capacity=capacity)
            metric = {'share': dict(measure='delivery_fraction', trips=[(0, 1, demand)])}
            for target in (.75, np.nextafter(.75, 1), Fraction(3, 4)):
                available = service_over_time([demand], [capacity], target)['availability']
                assert available == int(target <= .75)
                plan = tiger.optimize(graph, 'portfolio', 1, method='joint', minimize='component_count',
                                      candidates=[dict(capacity=[(0, 1, 1)])], measure_options=metric,
                                      floors={'share': target})
                assert plan['feasible'] and plan['spent'] == 1 - available
                assert tiger.evaluate(graph, plan, metrics='share').scores['share'] >= target


def test_split_demand():
    graph = nx.path_graph(2)
    graph[0][1]['capacity'] = .3
    for loads in ([.3], [.1, .2], [.2, .1], [.15, .15], [Fraction(1, 10), .2]):
        trips = [(0, 1, load) for load in loads]
        metric = {'lost_demand': dict(trips=trips)}
        assert delivery(graph, trips)['lost_demand'] == tiger.measure(graph, metric) == 0
        assert tiger.simulate(graph, 'attack', attack_budget=0, trials=1, metric=metric).scores['lost_demand'] == 0
        plan = tiger.optimize(graph, 'portfolio', 1, method='joint', minimize=metric,
                              candidates=[dict(capacity=[(0, 1, .1)])])
        assert plan['spent'] == 0 and tiger.evaluate(graph, plan).scores['lost_demand'] == 0
    assert delivery(graph, [(0, 1, .1), (0, 1, np.nextafter(.2, 1))])['lost_demand'] > 0
    graph[0][1]['capacity'] = .1
    report = tiger.evaluate(graph, {'actions': [dict(capacity=[(0, 1, .2)])]},
                            metrics={'lost_demand': dict(trips=[(0, 1, .3)])})
    assert report.scores['lost_demand'] == 0


def test_mixed_capacity_units():
    for a, b in ((.3, Fraction(3, 10)), (Fraction(1, 10), .1)):
        result = service_over_time([a, b], [b, a], 1)
        assert result['availability'] == 1 and result['unmet_demand'] == 0
        graph = nx.DiGraph()
        graph.add_edge(0, 1, capacity=a)
        graph.add_edge(1, 0, capacity=b)
        trips = [(0, 1, a), (1, 0, b)]
        metric = dict(delivery_fraction=dict(trips=trips, shared_capacity=True))
        assert delivery(graph, trips, shared_capacity=True)['delivery_fraction'] == .5
        assert tiger.measure(graph, metric) == .5
        plan = tiger.optimize(graph, 'protect_edge', 0, maximize=metric)
        graph[0][1]['capacity'], graph[1][0]['capacity'] = b, a
        assert tiger.evaluate(graph, plan).scores['delivery_fraction'] == plan['after'] == .5
        graph[0][1]['capacity'] = np.nextafter(float(b), 1)
        with np.testing.assert_raises_regex(ValueError, 'equal limits'):
            delivery(graph, trips, shared_capacity=True)


def test_degree_decisions():
    fields = dict(strength='s')
    for direction in ('in', 'out'):
        options = dict(direction=direction, edge_fields=fields)
        plan = None
        for cast in (int, float, np.float64, np.uint64):
            g = nx.DiGraph()
            g.add_nodes_from('ABCD')
            for u, v, weight in [('A', 'C', 2**53), ('B', 'C', 2**53), ('B', 'D', 1)]:
                a, b = (u, v) if direction == 'out' else (v, u)
                g.add_edge(a, b, s=cast(weight))
            assert tiger.measure(g, 'weighted_degree', **options)['B'] == 2**53 + 1
            assert run_attack_method(g, 'weighted_degree', k=1, **options) == ['B']
            assert run_defense_method(g, 'weighted_degree', k=1, **options) == ['B']
            events = [tiger.decision(), tiger.attack('weighted_degree', direction=direction)]
            current = tiger.optimize(g, 'protect_node', 1, method='joint', timeline=events,
                                     maximize='reachable_pairs', seed=17, edge_fields=fields)
            if plan is None:
                plan = current
            assert current['actions'] == plan['actions'] and plan['actions'][0]['protected_nodes'] == ['B']
            assert tiger.evaluate(g, plan).scores['reachable_pairs'] == current['after'] == 3
            assert all(type(d['s']) is cast for _, _, d in g.edges(data=True))


def test_edge_decisions():
    fields = {'strength': 's'}
    for cast in (int, float, np.float64, np.uint64):
        graph = nx.Graph()
        graph.add_nodes_from('ABCD')
        graph.add_weighted_edges_from([('A', 'C', cast(2**53)), ('B', 'C', cast(2**53)),
                                       ('B', 'D', cast(1))], weight='s')
        name = 'weighted_edge_degree_product'
        expected = (2**53 + 1) * 2**54
        scores = tiger.measure(graph, name, edge_fields=fields)
        assert scores['B', 'C'] == expected > scores['A', 'C']
        assert tiger.measure(graph, name, edge=('C', 'B'), edge_fields=fields) == expected
        assert run_attack_method(graph, name, k=1, edge_fields=fields) == [('B', 'C')]
        result = tiger.evaluate(graph, timeline=[tiger.attack(name)], edge_fields=fields, trace='graph')
        assert not result.graph().has_edge('B', 'C')


def test_full_service():
    for cls in (nx.Graph, nx.DiGraph):
        g = nx.path_graph(3, create_using=cls)
        n = 2**54
        g[0][1]['capacity'], g[1][2]['capacity'] = n, 1
        for key, options in [('specified_pair_reachability', dict(pairs=[(0, 1, n), (1, 2, 1)])),
                             ('available_capacity_fraction', {})]:
            for floors in ({}, {key: 1}):
                plan = tiger.optimize(g, 'protect_edge', 1, maximize={key: options}, floors=floors,
                                      method='joint', edge_fields={'capacity': 'capacity'},
                                      scenarios={'remove_edges': [(1, 2)]})
                assert plan['feasible'] and plan['spent'] == 1, key
                assert plan['metadata']['baseline_feasible'] is (not floors)
                result = tiger.evaluate(g, plan, trace='both', trials=2)
                assert result.graph(trial=0).has_edge(1, 2)
                assert result.scores[key] == plan['after'] == 1.


def test_pair_order():
    assert structural_scores['specified_pair_reachability'] is specified_pair_reachability
    g = nx.DiGraph([(0, 1), (1, 2)])
    pairs = [(0, 1, float(2**53)), (1, 2, 1.), (1, 2, 1.)]
    for requests in (pairs, pairs[::-1]):
        metric = {'specified_pair_reachability': dict(pairs=requests)}
        assert specified_pair_reachability(g, requests) == tiger.measure(g, metric) == 1.
        assert tiger.evaluate(g, metrics=metric).scores['specified_pair_reachability'] == 1.


def test_count_floors():
    # Every case has an exact score of one third.
    one = dict(remove_edges=[(1, 2)])
    two = dict(remove_edges=[(0, 1), (1, 2)])
    normalized = dict(normalized=True)
    cases = [('operating_fraction', 3, dict(remove_nodes=[0, 1]), {}),
             ('operating_edge_fraction', 4, two, {}),
             ('reachable_pair_retention', 3, one, {}),
             ('reference_pair_fraction', 3, one, {}),
             ('reachable_pairs', 3, one, normalized),
             ('largest_connected_component', 3, two, normalized),
             ('articulation_points', 3, {}, normalized),
             ('component_count', 4, one, normalized),
             ('node_connectivity', 4, {}, normalized),
             ('edge_connectivity', 4, {}, normalized),
             ('vertex_integrity', 3, two, normalized)]
    for name, size, scenario, options in cases:
        g = nx.path_graph(size)
        for floor in (1 / 3, Fraction(1, 3), np.nextafter(1 / 3, 1)):
            plan = tiger.optimize(g, 'protect_edge', 0, method='joint', maximize={name: options},
                                  scenarios=scenario, floors={name: floor})
            assert plan['before'] == 1 / 3
            assert plan['feasible'] == (floor <= Fraction(1, 3)), (name, floor)
            if plan['feasible']:
                assert tiger.evaluate(g, plan).scores[name] == 1 / 3


def test_scenario_weights():
    graph = nx.path_graph(3)
    for weights in ((3, 1, 2), (.3, .1, .2), (Fraction(3, 10), .1, .2)):
        cases = [dict(weight=w, remove_edges=[edge]) for w, edge in zip(weights, [(0, 1), (1, 2), (1, 2)])]
        plan = tiger.optimize(graph, 'protect_edge', 1, method='joint', maximize='reachable_pairs', scenarios=cases)
        # Equal total weights make this a tie. Keep the first candidate.
        assert plan['actions'][0]['protected_edges'] == [(0, 1)]
        assert tiger.evaluate(graph, plan).scores['reachable_pairs'] == plan['after'] == 2


def test_configuration_mappings():
    g = nx.path_graph(4)
    for wrap in (dict, UserDict, MappingProxyType):
        settings = wrap({'degree': wrap(dict(node=1))})
        inline = wrap({'reachable_pairs': {}})
        report = tiger.evaluate(g, metrics=inline, measure_options=settings)
        assert report.scores['reachable_pairs'] == 6
        plan = tiger.optimize(g, 'add_edge', 1, maximize=inline, measure_options=settings, method='joint',
                              floors=wrap(dict(degree=2)), numerics=wrap(dict(update='auto')))
        assert plan['feasible'] and tiger.evaluate(g, wrap(plan)).scores == report.scores
        assert tiger.simulate(g, 'attack', attack_budget=0, metric='degree', measure_options=settings,
                              trials=1).scores['degree'] == 2


def test_ratio_replay():
    g = nx.path_graph(2)
    g[0][1]['capacity'] = .5
    plan = tiger.optimize(g, 'protect_edge', 0, maximize={'delivered': dict(trips=[(0, 1, 1)])})
    g[0][1]['capacity'] = Fraction(1, 2)
    assert tiger.evaluate(g, plan).scores['delivered'] == .5
    # Pre-existing plans keep the fingerprint generated for their original inputs.
    old = 'v3:bdc13e9c4d09152c19315a7e000cab6d2b87d8076b1e27bac97cbb9009492949'
    plan['metadata']['reference'] = old
    assert tiger.evaluate(g, plan).scores['delivered'] == .5
    g[0][1]['capacity'] = np.nextafter(.5, 1)
    with np.testing.assert_raises_regex(ValueError, 'reference graph'):
        tiger.evaluate(g, plan)


def main():
    test_service_floor_units()
    test_split_demand()
    test_mixed_capacity_units()
    test_degree_decisions()
    test_edge_decisions()
    test_full_service()
    test_pair_order()
    test_count_floors()
    test_scenario_weights()
    test_configuration_mappings()
    test_ratio_replay()


if __name__ == '__main__':
    main()
