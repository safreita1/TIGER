"""Preserve decisions across equivalent plans, input representations and units."""

from collections import UserDict
from fractions import Fraction
from types import MappingProxyType

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.evaluation import _validate_graph
from graph_tiger.service import service_over_time


def test_service_floor():
    graph = nx.path_graph(2)
    n = 2 ** 53
    graph[0][1]['capacity'] = n
    plan = tiger.optimize(graph, 'portfolio', 1, method='joint',
                          minimize={'lost_demand': {'trips': [(0, 1, n), (0, 1, 2)]}},
                          floors={'delivered': n + 2}, candidates=[{'capacity': [(0, 1, 1.5)]}])
    assert plan['feasible'] is False


def test_service_objective_units():
    for scale in (2, 1):
        graph = nx.path_graph(2)
        n = scale * 2 ** 53
        graph[0][1]['capacity'] = n
        plan = tiger.optimize(graph, 'portfolio', 1, method='joint',
                              maximize={'delivered': {'trips': [(0, 1, n), (0, 1, 2 * scale)]}},
                              candidates=[{'capacity': [(0, 1, scale * 1.5)]}])
        assert plan['spent'] == 1
        assert tiger.evaluate(graph, plan, metrics='lost_demand').scores['lost_demand'] == scale * .5


def test_shared_offer_inputs():
    graph = nx.path_graph(4)
    for nodes, reverse in (([0], False), (iter([0]), False), (iter([0]), True)):
        offers = [dict(protected_nodes=nodes), dict(protected_nodes=nodes, protected_edges=[(1, 2)])]
        if reverse:
            offers.reverse()
        plan = tiger.optimize(graph, 'portfolio', 1, method='joint', maximize='reachable_pairs',
                              candidates=offers, scenarios=dict(remove_nodes=[0], remove_edges=[(1, 2)]))
        assert plan['after'] == tiger.evaluate(graph, plan).scores['reachable_pairs'] == 6


def test_saved_link_attributes():
    def rating(graph):
        return sum(data.get('rating', [0])[0] for _, _, data in graph.edges(data=True))

    graph = nx.path_graph(4)
    for generated in (False, True):
        data = {'rating': [5]}
        attrs = (lambda u, v: data) if generated else data
        plan = tiger.optimize(graph, 'add_edge', 1, maximize=rating, edge_attributes=attrs)
        data['rating'][0] = 99
        assert tiger.evaluate(graph, plan).scores['rating'] == plan['after'] == 5


def test_explicit_numerical_defaults():
    graph = nx.empty_graph(3)
    for settings in (None, {}, {'update': 'auto'}, {'verify': 'direct'}, {'screen': None}):
        plan = tiger.optimize(graph, 'add_edge', 2, minimize='component_count',
                              connectivity='require', numerics=settings)
        assert plan['feasible'] and plan['after'] == 1

    plan = tiger.optimize(graph, 'add_edge', 2, minimize='component_count',
                          connectivity='require', timeline=[tiger.decision()])
    assert plan['feasible'] and plan['after'] == 1


def test_service_boundary():
    for scale in (.5, 1, 1 / 128):
        result = service_over_time([6 * scale], [5 * scale], target=5 / 6)
        assert result['availability'] == 1 and result['recovery_time'] == 0
        for served, expected in ((4, 0), (6, 1)):
            assert service_over_time([6 * scale], [served * scale], target=5 / 6)['availability'] == expected

    graph = nx.path_graph(2)
    for amount, demand in [(.3, 1), (3, 10), (.7, 1), (7, 10)]:
        graph[0][1]['capacity'] = amount
        metric = dict(delivery_fraction=dict(trips=[(0, 1, demand)]))
        for target in (0., .5, 1., amount / demand):
            plan = tiger.optimize(graph, 'protect_node', 0, method='joint',
                                  maximize=metric, floors={'delivery_fraction': target})
            assert plan['feasible'] is (target <= amount / demand)

    graph[0][1]['capacity'] = 5
    for key in ('delivery_fraction', 'share'):
        options = dict(trips=[(0, 1, 6)])
        if key == 'share':
            options['measure'] = 'delivery_fraction'
        for target in (5 / 6, Fraction(5, 6)):
            plan = tiger.optimize(graph, 'protect_node', 0, method='joint',
                                  maximize={key: options}, floors={key: target})
            assert plan['feasible'] and plan['after'] == 5 / 6


def test_delivery_fraction_type():
    graph = nx.path_graph(2)
    key = 'delivery_fraction'
    metric = {key: dict(trips=[(0, 1, 2)])}
    for capacity in (0, 1, 2):
        graph[0][1]['capacity'] = capacity
        plan = tiger.optimize(graph, 'protect_node', 0, maximize=metric)
        report = tiger.evaluate(graph, plan, trials=2, trace='metrics')
        run = tiger.simulate(graph, 'attack', attack_budget=0, trials=1, metric=metric)
        for value in (tiger.measure(graph, metric), plan['before'], plan['after'], run.scores[key],
                      report.scores[key], report.trial(0).scores[key], report.history(trial=0)[-1]['scores'][key]):
            assert isinstance(value, float) and value == capacity / 2


def test_threshold_decisions():
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([(0, 2, .1), (1, 2, .2)])
    for threshold, expected in ((.3, 3), (np.nextafter(.3, 1.), 2)):
        options = dict(seeds=[0, 1], threshold=threshold)
        history = tiger.simulate(graph, 'linear_threshold', steps=1, trials=1,
                                 edge_fields={'strength': 'weight'}, **options)
        assert history.scores['active_count'] == expected

    for scale in (2, 1):
        graph = nx.DiGraph()
        graph.add_weighted_edges_from([(0, 2, scale * 2 ** 53), (1, 2, scale * 1.5)])
        fields = {'strength': 'weight'}
        for gap, count in ((1, 3), (2, 2)):
            options = dict(seeds=[0, 1], threshold=scale * (2 ** 53 + gap))
            history = tiger.simulate(graph, 'linear_threshold', steps=1, trials=1, edge_fields=fields, **options)
            events = [tiger.start('linear_threshold', **options), tiger.advance(1)]
            report = tiger.evaluate(graph, metrics='process', timeline=events, edge_fields=fields)
            assert history.scores['active_count'] == report.scores['active_count'] == count


def test_support_below_minimum():
    for scale in (2, 1):
        graph = nx.empty_graph(4)
        rule = dict(target=2, providers={0: scale * 2 ** 53, 1: scale * 1.5, 3: scale},
                    minimum=scale * (2 ** 53 + 2))
        events = [tiger.start('coupled', dependencies=[rule]), {'remove_nodes': [3]}, tiger.advance(1)]
        assert tiger.evaluate(graph, metrics=len, timeline=events).scores['len'] == 2


def test_single_scenario_mapping():
    graph = nx.path_graph(5)
    for wrapper in (dict, UserDict, MappingProxyType):
        scenario = wrapper({'remove_nodes': [1]})
        _, _, prepared, _ = _validate_graph(graph, None, scenario, 'weak', None, {})
        assert prepared == {'remove_nodes': [1]}
        for cases in ([scenario], scenario):
            assert tiger.evaluate(graph, metrics='reachable_pairs', scenarios=cases).scores['reachable_pairs'] == 3
            plan = tiger.optimize(graph, 'protect_node', 1, maximize='reachable_pairs', scenarios=cases)
            assert plan['after'] == 10


def test_standalone_mapping():
    graph = nx.path_graph(5)
    for wrapper in (dict, UserDict, MappingProxyType):
        settings = dict(seeds=[0], threshold=wrapper(dict.fromkeys(graph, .5)))
        events = [tiger.start('linear_threshold', **settings), tiger.advance(3)]
        end = tiger.evaluate(graph, metrics='process', timeline=events).scores['active_count']
        run = tiger.simulate(graph, 'linear_threshold', steps=3, trials=1, **settings)
        assert end == run.scores['active_count'] == 4

        options = dict(message_seeds={1: [0], 2: [4]}, probability=wrapper({1: .4, 2: .8}))
        run = tiger.simulate(graph, 'competitive_cascade', steps=3, trials=1, trial_seed=14, **options)
        events = [tiger.start('competitive_cascade', **options), tiger.advance(3)]
        result = tiger.evaluate(graph, metrics='process', timeline=events, trial_seed=14)
        assert run.scores == result.scores


def test_elapsed_time():
    graph = nx.path_graph(4)
    for steps in ([3], [1, 1, 1], [1, 0, 2]):
        events = [tiger.start('SIR', infected=[0], transmission=1, recovery=0)]
        events.extend(tiger.advance(n) for n in steps)
        result = tiger.evaluate(graph, timeline=events, trace=True, metrics='elapsed',
                                reducers={'elapsed': lambda rows: rows[-1]['time']})
        assert result.scores['elapsed'] == 3
        assert [row['time'] for row in result.history()] == [0, 1, 2, 3]


def main():
    test_service_floor()
    test_service_objective_units()
    test_shared_offer_inputs()
    test_saved_link_attributes()
    test_explicit_numerical_defaults()
    test_service_boundary()
    test_delivery_fraction_type()
    test_threshold_decisions()
    test_support_below_minimum()
    test_single_scenario_mapping()
    test_standalone_mapping()
    test_elapsed_time()


if __name__ == '__main__':
    main()
