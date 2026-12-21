"""Check equivalent inputs, interventions and observations across experiment interfaces."""

from array import array
from collections import deque

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.service import alternative_paths, delivery
from graph_tiger.simulations import Simulation


def test_saved_collections():
    graph = nx.path_graph(4)
    for outages in (deque([1]), array('i', [1])):
        plan = tiger.optimize(graph, 'protect_node', 1, maximize='reachable_pairs',
                              scenarios=dict(remove_nodes=outages))
        outages[0] = 2
        assert tiger.evaluate(graph, plan).scores['reachable_pairs'] == plan['after'] == 6

    trips = np.empty(1, dtype=object)
    trips[0] = [0, 3, 3]
    plan = tiger.optimize(graph, 'protect_node', 1, maximize={'delivered': dict(trips=trips)},
                          scenarios=dict(remove_nodes=[1]))
    trips[0][2] = 19
    assert tiger.evaluate(graph, plan).scores['delivered'] == plan['after'] == 3


def test_demand_shortfall():
    limit = 2**53
    for cls in (nx.Graph, nx.DiGraph):
        graph = nx.path_graph(2, create_using=cls)
        for dtype in (float, np.float64, int):
            graph[0][1]['capacity'] = dtype(limit)
            metric = {'lost_demand': dict(trips=[(0, 1, dtype(limit)), (0, 1, 1)])}
            assert tiger.measure(graph, metric) == 1
            assert tiger.simulate(graph, 'attack', attack_budget=0, metric=metric, trials=1).scores['lost_demand'] == 1
            plan = tiger.optimize(graph, 'portfolio', 1, minimize=metric, method='joint',
                                  candidates=[dict(capacity=[(0, 1, 2)])])
            assert (plan['before'], plan['after'], plan['spent']) == (1, 0, 1)
            assert tiger.evaluate(graph, plan).scores['lost_demand'] == 0
        for extra in (.25, .5, 1.5):
            trips = [(0, 1, limit), (0, 1, extra)]
            assert delivery(graph, trips)['lost_demand'] == delivery(graph, trips[::-1])['lost_demand'] == extra
        graph.add_node(2)
        trips = [(0, 1, 1e12), (0, 2, 1e-5)]
        assert delivery(graph, trips)['lost_demand'] == delivery(graph, trips[::-1])['lost_demand'] == 1e-5


def test_uniform_route_lengths():
    # The extra neighbor of 2 makes bidirectional searches expand different frontiers.
    for cls in (nx.Graph, nx.DiGraph):
        graph = nx.empty_graph(7, create_using=cls)
        graph.add_edges_from([(2, 0), (0, 6), (6, 3), (2, 5), (5, 1), (1, 3), (2, 4)])
        nx.set_edge_attributes(graph, 1, 'capacity')
        graph[2][5]['capacity'] = 0
        trips = [(2, 3, 1)]
        outcomes = []
        for length in (None, 1, 3.5):
            nx.set_edge_attributes(graph, length, 'length')
            fields = {'distance': 'length'} if length else {}
            data = delivery(graph, trips, edge_fields=fields)
            routes = alternative_paths(graph, 2, 3, 2, fields)
            plan = tiger.optimize(graph, 'portfolio', 1, maximize={'delivered': dict(trips=trips)},
                                  candidates=[dict(capacity=[(2, 5, 1)])], method='joint', edge_fields=fields)
            scores = tiger.measure(graph, 'alternative_betweenness', k=1, edge_fields=fields)
            outcomes.append((data, routes, scores, plan['spent']))
            assert plan['before'] == data['delivered'] and plan['after'] == 1
            assert tiger.evaluate(graph, plan).scores['delivered'] == 1
        assert outcomes[0] == outcomes[1] == outcomes[2]


def test_portfolio_entries():
    for method in ('greedy', 'ranked', 'joint'):
        graph = nx.path_graph(5)
        for make in (np.array, list):
            pool = [dict(added=make([(0, v)])) for v in (2, 3)]
            plan = tiger.optimize(graph, 'portfolio', 2, maximize='average_inverse_distance',
                                  candidates=pool, method=method, spend='exact')
            assert plan['spent'] == 2 and tiger.evaluate(graph, plan).scores['average_inverse_distance'] == plan['after']

        # Each offer can be bought once, including two identical capacity increments.
        graph = nx.path_graph(2)
        graph[0][1]['capacity'] = 1
        pool = [dict(capacity=[(0, 1, 1)]) for _ in range(2)]
        metric = {'lost_demand': dict(trips=[(0, 1, 4)])}
        plan = tiger.optimize(graph, 'portfolio', 3, minimize=metric, candidates=pool, method=method)
        assert (plan['spent'], plan['after']) == (2, 1)
        assert tiger.evaluate(graph, plan).scores['lost_demand'] == 1


def test_observing_stability():
    graph = nx.path_graph(5)
    for model in ('motter_lai', 'crucitti', 'local_load_sharing'):
        events = [tiger.start(model), tiger.advance(4)]
        for event in (dict(observe=len), tiger.decision(), tiger.attack('degree', 0), dict(remove_nodes=[])):
            case, = tiger.evaluate(graph, timeline=events + [event], metrics='process', seed=1)['cases']
            assert (case['termination'], case['period']) == ('stable', 1)
        case, = tiger.evaluate(graph, timeline=events + [dict(remove_nodes=[2])], seed=1)['cases']
        assert (case['termination'], case['period']) == ('horizon', None)


def test_route_collections():
    graph = nx.path_graph(4)
    trips = [(0, 3, 3)]
    paths = [[[0, 3], [0, 1, 2, 3]]]
    for make in (iter, list, lambda rows: dict(enumerate(rows))):
        def metric():
            return {'delivered': dict(trips=trips, routes=make(paths))}

        assert tiger.measure(graph, metric()) == 3
        assert tiger.evaluate(graph, metrics=metric()).scores['delivered'] == 3
        assert tiger.simulate(graph, 'attack', metric=metric(), attack_budget=0, trials=1).scores['delivered'] == 3
        plan = tiger.optimize(graph, 'protect_node', 1, maximize=metric(), scenarios=dict(remove_nodes=[1]))
        assert tiger.evaluate(graph, plan).scores['delivered'] == plan['after'] == 3


def test_expected_counts():
    graph = nx.path_graph(5)
    for base in (1, 10**12, 10**18):
        for gain in (1, 2, 3):
            metric = {'delivered': dict(trips=[(0, 1, base), (0, 4, gain)], routes=[[[0, 1]], [[0, 4]]])}
            for method in ('greedy', 'ranked', 'joint'):
                for weight in (1, .5):
                    cases = [dict(weight=weight), dict(remove_nodes=[4], weight=1)]
                    plan = tiger.optimize(graph, 'add_edge', 1, maximize=metric, candidates=[(0, 4)],
                                          method=method, scenarios=cases)
                    assert plan['spent'] == 1
                    assert tiger.evaluate(graph, plan).scores['delivered'] == plan['after']


def test_repeated_count_comparisons():
    graph = nx.path_graph(4)
    base = 10**18

    def count(current):
        return base + int(current.has_edge(0, 3))

    # Half of these trials retain both endpoints. Rounding the mean would hide the gain.
    events = [tiger.decision(), tiger.attack('random_node', 1)]
    settings = dict(timeline=events, trials=4, seed=2)
    for jobs in (1, 2):
        plan = tiger.optimize(graph, 'add_edge', 1, maximize=count, candidates=[(0, 2), (0, 3)],
                              method='joint', n_jobs=jobs, **settings)
        assert plan['actions'][0]['added'] == [(0, 3)]
        report = tiger.evaluate(graph, plan)
        scores = [run['scores']['count'] for run in report['cases'][0]['trials']]
        assert sorted(scores) == [base, base, base + 1, base + 1]
        assert report.scores['count'] == plan['after'] and isinstance(plan['after'], float)


def test_equivalent_reference_values():
    graph = nx.path_graph(4)
    for key in ('capacity', 'seats', 'threshold'):
        assign = nx.set_edge_attributes if key == 'capacity' else nx.set_node_attributes
        assign(graph, 1, key)
        options = dict(maximize={'delivered': dict(trips=[(0, 3, 5)], node_capacity=None if key == 'capacity' else key)})
        if key == 'threshold':
            events = [tiger.decision(), tiger.start('linear_threshold', seeds=[0]), tiger.advance(3)]
            options = dict(maximize='process', timeline=events)
        plan = tiger.optimize(graph, 'protect_node', 0, **options)
        for value in (np.int64(1), 1., np.float32(1)):
            assign(graph, value, key)
            assert list(tiger.evaluate(graph, plan).scores.values()) == [plan['after']]
        assign(graph, 1.0000000000000002, key)
        with np.testing.assert_raises_regex(ValueError, 'reference graph'):
            tiger.evaluate(graph, plan)


def test_previous_plan_references():
    # Reference saved by TIGER before numeric attributes were canonicalized.
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 1., 'capacity')
    reference = '5c353abe09f3140797125fd142dd7a5faeec315405aeba54e2cc470cf103e179'
    for prefix in ('', 'v2:'):
        plan = dict(actions=[], metadata=dict(reference=prefix + reference))
        assert tiger.evaluate(graph, plan, metrics='reachable_pairs').scores['reachable_pairs'] == 3
        with np.testing.assert_raises_regex(ValueError, 'reference graph'):
            tiger.evaluate(nx.path_graph(3), plan)


def test_prepared_graph_arguments():
    graph = nx.path_graph(4)
    prepared = Simulation.prepare_graph(graph)
    assert tiger.get_simulations(prepared) == tiger.get_simulations(graph)
    for call in (tiger.get_measures, tiger.get_attacks, tiger.get_defenses, tiger.evaluate,
                 lambda g: tiger.measure(g, 'reachable_pairs'),
                 lambda g: tiger.optimize(g, 'protect_node', 1, maximize='reachable_pairs')):
        with np.testing.assert_raises_regex(TypeError, 'NetworkX'):
            call(prepared)


def main():
    test_saved_collections()
    test_demand_shortfall()
    test_uniform_route_lengths()
    test_portfolio_entries()
    test_observing_stability()
    test_route_collections()
    test_expected_counts()
    test_repeated_count_comparisons()
    test_equivalent_reference_values()
    test_previous_plan_references()
    test_prepared_graph_arguments()


if __name__ == '__main__':
    main()
