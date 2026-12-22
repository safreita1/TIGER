"""Decision boundaries shared by measures, policies, searches and replay."""

from fractions import Fraction
from itertools import product

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.attacks import run_attack_method
from graph_tiger.defenses import run_defense_method
from graph_tiger.service import alternative_paths, delivery


def test_strength_ties():
    fields = dict(strength='s')
    for direction in ('in', 'out'):
        options = dict(direction=direction, edge_fields=fields)
        plan = None
        for cast in (float, Fraction):
            graph = nx.DiGraph()
            graph.add_nodes_from('ABCD')
            for u, v, w in [('A', 'C', '0.3'), ('B', 'C', '0.1'), ('B', 'D', '0.2')]:
                a, b = (u, v) if direction == 'out' else (v, u)
                graph.add_edge(a, b, s=cast(w))
            for policy in (run_attack_method, run_defense_method):
                assert policy(graph, 'weighted_degree', 1, **options) == ['A']
            timeline = [tiger.decision(), tiger.attack('weighted_degree', direction=direction)]
            current = tiger.optimize(graph, 'protect_node', 1, method='joint', timeline=timeline,
                                     maximize='reachable_pairs', seed=17, edge_fields=fields)
            plan = plan or current
            assert current['actions'] == plan['actions']
            assert plan['actions'][0]['protected_nodes'] == ['A']
            assert tiger.evaluate(graph, plan).scores['reachable_pairs'] == plan['after'] == 3
            graph[a][b]['s'] = np.nextafter(.2, 1)
            assert run_attack_method(graph, 'weighted_degree', 1, **options) == ['B']


def test_route_ties():
    fields = dict(distance='d', capacity='c')
    trips = [(0, 3, 5)]
    for kind in (nx.Graph, nx.DiGraph):
        plan = None
        for cast in (float, Fraction):
            graph = kind()
            for u, v, d, c in [(0, 1, '0.1', 1), (1, 3, '0.2', 1), (0, 2, '0.15', 5), (2, 3, '0.15', 5)]:
                graph.add_edge(u, v, d=cast(d), c=c)
            assert delivery(graph, trips, edge_fields=fields)['delivered'] == 1
            assert alternative_paths(graph, 0, 3, edge_fields=fields)[0] == [0, 1, 3]
            current = tiger.optimize(graph, 'protect_edge', 1, method='joint', edge_fields=fields,
                                     scenarios=dict(remove_edges=[(0, 2)]), maximize=dict(delivered=dict(trips=trips)))
            plan = plan or current
            assert current['actions'] == plan['actions']
            assert tiger.evaluate(graph, plan).scores['delivered'] == plan['after'] == 1
            graph[1][3]['d'] = np.nextafter(.2, 1)
            assert delivery(graph, trips, edge_fields=fields)['delivered'] == 5


def test_distinct_routes():
    # A tiny positive length still distinguishes the paths when a common unit would be very small.
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, Fraction(1, 10**25)), (1, 2, Fraction(1, 3)), (0, 2, Fraction(1, 3))])
    fields = dict(distance='weight')
    paths = alternative_paths(graph, 0, 2, edge_fields=fields)
    assert paths == [[0, 2], [0, 1, 2]]
    assert delivery(graph, [(0, 2, 1)], edge_fields=fields)['paths'] == paths[:1]


def test_fraction_boundaries():
    def process(model, **options):
        return dict(timeline=[tiger.decision(), tiger.start(model, **options), tiger.advance(1)])

    infected = process('SIR', infected=[0], b=0, d=0)
    outage = dict(scenarios=dict(remove_edges=[(1, 2)]))
    cases = [('detour_fraction', 3, {}, outage),
             ('degree', 4, dict(node=0, normalized=True), {}),
             ('prevalence', 3, {}, infected),
             ('infected_fraction', 3, {}, infected),
             ('recovered_fraction', 3, {}, process('SIR', infected=[0], b=0, d=1)),
             ('active_fraction', 3, {}, process('independent_cascade', seeds=[0], probability=0)),
             ('active_fraction', 3, {}, process('linear_threshold', seeds=[0], threshold=2))]
    for name, size, options, scenario in cases:
        for floor in (1/3, Fraction(1, 3), np.nextafter(1/3, 1)):
            plan = tiger.optimize(nx.path_graph(size), 'protect_edge', 0, method='joint', seed=9,
                                  maximize={name: options}, floors={name: floor}, **scenario)
            assert plan['feasible'] == (floor <= Fraction(1, 3)), name
    plan = tiger.optimize(nx.path_graph(3), 'protect_edge', 1, method='joint', maximize='operating_fraction',
                          floors=dict(detour_fraction=Fraction(1, 3)), **outage)
    assert plan['spent'] == 0


def test_degree_vectors():
    for mode, normalized in product(('undirected', 'in', 'out', 'total'), (True, False)):
        graph = nx.Graph() if mode == 'undirected' else nx.DiGraph()
        graph.add_nodes_from(range(7))
        for u, v, w in [(0, 1, .01), (0, 2, .02), (0, 3, .03), (4, 5, .01), (4, 6, .05)]:
            a, b = (v, u) if mode == 'in' else (u, v)
            graph.add_edge(a, b, s=w)
        fields = dict(strength='s')
        for name, info in tiger.get_measures(graph, edge_fields=fields, details=True).items():
            if 'degree' not in name:
                continue
            options = dict(normalized=normalized)
            if mode != 'undirected':
                options['direction'] = mode
            if normalized and name.startswith('weighted'):
                options['weight_bound'] = 1
            vector = tiger.measure(graph, name, edge_fields=fields, **options)
            for item, value in vector.items():
                settings = dict(options, **{info['target']: item})
                assert tiger.measure(graph, name, edge_fields=fields, **settings) == value, (name, item)
            if name == 'weighted_edge_degree':
                first = next(iter(graph.edges))
                divisor = (24 if mode == 'total' else 12) - (2 if mode in ('undirected', 'total') else 1)
                assert vector[first] == float(Fraction(5, 100 * (divisor if normalized else 1)))
                assert max(vector, key=vector.get) == first


def test_exact_bounds():
    for name, selector in [('weighted_degree', dict(node=0)), ('spectral_radius', {})]:
        for bound in (2**53 + 1, 2**53 + 3, Fraction(1, 1)):
            graph = nx.Graph()
            graph.add_edge(0, 1, s=int(bound))
            fields = dict(strength='s')
            metric = {name: dict(selector, normalized=True, weight_bound=bound)}
            calls = [lambda: tiger.measure(graph, metric, edge_fields=fields),
                     lambda: tiger.evaluate(graph, metrics=metric, edge_fields=fields).scores[name],
                     lambda: tiger.optimize(graph, 'protect_edge', 0, maximize=metric, edge_fields=fields)['after']]
            for call in calls:
                assert np.isclose(call(), 1)
            graph[0][1]['s'] += 1
            for call in calls:
                with np.testing.assert_raises_regex(ValueError, 'exceeds weight_bound'):
                    call()


def test_local_overload():
    graph = nx.path_graph(3)
    graph[0][1]['s'], graph[1][2]['s'] = .1, .2
    for policy in ('degree', 'greedy', 'max_flow', 'proportional'):
        start = tiger.start('local_load_sharing', capacities={0: 1, 1: .3, 2: 1}, allocation=policy)
        result = tiger.evaluate(graph, edge_fields={'strength': 's'}, timeline=[start, tiger.advance(1)],
                                trace='both')
        assert not result.history()[-1]['failed'], policy
        for capacity, failed in [(.3, False), (np.nextafter(.3, 0), True), (Fraction(3, 10), False)]:
            start = tiger.start('local_load_sharing', initial_load={0: .1, 1: 0, 2: .2},
                                capacities={0: 1, 1: capacity, 2: 1}, allocation=policy)
            result = tiger.evaluate(nx.path_graph(3), metrics=['served_load', 'lost_load', 'pending_load'],
                                    timeline=[start, dict(remove_nodes=[0, 2]), tiger.advance(2)])
            assert result.scores['served_load'] == (0 if failed else .3), (policy, capacity)
            assert result.scores['lost_load'] == (.3 if failed else 0)


def main():
    test_strength_ties()
    test_route_ties()
    test_distinct_routes()
    test_fraction_boundaries()
    test_degree_vectors()
    test_exact_bounds()
    test_local_overload()


if __name__ == '__main__':
    main()
