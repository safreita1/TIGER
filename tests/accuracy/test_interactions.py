"""Cross-interface checks with independent references. Pass a draw count for the nightly run."""

from collections import ChainMap, UserDict
from fractions import Fraction
from itertools import combinations, product
from math import isclose, prod
from random import Random
import sys
from types import MappingProxyType

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.simulations import Simulation


def covering_cases(*axes, order=2):
    """Keep a row when it covers a new interaction of the requested order."""
    groups = list(combinations(range(len(axes)), order))
    seen = set()
    for row in product(*(range(len(axis)) for axis in axes)):
        size = len(seen)
        for group in groups:
            seen.add((group, tuple(row[i] for i in group)))
        if len(seen) > size:
            yield tuple(axis[i] for axis, i in zip(axes, row))
    assert len(seen) == sum(prod(len(axes[i]) for i in group) for group in groups)


def test_recovery_order():
    graph = nx.path_graph(3)
    for model, metric, expected in [('SIR', 'recovered_count', [0, 1, 2]), ('SIS', 'infected_count', [1, 1, 2])]:
        settings = dict(infected=[0], transmission=1, recovery=1)
        run = tiger.simulate(graph, model, steps=2, trials=1, **settings)
        events = [tiger.start(model, **settings), tiger.advance(2)]
        report = tiger.evaluate(graph, timeline=events, metrics='process', trace='metrics')
        assert run.history() == [row['scores'][metric] for row in report.history()] == expected


def test_discovered_policies():
    # Relabeling a graph in the same node order should preserve the actual edits.
    for directed in (False, True):
        graph = nx.cycle_graph(6, create_using=nx.DiGraph if directed else nx.Graph)
        graph.add_edges_from(nx.gnp_random_graph(6, .25, directed=directed, seed=1).edges)
        for policies, event in [(tiger.get_attacks, tiger.attack), (tiger.get_defenses, tiger.defend)]:
            for method in policies(graph):
                settings = dict(timeline=[event(method)], seed=12, trace='graph', metrics='reachable_pairs')
                expected = tiger.evaluate(graph, **settings).graph()
                for labels in (list('fedcba'), [('site', i) for i in graph], [object() for _ in graph]):
                    mapping = dict(enumerate(labels))
                    network = nx.relabel_nodes(graph, mapping)
                    result = tiger.evaluate(network, **settings).graph()
                    assert set(result) == {mapping[v] for v in expected}, method
                    assert result.size() == expected.size(), method
                    assert all(result.has_edge(mapping[u], mapping[v]) for u, v in expected.edges), method


def test_connectivity_defaults():
    # One unrestricted link joins at most two weak components.
    for cls, n, method, spare in product((nx.Graph, nx.DiGraph), range(2, 5),
                                          ('greedy', 'ranked', 'joint'), (0, 1)):
        graph = nx.empty_graph(n, create_using=cls)
        for settings in (None, {'update': 'auto'}, {'update': 'rebuild'}, {'verify': 'direct'}):
            plan = tiger.optimize(graph, 'add_edge', n - 1 - spare, minimize='component_count',
                                  method=method, connectivity='require', numerics=settings, seed=3)
            assert plan['feasible'] is (spare == 0), (cls, method, n, spare, settings)
            if not spare:
                assert plan['spent'] == n - 1 and plan['after'] == 1
                assert tiger.evaluate(graph, plan).scores['component_count'] == 1


def test_delayed_plans():
    # Enumerate the feasible plans on the graph at the decision, including the empty set.
    links = [(0, 4), (4, 1), (2, 4), (4, 3), (0, 2), (1, 3)]
    axes = [(nx.Graph, nx.DiGraph), (1, 2), (1, 2), (int, np.uint8), (list, iter, tuple),
            (None, {'update': 'auto'}, {'verify': 'direct'}), (dict, ChainMap, MappingProxyType)]
    for cls, budget, jobs, cast, pool, numerics, wrapper in covering_cases(*axes):
        graph = cls()
        graph.add_nodes_from(range(5))
        graph.add_weighted_edges_from([(0, 1, cast(1)), (1, 2, cast(3)), (2, 3, cast(4)), (0, 3, cast(2))])
        expected = []
        for count in range(budget + 1):
            for subset in combinations(links, count):
                current = graph.copy()
                current.remove_edge(0, 1)
                current.add_edges_from(subset, weight=2)
                if nx.is_connected(current.to_undirected()):
                    lengths = nx.all_pairs_dijkstra_path_length(current)
                    expected.append(sum(1 / d for u, row in lengths for v, d in row.items() if u != v) / 20)

        case = wrapper(dict(timeline=[dict(remove_edges=[(0, 1)]), tiger.decision()]))
        metric = 'average_inverse_distance'
        plan = tiger.optimize(graph, 'add_edge', budget, maximize=metric, method='joint', connectivity='require',
                              candidates=pool(links), edge_fields={'distance': 'weight'}, edge_attributes={'weight': cast(2)},
                              scenarios=case, n_jobs=jobs, numerics=numerics, seed=17)
        assert plan['feasible'] and plan['metadata']['optimal'] and plan['spent'] <= budget
        assert isclose(plan['after'], max(expected)), (cls, budget, jobs, cast, pool, numerics, wrapper)
        replay = tiger.evaluate(graph, plan, trace='graph')
        assert replay.scores[metric] == plan['after']
        assert nx.is_connected(replay.graph().to_undirected())
        assert graph.size() == 4 and graph.has_edge(0, 1) and not graph.degree(4)


def test_service_decisions():
    # In half-units every upgrade is a count. Check every feasible subset of size zero or one.
    for cls, n, scale, minimum in product((nx.Graph, nx.DiGraph), (8, 2**53, 2**54), (1, 2), range(5)):
        graph = cls()
        graph.add_edge(0, 1, capacity=n * scale)
        trips = [(0, 1, n * scale), (0, 1, 4 * scale)]
        gains = [1, 3, 5]
        offers = [dict(capacity=[(0, 1, gain * scale / 2)]) for gain in gains]
        for metric, sense in [('delivered', 'maximize'), ('lost_demand', 'minimize')]:
            plan = tiger.optimize(graph, 'portfolio', 1, method='joint', candidates=offers,
                                  floors={'delivered': (n + minimum) * scale}, **{sense: {metric: dict(trips=trips)}})
            best = max((gain for gain in [0] + gains if gain >= 2 * minimum), default=None)
            assert plan['feasible'] is (best is not None), (cls, n, scale, minimum, metric)
            if best is not None:
                report = tiger.evaluate(graph, plan, metrics=['delivered', 'lost_demand'], trace='both', trials=2)
                assert report.scores['lost_demand'] == (8 - best) * scale / 2
                assert report.graph(trial=0)[0][1]['capacity'] == (n + Fraction(best, 2)) * scale
                for row in (report, report.case(), report.trial(0), report.history(trial=0)[-1]):
                    assert isinstance(row['scores']['delivered'], (int, float))
            assert graph[0][1]['capacity'] == n * scale


def test_service_targets():
    from graph_tiger.service import service_over_time

    graph = nx.path_graph(2)
    for demand in range(1, 41):
        for served in range(demand + 1):
            for unit in (1, 10, 100, 128):
                target = served / demand
                amount, capacity = demand / unit, served / unit
                result = service_over_time([amount], [capacity], target)
                assert result['availability'] == 1, (demand, served, unit)
                graph[0][1]['capacity'] = capacity
                plan = tiger.optimize(graph, 'protect_edge', 0, method='joint',
                                      maximize={'delivery_fraction': dict(trips=[(0, 1, amount)])},
                                      floors={'delivery_fraction': target})
                assert plan['feasible'] and plan['after'] == target, (demand, served, unit)
                assert service_over_time([1], [target], target)['availability'] == 1
                if target < 1:
                    higher = np.nextafter(target, 1.)
                    assert service_over_time([amount], [capacity], higher)['availability'] == 0


def check_threshold(graph, seed, scale, cast, wrapper, container, prepared, split):
    # Compute rounds with integer addition on the original graph, independently of TIGER.
    nodes = list(graph)
    active = {nodes[0]}
    expected = [1]
    for _ in range(4):
        neighbors = graph.predecessors if graph.is_directed() else graph.neighbors
        active |= {v for v in nodes if sum(graph[u][v]['units'] for u in neighbors(v) if u in active) >= 4}
        expected.append(len(active))

    network = graph.copy()
    if cast is Fraction:
        scale = Fraction(str(scale))
    for _, _, data in network.edges(data=True):
        data['w'] = cast(data['units'] * scale)
    fields = {'strength': 'w'}

    def inputs():
        return dict(seeds=container(nodes[:1]), threshold=wrapper(dict.fromkeys(nodes, cast(4 * scale))))

    source = Simulation.prepare_graph(network) if prepared else network
    run = tiger.simulate(source, 'linear_threshold', steps=4, trials=1, seed=seed, edge_fields=fields, **inputs())
    assert run.history() == expected, (run.history(), expected)
    events = [tiger.start('linear_threshold', **inputs())] + [tiger.advance(i) for i in split]
    report = tiger.evaluate(network, timeline=events, metrics='process', trial_seed=seed, edge_fields=fields, trace='both')
    actual = [row['scores']['active_count'] for row in report.history()]
    assert actual == expected, (actual, expected)
    return actual


def check_draw(seed, directed, labels, *options):
    rng = Random(seed)
    nodes = [labels(i) for i in range(rng.randint(4, 12))]
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(nodes)
    for u, v in combinations(nodes, 2):
        if rng.random() < .32:
            if directed and rng.randrange(2):
                u, v = v, u
            graph.add_edge(u, v, units=rng.randint(0, 6))
    try:
        check_threshold(graph, seed, *options)
    except AssertionError as error:
        # Minimize a failed example while keeping labels, node order and the original seed.
        for u, v, data in list(graph.edges(data=True)):
            graph.remove_edge(u, v)
            try:
                check_threshold(graph, seed, *options)
            except AssertionError:
                continue
            graph.add_edge(u, v, **data)
        raise AssertionError((seed, directed, options, nodes, list(graph.edges(data=True)))) from error


def check_interactions(order, seed, draws=0):
    axes = [(False, True), (int, str, lambda i: ('site', i)), (1, .25, .1), (float, np.float64, Fraction),
            (dict, UserDict, MappingProxyType), (list, tuple, iter), (False, True), ((4,), (1, 3), (2, 1, 1))]
    for i, row in enumerate(covering_cases(*axes, order=order)):
        check_draw(seed + i, *row)
    rng = Random(seed)
    for _ in range(draws):
        check_draw(rng.randrange(2**31), *(rng.choice(axis) for axis in axes))
    return i + 1 + draws


def test_threshold_boundaries():
    # Incoming totals of 3, 4 and 5 straddle the threshold. Two later rounds
    # require contributions from different sources, including a prior round.
    for cls, cast, scale in product((nx.Graph, nx.DiGraph), (np.float64, Fraction), (.1, .25)):
        graph = cls()
        graph.add_weighted_edges_from([(0, 1, 3), (0, 2, 4), (0, 3, 5), (2, 4, 1), (3, 4, 3),
                                       (0, 5, 2), (4, 5, 2), (5, 6, 4)], weight='units')
        graph = nx.relabel_nodes(graph, {v: ('site', v) for v in graph})
        for prepared, wrapper, container, split in [(False, dict, list, (4,)),
                                                     (True, MappingProxyType, iter, (2, 1, 1))]:
            history = check_threshold(graph, 17, scale, cast, wrapper, container, prepared, split)
            assert history == [1, 3, 4, 5, 6]


def test_interactions():
    check_interactions(2, 17)


def main():
    test_recovery_order()
    test_discovered_policies()
    test_connectivity_defaults()
    test_delayed_plans()
    test_service_decisions()
    test_service_targets()
    test_threshold_boundaries()
    draws = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    seed = int(sys.argv[2]) % (2**31) if len(sys.argv) > 2 else 17
    print('Input seed', seed)
    print(check_interactions(4 if draws else 2, seed, draws), 'threshold experiments passed')


if __name__ == '__main__':
    main()
