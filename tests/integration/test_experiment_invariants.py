"""Check equivalent experiments across units, interventions and public entry points."""

import math
import warnings

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.attacks import run_attack_method
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense, run_defense_method
from graph_tiger.service import delivery, pair_service


def test_protected_rewires():
    for graph in (nx.cycle_graph(5), nx.cycle_graph(5).to_directed()):
        key = tuple if graph.is_directed() else frozenset
        original = list(graph.edges)
        for method in tiger.get_defenses(graph, target='edge'):
            if not method.startswith('rewire'):
                continue
            events = [tiger.decision(), tiger.defend(method)]
            for seed in range(40):
                action = {'protected_edges': [(1, 0)]}
                result = tiger.evaluate(graph, {'actions': [action]}, timeline=events, trace=True, seed=seed)
                move = result.history()[-1]['event']['selected'][0]
                assert key(move['removed'][0]) != key((1, 0))
                assert not graph.has_edge(*move['added'][0])
            plan = tiger.optimize(graph, 'protect_edge', 1, maximize='reachable_pairs', candidates=[(0, 1)],
                                  timeline=events, spend='exact', method='joint', seed=1)
            assert plan['feasible'] and tiger.evaluate(graph, plan).scores['reachable_pairs'] == plan['after']
            with np.testing.assert_raises(ValueError):
                tiger.evaluate(graph, {'actions': [{'protected_edges': original}]}, timeline=events)
            if graph.is_directed():
                action = {'protected_edges': [edge for edge in original if edge != (0, 1)]}
                result = tiger.evaluate(graph, {'actions': [action]}, timeline=events, trace=True, seed=2)
                assert result.history()[-1]['event']['selected'][0]['removed'] == [(0, 1)]
        assert list(graph.edges) == original


def test_successive_defenses():
    for graph in nx.graph_atlas_g():
        if not 3 <= len(graph) <= 6 or not nx.is_connected(graph):
            continue
        for method, scores in [('degree', dict(graph.degree)), ('betweenness', nx.betweenness_centrality(graph))]:
            expected = sorted(graph, key=lambda v: -round(scores[v], 7))[:2]
            for events in ([tiger.defend(method, 2)], [tiger.defend(method), tiger.defend(method)]):
                result = tiger.evaluate(graph, timeline=events + [tiger.attack(method, 2)], trace=True)
                assert [v for row in result.history()[:-1] for v in row['event']['selected']] == expected
                assert result.history()[-1]['blocked'] == expected

    for graph in (nx.path_graph(5), nx.path_graph(5).to_directed()):
        for method in tiger.get_defenses(graph, target='node'):
            events = [tiger.defend(method) for _ in graph]
            result = tiger.evaluate(graph, timeline=events, trace=True, seed=7)
            assert {row['event']['selected'][0] for row in result.history()} == set(graph)
            with np.testing.assert_raises(ValueError):
                tiger.evaluate(graph, timeline=events + [tiger.defend(method)], seed=7)
        events = [tiger.decision(), tiger.defend('degree', 2, recalculate=True), tiger.attack('degree', 3)]
        plan = tiger.optimize(graph, 'protect_node', 1, maximize='reachable_pairs', candidates=[1],
                              timeline=events, method='joint', spend='exact')
        replay = tiger.evaluate(graph, plan, trace=True)
        assert replay.history()[-2]['event']['selected'] == [2, 0]
        assert replay.scores['reachable_pairs'] == plan['after']


def test_protection_inputs():
    graph = nx.cycle_graph(6)
    for name in tiger.get_defenses(graph, target='node'):
        expected = run_attack_method(graph, name, 2, seed=1)
        assert run_attack_method(graph, name, np.uint8(2), seed=1) == expected
        nodes = run_defense_method(graph, name, 2, seed=1, protected=[0, 1])
        assert not set(nodes).intersection({0, 1}) and len(nodes) == 2
        assert run_defense_method(graph, name, np.uint8(2), seed=1, protected=np.array([0, 1])) == nodes
    for name in tiger.get_defenses(graph, target='edge'):
        if name.startswith('rewire'):
            edges = np.array([(1, 0), (2, 1)])
            actual = run_defense_method(graph, name, 1, protected=edges, seed=4)
            assert actual == run_defense_method(graph, name, 1, protected=edges.tolist(), seed=4)


def test_detour_units():
    fields = {'distance': 'weight'}
    for unit in (1, 100, 1e15):
        graph = nx.Graph()
        graph.add_weighted_edges_from([(0, 1, 20 / unit), (1, 2, 25 / unit), (0, 2, 30 / unit)])
        path = graph.copy()
        path.remove_edge(0, 2)
        for block in (1, 3):
            assert pair_service(graph, path, fields, block_size=block)['detour_fraction'] == 1
        assert tiger.measure(path, 'detour_fraction', reference=graph, edge_fields=fields) == 1
        plan = tiger.optimize(graph, 'remove_edge', 1, maximize='detour_fraction', method='joint',
                              spend='exact', edge_fields=fields)
        assert plan['actions'][0]['removed'] == [(0, 2)]
        assert plan['after'] == tiger.evaluate(graph, plan).scores['detour_fraction'] == 1
        path[0][1]['weight'] += 1e-8 / unit
        assert pair_service(graph, path, fields)['detour_fraction'] == 2 / 3


def test_detour_optima():
    # Every triangle satisfies x + y = 1.5 z. Removing z therefore retains every pair.
    for z in range(2, 41, 2):
        for x in range(1, 3 * z // 2):
            y = 3 * z // 2 - x
            if abs(x - y) >= z:
                continue
            choices = []
            for unit in (1, 100):
                graph = nx.Graph()
                graph.add_weighted_edges_from([(0, 1, x / unit), (1, 2, y / unit), (0, 2, z / unit)])
                plan = tiger.optimize(graph, 'remove_edge', 1, maximize='detour_fraction', method='joint',
                                      spend='exact', edge_fields={'distance': 'weight'})
                assert plan['after'] == 1
                choices.append(plan['actions'][0]['removed'])
            assert choices[0] == choices[1]


def test_delivery_units():
    graph = nx.path_graph(2)
    for dtype in (float, np.float16, np.float32):
        for capacity, demand in [(3, 17), (100, 110), (55, 99)]:
            nx.set_edge_attributes(graph, dtype(capacity), 'capacity')
            nx.set_node_attributes(graph, dtype(capacity), 'limit')
            trips = [(0, 1, demand)]
            explicit = delivery(graph, trips, edge_fields={'capacity': 'capacity'})
            assert delivery(graph, trips) == explicit
            assert math.isclose(explicit['delivered'], capacity, rel_tol=1e-14)
            del graph[0][1]['capacity']
            assert delivery(graph, trips, node_capacity='limit') == explicit
    for dtype in (np.float16, np.float32):
        for limit in range(1, 31):
            nx.set_edge_attributes(graph, dtype(limit), 'capacity')
            for demand in range(limit + 1, 101):
                trips = [(0, 1, demand)]
                result = delivery(graph, trips)
                assert result == delivery(graph, trips, edge_fields={'capacity': 'capacity'})
                assert math.isclose(result['delivered'], limit, rel_tol=1e-14)
    nx.set_edge_attributes(graph, 1e-200, 'capacity')
    assert delivery(graph, [(0, 1, 1e200)])['delivered'] == 1e-200
    with np.testing.assert_raises_regex(ValueError, 'rescale'):
        delivery(graph, [(0, 1, 1e308)] * 2)


def test_efficiency_units():
    fields = {'distance': 'd'}
    graph = nx.path_graph(3)
    for scale in (1., 1e-308, 1e308):
        nx.set_edge_attributes(graph, scale, 'd')
        for name in ('retained_efficiency', 'reference_efficiency_ratio', 'average_inverse_distance'):
            options = {} if name == 'average_inverse_distance' else dict(reference=graph)
            expected = 5 / 6 / scale if not options else 1.
            with np.errstate(over='raise', invalid='raise'):
                score = tiger.measure(graph, name, edge_fields=fields, **options)
                result = tiger.evaluate(graph, metrics=name, edge_fields=fields)
                run = tiger.simulate(graph, 'attack', steps=0, metric=name, trials=1, edge_fields=fields)
                plan = tiger.optimize(graph, 'protect_node', 1, maximize=name, edge_fields=fields)
            for actual in (score, result.scores[name], run.scores[name], plan['after']):
                assert math.isclose(actual, expected, rel_tol=1e-13)
        original = graph.copy()
        original.remove_edge(1, 2)
        assert tiger.measure(graph, 'retained_efficiency', reference=original, edge_fields=fields) == 1
        ratio = tiger.measure(graph, 'reference_efficiency_ratio', reference=original, edge_fields=fields)
        assert math.isclose(ratio, 2.5)
        assert graph[0][1]['d'] == scale


def test_mixed_distances():
    graph = nx.path_graph(3)
    options = dict(edge_fields={'distance': 'd'})
    for x, y in [(.1, 1e308), (1e-308, 10.)]:
        graph[0][1]['d'], graph[1][2]['d'] = x, y
        expected = (1 / x + 1 / y + 1 / (x + y)) / 3
        with np.errstate(over='raise', invalid='raise'):
            for name in ('reference_efficiency_ratio', 'retained_efficiency'):
                assert tiger.measure(graph, name, reference=graph, **options) == 1
            assert math.isclose(tiger.measure(graph, 'average_inverse_distance', **options), expected)
            relative = tiger.measure(graph, 'average_inverse_distance', normalized=True, ideal_efficiency=1 / x,
                                     **options)
            assert math.isclose(relative, expected * x)
    graph[0][1]['d'], graph[1][2]['d'] = 1e-308, 1e308
    with np.testing.assert_raises_regex(ValueError, 'range'):
        pair_service(graph, graph, **options)


def test_conflicting_simulation_inputs():
    graph = nx.path_graph(5)
    model = 'local_load_sharing'
    capacities = dict.fromkeys(graph, 3)
    for key, options in [('initial_failures', dict(initial_failures=[0], attack_budget=999)),
                         ('initial_failures', dict(initial_failures=[0], attack='random_edge')),
                         ('initial_failures', dict(initial_failures=[], k_a=1)),
                         ('capacities', dict(capacities=capacities, r=.2))]:
        with np.testing.assert_raises_regex(ValueError, key):
            Cascading(graph, model, **options)
        with np.testing.assert_raises_regex(ValueError, key):
            tiger.simulate(graph, model, **options)
        events = [tiger.decision(), tiger.start(model, **options)]
        with np.testing.assert_raises_regex(ValueError, key):
            tiger.evaluate(graph, timeline=events)
        with np.testing.assert_raises_regex(ValueError, key):
            tiger.optimize(graph, 'add_edge', 1, maximize='reachable_pairs', timeline=events)
    sim = Cascading(graph, model, initial_failures=[0], attack=None, attack_budget=0, capacities=capacities)
    assert sim.failed == {0}
    for name, options in [('linear_threshold', dict(threshold=1)), ('SIS', {}),
                          ('attack', dict(defense='degree', defense_budget=1)), ('defense', {}), (model, {})]:
        with np.testing.assert_raises_regex(ValueError, 'edge_attributes'):
            tiger.simulate(graph, name, edge_attributes={'x': 2}, trials=1, steps=1, **options)
    tiger.simulate(graph, 'SIS', diffusion='max', method='add_edge_random', k=1,
                   edge_attributes={'x': 2}, trials=1, steps=1)


def test_defense_horizon():
    graph = nx.path_graph(5)
    for method, steps, applied in [('degree', 0, 3), ('add_edge_random', 1, 1), ('add_edge_random', 4, 3)]:
        options = dict(defense=method, defense_budget=3, steps=steps, seed=5, trials=1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = tiger.simulate(graph, 'defense', keep_trials=True, **options)
            sim = Defense(graph, **options)
            assert result.history() == sim.run_simulation()
        assert len([w for w in caught if 'defense_budget' in str(w.message)]) == (2 if applied < 3 else 0)
        assert result['requested_budget'] == 3
        assert result['applied_budget'] == sim.applied_budget == applied
        assert result.trial()['applied_budget'] == applied
        assert graph.size() == 4
        if method == 'add_edge_random':
            assert len(sim.sim_info[steps]['edges_added']) == applied


def test_policy_bounds():
    for graph in (nx.empty_graph(3), nx.complete_graph(4), nx.path_graph(4), nx.path_graph(4).to_directed()):
        missing = len(list(nx.non_edges(graph)))
        for discover in (tiger.get_attacks, tiger.get_defenses):
            details = discover(graph, details=True)
            assert list(details) == discover(graph)
            for name, info in details.items():
                if info['target'] == 'node':
                    expected = len(graph)
                elif discover is tiger.get_attacks:
                    expected = graph.size()
                elif name.startswith('rewire'):
                    expected = graph.size() if missing else 0
                else:
                    expected = missing
                assert info['budget_bound'] == expected


def test_simulation_settings():
    graph = nx.path_graph(5)
    standalone = tiger.get_simulations(graph, details=True)
    timeline = tiger.get_simulations(graph, timeline=True, details=True)
    for details in standalone.values():
        assert {'dependencies', 'solver'}.isdisjoint(details['parameters'])
    for details in timeline.values():
        assert {'dependencies', 'solver'} <= set(details['parameters'])
        assert len(set(details['parameters'])) == len(details['parameters'])
    for model in ('SIS', 'SIR'):
        for alias, name in timeline[model]['aliases'].items():
            assert standalone[model]['aliases'][alias] == name
            for key in (alias, name):
                process = tiger.start(model, dependencies=[dict(target=1, providers=[0])], **{key: 0})
                events = [process, {'remove_nodes': [0]}, tiger.advance(1)]
                assert tiger.evaluate(graph, timeline=events, metrics='operating_fraction').scores == {
                    'operating_fraction': .6}
            options = {alias: 0, name: 0}
            with np.testing.assert_raises(TypeError):
                tiger.simulate(graph, model, **options)
            with np.testing.assert_raises(TypeError):
                tiger.evaluate(graph, timeline=[tiger.start(model, **options)])


def main():
    test_protected_rewires()
    test_successive_defenses()
    test_protection_inputs()
    test_detour_units()
    test_detour_optima()
    test_delivery_units()
    test_efficiency_units()
    test_mixed_distances()
    test_conflicting_simulation_inputs()
    test_defense_horizon()
    test_policy_bounds()
    test_simulation_settings()


if __name__ == '__main__':
    main()
