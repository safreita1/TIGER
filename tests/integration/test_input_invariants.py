"""Cross-interface checks for candidate pools, scalar types and experiment inputs."""

from itertools import permutations

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.indices import resistance_bounds
from graph_tiger.structure import fault_tolerant_routes, vertex_score


def test_candidate_limits():
    for n in (4, 5):
        graph = nx.empty_graph(n)
        events = [dict(actions=[dict(added=[(0, 1), (1, 2)])]), tiger.decision()]
        pool = [(0, 1), (1, 2), (2, 3)]
        if n == 5:
            pool.append((3, 4))
        # The first two links are already present. Joining node 3 to the triple gives six pairs.
        for order in permutations(pool):
            for method in ('joint', 'greedy', 'ranked'):
                plan = tiger.optimize(graph, 'add_edge', 1, method=method, spend='exact', maximize='reachable_pairs',
                                      timeline=events, candidates=iter(order), max_evaluations=n - 3)
                assert plan['feasible'] and plan['after'] == 6
                assert plan['metadata']['candidates'] == n - 3
                if method == 'joint':
                    assert plan['metadata']['optimal']
        with np.testing.assert_raises_regex(ValueError, 'max_evaluations'):
            tiger.optimize(graph, 'add_edge', 1, maximize='reachable_pairs', timeline=events,
                           candidates=pool + [(0, 3)], max_evaluations=n - 3)

    graph = nx.path_graph(4)
    for action, prior, candidates in [('protect_edge', dict(remove_edges=[(0, 1)]), [(0, 1), (1, 2)]),
                                      ('remove_node', dict(remove_nodes=[0]), [0, 2])]:
        plan = tiger.optimize(graph, action, 1, maximize='reachable_pairs', timeline=[prior, tiger.decision()],
                              candidates=candidates, spend='exact', max_evaluations=1)
        assert plan['feasible'] and plan['spent'] == 1


def test_protected_candidates():
    graph = nx.path_graph(4)
    for name, assets in [('node', [0, 1]), ('edge', [(0, 1), (1, 2)])]:
        event = {'actions': [{'protected_' + name + 's': assets[:1]}]}
        for action in ('protect_', 'remove_'):
            plan = tiger.optimize(graph, action + name, 1, maximize='reachable_pairs', candidates=iter(assets),
                                  timeline=[event, tiger.decision()], spend='exact', max_evaluations=1)
            assert plan['feasible'] and plan['metadata']['candidates'] == 1


def test_native_search_limits():
    for graph in (nx.path_graph(5), nx.path_graph(5).to_directed()):
        for method in ('joint', 'greedy', 'ranked'):
            for action in ('add_edge', 'remove_node', 'remove_edge', 'protect_node', 'protect_edge', 'rewire_edge'):
                mode = 'replacement' if action == 'rewire_edge' else None
                options = dict(method=method, maximize='reachable_pairs', mode=mode, spend='exact', seed=47)
                expected = tiger.optimize(graph, action, 1, max_evaluations=255, **options)
                with np.errstate(over='raise'):
                    plan = tiger.optimize(graph, action, np.uint8(1), max_evaluations=np.uint8(255), **options)
                assert plan['feasible'] and plan['actions'] == expected['actions']
                assert plan['after'] == expected['after']


def test_capacity_floor():
    for graph in (nx.Graph(), nx.DiGraph()):
        for dtype, total in [(float, 10000), (np.float16, 10000), (np.float32, 100000000)]:
            graph.add_edge(0, 1, seats=total - 1)
            graph.add_edge(1, 2, seats=1)
            for bound in (dtype(1), dtype(.5)):
                plan = tiger.optimize(graph, 'remove_edge', 1, minimize='reachable_pairs', method='joint',
                                      spend='exact', edge_fields={'capacity': 'seats'},
                                      floors={'available_capacity_fraction': bound})
                assert plan['feasible'] is (float(bound) < 1)
                if plan['feasible']:
                    score = tiger.evaluate(graph, plan, metrics='available_capacity_fraction')
                    assert score.scores['available_capacity_fraction'] >= float(bound)


def test_route_failure_counts():
    graph = nx.path_graph(256)
    # Even the intact path exceeds one hop. No enumeration beyond the first check is necessary.
    for dtype in (int, np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64):
        settings = dict(hops=dtype(1), failures=dtype(127 if dtype is np.int8 else 255), limit=np.int16(256))
        with np.errstate(over='raise'):
            assert fault_tolerant_routes(graph, **settings) == 0
            assert tiger.measure(graph, 'fault_tolerant_routes', **settings) == 0
            result = tiger.evaluate(graph, metrics={'fault_tolerant_routes': settings})
            assert result.scores['fault_tolerant_routes'] == 0


def test_spectral_inputs():
    graph = nx.path_graph(25)
    for count in (np.uint8, np.int8, np.uint32):
        with np.errstate(over='raise'):
            bounds = resistance_bounds(graph, count(2))
        assert np.allclose(bounds, resistance_bounds(graph, 2))
    nodes = [np.uint8(i) for i in range(5)]
    graph = nx.path_graph(nodes)
    for name, key, number in [('eigenvector', 'nstart', np.uint8(100)), ('katz', 'beta', np.float16(1))]:
        inputs = dict.fromkeys(nodes, number)
        options = {key: inputs}
        expected = tiger.measure(graph, name, **{key: dict.fromkeys(nodes, float(number))})
        with np.errstate(over='raise'):
            actual = tiger.measure(graph, name, **options)
            assert all(isinstance(v, np.uint8) and np.isclose(actual[v], expected[v]) for v in actual)
            assert np.isclose(vertex_score(graph, nodes[1], name, **options), expected[nodes[1]])
            result = tiger.evaluate(graph, metrics={name: dict(options, node=nodes[1])})
            assert np.isclose(result.scores[name], expected[nodes[1]])
        assert all(value is number for value in inputs.values())


def test_threshold_inputs():
    graph = nx.path_graph(3)
    for dtype in (float, np.float16, np.float32, np.float64):
        rule = dict(target=2, providers={0: .9999, 1: .1}, minimum=dtype(1))
        events = [tiger.start('coupled', dependencies=[rule]), dict(remove_nodes=[1]), tiger.advance(1)]
        assert set(tiger.evaluate(graph, timeline=events, trace='graph').graph()) == {0}


def test_rewiring_after_empty_event():
    graph = nx.path_graph(4)
    for mode in ('replacement', 'fixed_endpoint', 'degree_preserving'):
        options = dict(mode=mode, spend='exact', maximize='operating_edge_fraction', seed=2,
                       budget_unit='swaps' if mode == 'degree_preserving' else 'replacements')
        events = [tiger.decision()]
        expected = tiger.optimize(graph, 'rewire_edge', 2, timeline=events, **options)
        for prefix in (dict(remove_nodes=[]), dict(actions=[])):
            actual = tiger.optimize(graph, 'rewire_edge', 2, timeline=[prefix] + events, **options)
            assert actual['feasible'] and actual['actions'] == expected['actions']
            assert actual['after'] == expected['after'] == tiger.evaluate(graph, actual).scores['operating_edge_fraction']


def test_policy_replay():
    graph = nx.path_graph(5)
    for method in ('greedy', 'joint'):
        for count in (1, 2):
            plan = tiger.optimize(graph, 'remove_edge', 2, minimize='reachable_pairs', method=method, spend='exact',
                                  candidates=[(1, 2), (3, 4)][:count])

            def replay(response):
                events = [dict(observe=lambda g: g), dict(policy=lambda obs: response, budget=2)]
                return tiger.evaluate(graph, timeline=events, metrics='reachable_pairs')

            if count == 1:
                assert plan['feasible'] is not True
                with np.testing.assert_raises_regex(ValueError, 'feasible plan'):
                    replay(plan)
            else:
                assert replay(plan).scores == tiger.evaluate(graph, plan).scores
            # Extracting the edits explicitly is still allowed.
            assert replay(plan['actions']).scores == replay(dict(actions=plan['actions'])).scores


def test_policy_parameter_locations():
    graph = nx.cycle_graph(5).to_directed()
    fields = {'capacity': 'seats'}
    nx.set_edge_attributes(graph, 2, 'seats')
    for discover in (tiger.get_attacks, tiger.get_defenses):
        for info in discover(graph, edge_fields=fields, details=True).values():
            assert set(info['parameter_locations']) == set(info['parameters'])
    attacks = tiger.get_attacks(graph, details=True)
    assert attacks['degree']['parameter_locations']['budget_rule'] == ('attack',)
    assert set(attacks['betweenness']['parameter_locations']['attack_samples']) == {'attack', 'simulate'}
    defenses = tiger.get_defenses(graph, details=True, edge_fields=fields)
    locations = defenses['add_edge_random']['parameter_locations']
    assert set(locations['edge_attributes']) == {'evaluate', 'optimize', 'simulate'}
    options = dict(edge_fields=fields, edge_attributes={'seats': 2}, seed=4)
    result = tiger.evaluate(graph, timeline=[tiger.defend('add_edge_random')], trace='graph', **options)
    assert result.graph().size() == graph.size() + 1
    assert tiger.simulate(graph, 'defense', defense='add_edge_random', defense_budget=1,
                          steps=1, trials=1, **options)['applied_budget'] == 1


def test_shared_trip_inputs():
    graph = nx.path_graph(3)
    metrics = ['requested', 'delivered', 'delivery_fraction', 'lost_demand', 'reachable_demand']
    expected = dict(requested=8, delivered=3, delivery_fraction=3 / 8, lost_demand=5, reachable_demand=8)
    nx.set_edge_attributes(graph, 3, 'seats')
    fields = {'capacity': 'seats'}
    for name in metrics:
        for order in (metrics, metrics[::-1]):
            inputs = {name: dict(trips=iter([(0, 2, 8)]))}
            assert tiger.evaluate(graph, metrics=order, measure_options=inputs, edge_fields=fields).scores == expected
        plan = tiger.optimize(graph, 'protect_node', 1, method='joint', maximize='delivery_fraction',
                              floors={'delivered': 2}, scenarios=[dict(remove_nodes=[1])], edge_fields=fields,
                              measure_options={name: dict(trips=[(0, 2, 8)])})
        assert plan['feasible'] and plan['after'] == 3 / 8
        assert tiger.evaluate(graph, plan, metrics=metrics).scores == expected
    labeled = dict(rate=dict(measure='delivery_fraction', trips=[(0, 2, 8)]),
                   lost=dict(measure='lost_demand'), delivered={})
    assert tiger.evaluate(graph, metrics=labeled, edge_fields=fields).scores == dict(rate=3 / 8, lost=5, delivered=3)
    settings = dict(delivery_fraction=dict(trips=[(0, 2, 8)]), lost_demand=dict(trips=[(0, 2, 8)]), requested={})
    assert tiger.evaluate(graph, metrics=settings, edge_fields=fields).scores['requested'] == 8
    settings['lost_demand'] = dict(trips=[(0, 2, 9)])
    with np.testing.assert_raises_regex(ValueError, 'multiple demand'):
        tiger.evaluate(graph, metrics=settings, edge_fields=fields)
    override = dict(delivered=dict(trips=[(0, 2, 8)]), requested=dict(trips=[(0, 2, 4)]), lost_demand={})
    assert tiger.evaluate(graph, metrics=override, edge_fields=fields).scores == dict(delivered=3, requested=4,
                                                                                     lost_demand=5)


def test_scalar_boundaries():
    from graph_tiger._validation import native_number

    graph = nx.path_graph(5)
    data = np.array([1, 2], dtype=np.uint8)
    assert native_number(data) is data
    assert native_number(np.longdouble('1.000000000000000001')) == np.longdouble('1.000000000000000001')
    for scalar in (np.int64, np.uint64):
        value = scalar(np.iinfo(scalar).max)
        assert type(native_number(value)) is int and native_number(value) == int(value)
    for scalar in (np.float16, np.float32, np.float64):
        assert type(native_number(scalar(.5))) is float
    for invalid in (True, np.bool_(True), np.inf, np.nan):
        with np.testing.assert_raises(ValueError):
            tiger.optimize(graph, 'add_edge', 1, maximize='reachable_pairs', max_evaluations=invalid)
        with np.testing.assert_raises(ValueError):
            tiger.optimize(graph, 'add_edge', 1, method='joint', maximize='reachable_pairs',
                           floors={'reachable_pairs': invalid})
    for dtype in (int, np.uint8, np.int16, np.int64):
        settings = dict(trials=dtype(2), steps=dtype(2), seed=dtype(7), n_jobs=dtype(1))
        attack = tiger.simulate(graph, 'attack', attack='degree', **settings)
        assert attack['applied_budget'] == 2
        events = [tiger.attack('degree', budget=dtype(2))]
        assert tiger.evaluate(graph, timeline=events).scores == attack.scores


def main():
    test_candidate_limits()
    test_protected_candidates()
    test_native_search_limits()
    test_capacity_floor()
    test_route_failure_counts()
    test_spectral_inputs()
    test_threshold_inputs()
    test_rewiring_after_empty_event()
    test_policy_replay()
    test_policy_parameter_locations()
    test_shared_trip_inputs()
    test_scalar_boundaries()


if __name__ == '__main__':
    main()
