"""Equivalent input representations must give the same measurements, decisions and replays."""

import json
import math

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.service import delivery
from graph_tiger.simulations import Simulation
from graph_tiger.structure import specified_pair_reachability


def test_demand_precision():
    name = 'specified_pair_reachability'
    for graph in (nx.path_graph(4), nx.path_graph(4, create_using=nx.DiGraph)):
        for dtype in (int, np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64,
                      float, np.float16, np.float32, np.float64):
            if np.issubdtype(dtype, np.integer):
                amount = np.iinfo(dtype).max // 2
            else:
                amount = 40000
            pairs = [(0, v, dtype(amount)) for v in (1, 2, 3)]
            metric = {name: dict(pairs=pairs)}
            with np.errstate(over='raise', invalid='raise'):
                for size in (4, 3, 2, 1):
                    current = graph.subgraph(range(size))
                    expected = (size - 1) / 3
                    assert specified_pair_reachability(current, pairs) == expected
                    assert tiger.measure(current, metric) == expected
                    report = tiger.evaluate(graph, metrics=metric, scenarios=dict(remove_nodes=list(range(size, 4))))
                    assert report.scores[name] == expected
                assert tiger.simulate(graph, 'attack', attack_budget=0, metric=metric, trials=1).scores[name] == 1
                for method in ('joint', 'ranked', 'greedy'):
                    plan = tiger.optimize(graph, 'remove_edge', 1, maximize=metric, method=method)
                    assert plan['before'] == plan['after'] == 1 and not plan['actions']
    for amount in (True, np.bool_(True), -1, math.inf, math.nan):
        with np.testing.assert_raises(ValueError):
            tiger.measure(graph, name, pairs=[(0, 1, amount)])


def test_sampled_cascade_replay():
    for graph in (nx.path_graph(8), nx.cycle_graph(8)):
        prepared = Simulation.prepare_graph(graph)
        for model in ('motter_lai', 'crucitti', 'legacy_redistribution'):
            for samples in (2, 4):
                options = dict(attack='degree', attack_budget=1, steps=4, c=samples)
                runs = tiger.simulate(graph, model, trials=3, keep_trials=True, seed=2, **options)
                parallel = tiger.simulate(prepared, model, trials=3, keep_trials=True, seed=2, n_jobs=2, **options)
                assert runs == parallel
                for i in range(3):
                    run = runs.trial(i)
                    # A different experiment may already have populated the prepared load cache.
                    for current, seed in ((graph, run.seed), (prepared, run['seed'])):
                        replay = tiger.simulate(current, model, trial_seed=seed, **options)
                        assert replay.history() == run.history()
                    saved = json.loads(json.dumps(run))
                    replay = tiger.simulate(graph, model, trial_seed=saved['seed'], load_seed=saved['load_seed'],
                                            **options)
                    assert replay.history() == run.history()
                    assert run['load_seed'] == runs.trial(0)['load_seed']
    for other in ('SIR', 'motter_lai'):
        assert tiger.simulate(graph, other, trial_seed=run.seed, steps=4) == tiger.simulate(
            graph, other, trial_seed=int(run.seed), steps=4)
    with np.testing.assert_raises(ValueError):
        tiger.simulate(graph, 'motter_lai', load_seed=5)


def test_stable_plan_inputs():
    graph = nx.path_graph(4)
    for container in (list, tuple, iter, np.asarray, lambda g: g.nodes, lambda g: g.graph.keys()):
        data = nx.Graph()
        data.add_node(1)
        data.graph[1] = 1
        outages = container(data)
        plan = tiger.optimize(graph, 'protect_node', 1, maximize='reachable_pairs', scenarios=dict(remove_nodes=outages))
        if isinstance(outages, (np.ndarray, list)):
            outages[0] = 2
        data.clear()
        data.add_node(2)
        data.graph[2] = 1
        assert tiger.evaluate(graph, plan).scores['reachable_pairs'] == plan['after'] == 6
    trips = np.array([[0, 3, 3], [0, 1, 1]])
    plan = tiger.optimize(graph, 'protect_node', 1, maximize={'delivered': dict(trips=trips[:1])},
                          scenarios=dict(remove_nodes=[1]))
    trips[0, 2] = 19
    assert tiger.evaluate(graph, plan).scores['delivered'] == plan['after'] == 3


def test_surviving_centrality_inputs():
    for graph in (nx.path_graph(5), nx.cycle_graph(5).to_directed()):
        original = dict.fromkeys(graph, 1.)
        for name, key in [('katz', 'beta'), ('katz', 'nstart'), ('eigenvector', 'nstart')]:
            method = nx.katz_centrality if name == 'katz' else nx.eigenvector_centrality
            metric = {name: {'node': 2, key: original}}
            scores = []
            for removed in (0, 4):
                current = graph.copy()
                current.remove_node(removed)
                expected = method(current, **{key: dict.fromkeys(current, 1.)})[2]
                scores.append(expected)
                report = tiger.evaluate(graph, metrics=metric, scenarios=dict(remove_nodes=[removed]), trace='metrics')
                assert np.isclose(report.scores[name], expected)
            sim = tiger.simulate(graph, 'attack', attack='degree', metric=metric, attack_budget=1,
                                 seed=17, trials=1)
            current = graph.copy()
            current.remove_node(max(graph, key=graph.degree))
            expected = method(current, **{key: dict.fromkeys(current, 1.)})[2]
            assert np.isclose(sim.history()[-1], expected)
            plan = tiger.optimize(graph, 'remove_node', 1, method='joint', candidates=[0, 4], spend='exact',
                                  maximize=metric)
            assert np.isclose(plan['after'], max(scores))
            assert tiger.evaluate(graph, plan).scores[name] == plan['after']
            assert original == dict.fromkeys(graph, 1.)


def test_temporary_loss_of_support():
    graph = nx.cycle_graph(4, create_using=nx.DiGraph)
    graph.add_edge(0, 2)
    metric = {'eigenvector': dict(node=2)}
    events = [dict(remove_edges=[(0, 1)]), dict(actions=[dict(repaired=[(0, 1)])])]
    expected = tiger.evaluate(graph, metrics=metric, timeline=events).scores
    for trace in ('metrics', 'both'):
        run = tiger.evaluate(graph, metrics=metric, timeline=events, trace=trace)
        assert run.history()[0]['scores']['eigenvector'] is None and run.scores == expected
    for method in ('greedy', 'joint', 'ranked'):
        plan = tiger.optimize(graph, 'remove_edge', 1, maximize=metric, spend='exact', method=method,
                              candidates=[(0, 1), (0, 2)])
        assert plan['actions'][0]['removed'] == [(0, 2)] and np.isclose(plan['after'], .5)
        assert plan['metadata']['skipped'] == 1 and not plan['metadata']['optimal']
    with np.testing.assert_raises(ValueError):
        tiger.evaluate(graph, metrics=metric, timeline=events, trace='metrics', disconnected='raise',
                       connectivity_kind='strong')
    graph.remove_edge(0, 1)
    with np.testing.assert_raises(ValueError):
        tiger.evaluate(graph, metrics=metric)


def test_integer_service():
    for graph in (nx.path_graph(2), nx.path_graph(2, create_using=nx.DiGraph)):
        for amount in (10, 2**53, 10**18):
            nx.set_edge_attributes(graph, amount, 'capacity')
            for parts in ([amount + 1], [amount, 1], [1, amount]):
                trips = [(0, 1, x) for x in parts]
                score = delivery(graph, trips)
                assert score['lost_demand'] == 1 and score['delivered'] == amount
                report = tiger.evaluate(graph, metrics=['lost_demand', 'delivered'],
                                        measure_options={'requested': dict(trips=trips)})
                assert report.scores == dict(lost_demand=1, delivered=amount)


def test_integer_weighted_means():
    graph = nx.path_graph(5)
    cases = [dict(weight=1, remove_nodes=[4]), dict(weight=2)]
    for base in (1, 10**12, 10**18):
        metric = {'delivered': dict(trips=[(0, 1, base), (0, 4, 3)], routes=[[[0, 1]], [[0, 4]]])}
        for order in (cases, cases[::-1]):
            plan = tiger.optimize(graph, 'add_edge', 1, maximize=metric, candidates=[(0, 4)], scenarios=order,
                                  method='joint')
            assert plan['after'] == base + 2 and plan['spent'] == 1 and plan['metadata']['optimal']
            assert tiger.evaluate(graph, plan).scores['delivered'] == base + 2


def test_shared_array_inputs():
    graph = nx.path_graph(3)
    trips = [(0, 2, 3), (0, 1, 5)]
    for make in (list, tuple, iter, np.array):
        inputs = {'requested': dict(trips=make(trips)), 'delivery_fraction': dict(trips=np.array(trips))}
        scores = tiger.evaluate(graph, metrics=['delivered', 'lost_demand'], measure_options=inputs).scores
        assert scores == dict(delivered=8, lost_demand=0)
        inputs['requested'] = dict(trips=make(trips[::-1]))
        with np.testing.assert_raises_regex(ValueError, 'multiple demand'):
            tiger.evaluate(graph, metrics='delivered', measure_options=inputs)


def test_exact_betweenness_options():
    graph = nx.path_graph(5)
    for name, options in [('betweenness', dict(node=1)), ('edge_betweenness', dict(edge=(1, 2))),
                          ('average_vertex_betweenness', {}), ('average_edge_betweenness', {})]:
        expected = tiger.measure(graph, name, **options)
        for k in (math.inf, np.float32(np.inf), len(graph)):
            metric = {name: dict(options, k=k)}
            assert tiger.measure(graph, metric) == expected
            assert tiger.evaluate(graph, metrics=metric).scores[name] == expected
            sim = tiger.simulate(graph, 'attack', metric=metric, attack_budget=0, trials=1)
            assert sim.scores[name] == expected
            assert tiger.optimize(graph, 'protect_node', 1, maximize=metric)['before'] == expected
    with np.testing.assert_raises((ValueError, TypeError)):
        tiger.evaluate(graph, metrics={'alternative_betweenness': dict(node=1, k=math.inf)})


def test_prepared_lookup():
    for graph in (nx.Graph(), nx.path_graph(4), nx.cycle_graph(4).to_directed()):
        nx.set_edge_attributes(graph, .5, 'p')
        prepared = Simulation.prepare_graph(graph)
        for timeline in (True, False):
            for fields in ({}, {'probability': 'p'}):
                options = dict(details=True, timeline=timeline, edge_fields=fields)
                assert tiger.get_simulations(prepared, **options) == tiger.get_simulations(graph, **options)
        graph.clear()
        assert tiger.get_simulations(prepared) == tiger.get_simulations(prepared.graph)


def test_trace_flags():
    graph = nx.path_graph(4)
    for trace in (True, False):
        expected = tiger.evaluate(graph, seed=4, trace=trace)
        assert tiger.evaluate(graph, seed=4, trace=np.bool_(trace)) == expected
    for trace in (1, 0, np.int64(1), 'true'):
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, trace=trace)


def test_capacity_representations():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 3, 'capacity')
    for make in (list, tuple, np.asarray):
        trips = [(0, 2, 4), (0, 1, 1), (2, 0, .5)]
        result = delivery(graph, trips, blocked_nodes=make([7, 8]), blocked_edges=make([(2, 1)]))
        assert result['delivered'] == 1 and result['lost_demand'] == 4.5
        mixed = delivery(graph, [(0, 1, 4), (1, 8, .5)])
        assert mixed['delivered'] == 3 and mixed['lost_demand'] == 1.5
        settings = dict(trips=[(0, 2, 4)], routes=make([[[0, 1, 2]]]))
        inputs = dict(delivery_fraction=settings, lost_demand=dict(settings, routes=[[[0, 1, 2]]]))
        assert tiger.evaluate(graph, metrics='delivered', measure_options=inputs).scores['delivered'] == 3


def test_scenario_scale():
    graph = nx.path_graph(5)
    base = 10**18
    metric = {'delivered': dict(trips=[(0, 1, base), (0, 4, 3)], routes=[[[0, 1]], [[0, 4]]])}
    for one in (1, 1., np.uint8(1), np.float32(.5), .125, 1e200):
        cases = [dict(weight=one, remove_nodes=[4]), dict(weight=2 * one)]
        plan = tiger.optimize(graph, 'add_edge', 1, maximize=metric, candidates=[(0, 4)], scenarios=cases,
                              method='joint')
        assert plan['after'] == base + 2 and plan['spent'] == 1


def test_mutable_action_sequences():
    graph = nx.path_graph(5)
    for make in (list, tuple, iter, np.array):
        timeline = [dict(actions=[dict(protected_nodes=make([1, 3]))]), dict(remove_nodes=make([1, 2, 3]))]
        assert tiger.evaluate(graph, timeline=timeline, metrics='reachable_pairs').scores['reachable_pairs'] == 2
        move = dict(removed=make([(1, 2)]), added=make([(0, 3)]))
        plan = tiger.optimize(graph, 'rewire_edge', 1, mode='replacement', candidates=[move],
                              maximize='reachable_pairs', spend='exact')
        assert plan['feasible'] and plan['after'] == 10
        if isinstance(move['removed'], np.ndarray):
            move['removed'][0, 0] = 4
        assert tiger.evaluate(graph, plan).scores['reachable_pairs'] == 10


def test_custom_cascade_load():
    from graph_tiger.cascading import Cascading

    class CustomLoad(Cascading):
        def get_load(self, graph, edge_fields=None):
            return dict.fromkeys(graph, 1)

    graph = nx.path_graph(5)
    for samples in (None, 2):
        model = CustomLoad(graph, c=samples, attack_budget=1)
        assert model.capacity_og == dict.fromkeys(graph, 1)


def test_model_representations():
    for graph in (nx.cycle_graph(8), nx.cycle_graph(8).to_directed()):
        prepared = Simulation.prepare_graph(graph)
        options = {
            'independent_cascade': dict(seeds=[0], probability=.5),
            'competitive_cascade': dict(message_seeds={'a': [0], 'b': [5]}, tracked_state='a'),
            'linear_threshold': dict(seeds=[0, 2], threshold=.5),
            'voter': dict(initial_state={v: v % 2 for v in graph}),
            'defense': dict(attack='random_node', attack_budget=1, defense='add_edge_random', defense_budget=2),
        }
        for model in tiger.get_simulations(graph):
            settings = options.get(model, {})
            if model in ('motter_lai', 'crucitti', 'legacy_redistribution', 'local_load_sharing'):
                settings = dict(attack='degree', attack_budget=1)
            expected = tiger.simulate(graph, model, steps=3, trials=2, seed=6, keep_trials=True, **settings)
            actual = tiger.simulate(prepared, model, steps=np.int32(3), trials=np.int8(2), seed=np.uint32(6),
                                    keep_trials=np.bool_(True), **settings)
            assert actual == expected, model
            for trial in expected['trials']:
                replay = tiger.simulate(prepared, model, steps=3, trial_seed=trial['seed'], **settings)
                assert replay.history() == trial['curve'], model


def test_label_and_weight_representations():
    for graph in (nx.path_graph(5), nx.cycle_graph(5, create_using=nx.DiGraph)):
        for label in (int, str, lambda i: ('node', i)):
            current = nx.relabel_nodes(graph, {node: label(node) for node in graph})
            for dtype in (int, np.uint8, np.float16):
                nx.set_edge_attributes(current, dtype(100), 'length')
                fields = dict(distance='length')
                assert tiger.measure(current, 'diameter', edge_fields=fields) == 400
                metric = {'betweenness': dict(node=label(2), k=math.inf)}
                expected = nx.betweenness_centrality(graph)[2]
                direct = tiger.measure(current, metric, edge_fields=fields)
                report = tiger.evaluate(current, metrics=metric, edge_fields=fields)
                sim = tiger.simulate(current, 'attack', metric=metric, edge_fields=fields, attack_budget=0, trials=1)
                plan = tiger.optimize(current, 'protect_node', 1, maximize=metric, edge_fields=fields)
                for actual in (direct, report.scores['betweenness'], sim.scores['betweenness'], plan['before']):
                    assert np.isclose(actual, expected)


def test_explicit_measure_defaults():
    from graph_tiger.measures import run_measure

    graph = nx.path_graph(4)
    for settings in (dict(k=math.inf), dict(distance_block_size=1024), dict(weight_bound=None), dict(normalized=None)):
        metric = {'reachable_pairs': settings}
        # The original positional API permits callers to forward its own defaults.
        assert run_measure(graph, 'reachable_pairs', **settings) == tiger.measure(graph, 'reachable_pairs') == 6
        for call in (lambda: tiger.measure(graph, 'reachable_pairs', **settings),
                     lambda: tiger.measure(graph, metric),
                     lambda: tiger.evaluate(graph, metrics=metric),
                     lambda: tiger.simulate(graph, 'attack', metric=metric, attack_budget=0, trials=1),
                     lambda: tiger.optimize(graph, 'protect_node', 1, maximize=metric)):
            with np.testing.assert_raises((TypeError, ValueError)):
                call()


def test_unrepresentable_demand():
    for graph in (nx.path_graph(3), nx.path_graph(3, create_using=nx.DiGraph)):
        for make in (list, iter, np.asarray):
            pairs = make([(0, 1, 1e308), (0, 2, 1e308)])
            with np.testing.assert_raises_regex(ValueError, 'rescale demand'):
                tiger.measure(graph, 'specified_pair_reachability', pairs=pairs)


def main():
    test_explicit_measure_defaults()
    test_unrepresentable_demand()
    test_custom_cascade_load()
    test_model_representations()
    test_label_and_weight_representations()
    test_capacity_representations()
    test_scenario_scale()
    test_mutable_action_sequences()
    test_demand_precision()
    test_sampled_cascade_replay()
    test_stable_plan_inputs()
    test_surviving_centrality_inputs()
    test_temporary_loss_of_support()
    test_integer_service()
    test_integer_weighted_means()
    test_shared_array_inputs()
    test_exact_betweenness_options()
    test_prepared_lookup()
    test_trace_flags()


if __name__ == '__main__':
    main()
