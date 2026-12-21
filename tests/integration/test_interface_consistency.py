"""Check that graph representation, execution and replay agree across the public interfaces."""

from itertools import permutations

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.service import alternative_paths, delivery, pair_service


def test_route_ties():
    nodes = [0, 'a', (2,), 3]
    edges = [(0, 'a'), (0, (2,)), ('a', 3), ((2,), 3)]
    trips = [(0, 3, 10)]
    for cls in (nx.Graph, nx.DiGraph):
        for order in permutations(edges):
            graph = cls()
            graph.add_nodes_from(nodes)
            for u, v in order:
                graph.add_edge(u, v, cap=1 if u == 'a' else 10, length=1)
            for fields in [dict(capacity='cap'), dict(capacity='cap', distance='length')]:
                options = dict(trips=trips, edge_fields=fields)
                assert delivery(graph, **options)['paths'] == [[0, 'a', 3]]
                assert alternative_paths(graph, 0, 3, 1, fields) == [[0, 'a', 3]]
                assert delivery(graph, routes=[[[0, (2,), 3]]], **options)['delivered'] == 10
                metrics = dict(delivered=dict(trips=trips), lost_demand={}, delivery_fraction={},
                               via=dict(measure='alternative_betweenness', node='a', k=1))
                scores = tiger.evaluate(graph, metrics=metrics, edge_fields=fields).scores
                assert scores['delivered'] == 1 and scores['lost_demand'] == 9 and scores['delivery_fraction'] == .1
                for name in ('delivered', 'lost_demand', 'delivery_fraction'):
                    assert tiger.measure(graph, name, **options) == scores[name]
                assert tiger.measure(graph, {'via': metrics['via']}, edge_fields=fields) == scores['via']
                assert list(graph) == nodes

        for kind in (int, np.int32, np.float64):
            nx.set_edge_attributes(graph, {e: kind(graph.edges[e]['cap']) for e in edges}, 'cap')
            score = tiger.measure(graph, 'delivered', **options)
            assert score == tiger.measure(graph.copy(), 'delivered', **options) == 1
            metric = dict(delivered=dict(trips=trips))
            for method in ('greedy', 'ranked', 'joint'):
                plan = tiger.optimize(graph, 'remove_edge', 1, maximize=metric, edge_fields=fields, method=method)
                assert plan['before'] == score
                assert plan['after'] == tiger.evaluate(graph, plan).scores['delivered'] == 10
            sim = tiger.simulate(graph, 'attack', metric=metric, edge_fields=fields, trials=1, attack_budget=0)
            assert sim.scores['delivered'] == score
            assert type(graph[0]['a']['cap']) is kind


def test_evaluation_trial_replay():
    graph = nx.cycle_graph(9)
    events = [tiger.decision(), tiger.attack('random_edge'), tiger.start('SIS', infected=[0], transmission=.6),
              tiger.advance(4)]
    metrics = {'infected_count': {}, 'betweenness': dict(node=2, k=3)}
    options = dict(timeline=events, metrics=metrics, trace='metrics')
    report = tiger.evaluate(graph, seed=8, trials=4, **options)
    assert report == tiger.evaluate(graph, seed=8, trials=4, n_jobs=2, **options)
    for i in range(4):
        run = report.trial(i)
        assert tiger.evaluate(graph, trial_seed=run.seed, **options).trial() == dict(run, weight=1)
    plan = tiger.optimize(graph, 'protect_node', 1, minimize='infected_count', timeline=events, trials=3, seed=5)
    run = tiger.evaluate(graph, plan, trace=True).trial(2)
    assert tiger.evaluate(graph, plan, trace=True, trial_seed=run.seed).trial() == dict(run, weight=1)
    assert tiger.evaluate(graph, trial_seed=0, **options).trial().seed == 0
    for invalid in [dict(seed=0), dict(trials=True), dict(trials=2), dict(scenarios=[{}, {}])]:
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, trial_seed=0, **invalid)
    for bad in (True, 1.5, -1, 2**32):
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, trial_seed=bad)


def test_process_metric():
    graph = nx.cycle_graph(6)
    settings = dict(competitive_cascade=dict(message_seeds={1: [0], 2: [1]}),
                    linear_threshold=dict(threshold=.4), voter=dict(initial_state={n: n % 2 for n in graph}))
    for g in (graph, graph.to_directed()):
        standalone = tiger.get_simulations(g, details=True)
        for model, info in tiger.get_simulations(g, timeline=True, details=True).items():
            if model == 'coupled':
                continue
            name = info['default_output']
            events = [tiger.start(model, **settings.get(model, {})), tiger.advance(2)]
            options = dict(timeline=events, seed=5, trace='metrics')
            result = tiger.evaluate(g, metrics='process', **options)
            assert result == tiger.evaluate(g, metrics=name, **options)
            replay = tiger.evaluate(g, timeline=events, metrics='process', trace='metrics',
                                    trial_seed=result.trial().seed)
            assert result == replay
            # A timeline seed starts a model, which then draws its own simulation seed.
            direct = settings.get(model, {}).copy()
            if 'attack_budget' in standalone[model]:
                direct.update(attack=None, attack_budget=0)
            sim = tiger.simulate(g, model, trials=1, seed=result.trial().seed, steps=2, **direct)
            assert result.scores == sim.scores
            default = 'reached' if g.is_directed() and model == 'lateral_movement' else 'largest_connected_component'
            assert list(tiger.evaluate(g, **options).scores) == [default]
    cases = [dict(timeline=[tiger.start(model)]) for model in ('SIS', 'SIR')]
    for scenarios in ([{}], cases, [dict(timeline=[tiger.start('coupled')])]):
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, metrics='process', scenarios=scenarios)
    events = [tiger.decision(), tiger.start('SIS', infected=[0]), tiger.advance(2)]
    result = tiger.evaluate(graph, timeline=events, metrics=['process', 'reachable_pairs'], seed=2)
    assert set(result.scores) == {'infected_count', 'reachable_pairs'}
    metrics = {'process': {}, 'reachable_pairs': {}}
    assert result == tiger.evaluate(graph, timeline=events, metrics=metrics, seed=2)
    assert metrics == {'process': {}, 'reachable_pairs': {}}
    for objective in ('process', {'process': {}}):
        plan = tiger.optimize(graph, 'protect_node', 1, minimize=objective, timeline=events, seed=2)
        assert plan['metadata']['objective'] == 'infected_count'
        assert tiger.evaluate(graph, plan).scores == {'infected_count': plan['after']}
    for objective in ('process', 'reachable_pairs'):
        plan = tiger.optimize(graph, 'protect_node', 1, maximize=objective, method='joint',
                              floors={'process': 0}, timeline=events, seed=2)
        assert plan['metadata']['floors'] == {'infected_count': 0}
        assert list(tiger.evaluate(graph, plan).scores.values()) == [plan['after']]
    with np.testing.assert_raises(ValueError):
        tiger.optimize(graph, 'protect_node', 1, maximize='process', method='joint',
                       floors={'process': 0, 'infected_count': 1}, timeline=events)
    cases = [dict(timeline=events, weight=w) for w in (1, 3)]
    batch = tiger.evaluate(graph, scenarios=cases, metrics='process', trials=2, seed=4)
    run = batch.trial(1, case=1)
    replay = tiger.evaluate(graph, scenarios=cases[1], metrics='process', trial_seed=run.seed)
    assert replay.trial() == dict(run, weight=3)
    assert tiger.evaluate(graph, metrics={'process': dict(measure='reachable_pairs')}).scores == {'process': 15}
    assert tiger.evaluate(graph, metrics='process', reducers={'process': len}).scores == {'process': 1}


def test_discovered_capabilities():
    for graph in (nx.empty_graph(3), nx.DiGraph([(0, 1)])):
        assert not {'average_distance', 'diameter'}.intersection(tiger.get_measures(graph))
        assert 'average_inverse_distance' in tiger.get_measures(graph)
        edge = tiger.get_measures(graph, target='edge', details=True)['alternative_betweenness']
        assert edge['target'] == 'edge' and edge['targets'] == ('node', 'edge')
        for name, info in tiger.get_simulations(graph, timeline=True, details=True).items():
            assert 'attack_budget' not in info
        assert tiger.get_simulations(graph, details=True)['motter_lai']['attack_budget'] == len(graph)
    assert 'diameter' in tiger.get_measures(nx.cycle_graph(4, create_using=nx.DiGraph))
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 1, 'w')
    for getter in (tiger.get_attacks, tiger.get_defenses):
        info = getter(graph, edge_fields={'strength': 'w'}, details=True)
        assert info['degree']['required'] == () and info['degree']['targets'] == ('node',)
    assert info['add_edge_degree']['required'] == ('edge_attributes',)
    assert all(not item['required'] for item in tiger.get_datasets(details=True).values())
    for timeline in (False, True):
        info = tiger.get_simulations(nx.empty_graph(1), timeline=timeline, details=True)
        assert info['lateral_movement']['required'] == ('source',)


def test_consistent_numeric_inputs():
    graph = nx.path_graph(3)
    for flag in (True, False, np.bool_(False)):
        nx.set_edge_attributes(graph, flag, 'capacity')
        for fields in (None, {'capacity': 'capacity'}):
            with np.testing.assert_raises(ValueError):
                tiger.measure(graph, 'delivered', trips=[(0, 2, 5)], edge_fields=fields)
        with np.testing.assert_raises(ValueError):
            alternative_paths(graph, 0, 2, count=flag)
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, scenarios={'weight': flag})
        with np.testing.assert_raises(ValueError):
            pair_service(graph, graph, block_size=flag)
    upgrade = {'actions': [{'capacity': [(0, 1, 1)]}]}
    for value in (True, -1, np.inf, np.nan):
        nx.set_edge_attributes(graph, value, 'capacity')
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, upgrade)
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, timeline=[{'degrade': [(0, 1, .5)]}])
    nx.set_edge_attributes(graph, 1e308, 'capacity')
    with np.testing.assert_raises(ValueError):
        tiger.evaluate(graph, {'actions': [{'capacity': [(0, 1, 1e308)]}]})
    nx.set_edge_attributes(graph, np.uint8(255), 'capacity')
    assert tiger.evaluate(graph, upgrade, trace='graph').graph()[0][1]['capacity'] == 256
    assert graph[0][1]['capacity'] == 255
    assert alternative_paths(graph, 0, 2, count=np.int32(1)) == [[0, 1, 2]]
    assert pair_service(graph, graph, block_size=np.int32(1)) == pair_service(graph, graph)
    for method in ('greedy', 'ranked', 'joint'):
        for budget in (0, 1):
            with np.testing.assert_raises(ValueError):
                tiger.optimize(graph, 'rewire_edge', budget, maximize='reachable_pairs', method=method,
                               mode='replacement', candidates=[dict(removed=[(0, 1)], added=[(0, 0)])])
            for action, candidates in [('portfolio', [{}]), ('portfolio', [dict(capacity=[(0, 1, True)])]),
                                       ('add_edge', [(0, 1)]), ('remove_edge', [(0, 2)]),
                                       ('protect_node', [20]), ('protect_edge', [(1, 1)])]:
                with np.testing.assert_raises(ValueError):
                    tiger.optimize(graph, action, budget, maximize='reachable_pairs',
                                   method=method, candidates=candidates)


def test_plot_labels():
    import matplotlib.pyplot as plt

    graph = nx.path_graph(5)
    for name in ('nodes', 'edges', 'time'):
        report = tiger.evaluate(graph, timeline=[tiger.decision(), {'remove_nodes': [2]}], trace='metrics',
                                metrics={name: dict(measure='reachable_pairs')})
        counts, scores = report.plot(), report.plot(name)
        assert list(counts.lines[0].get_ydata()) == [5, 4]
        assert list(scores.lines[0].get_ydata()) == [10, 2]
        assert counts.get_ylabel() != scores.get_ylabel()
        plt.close(counts.figure)
        plt.close(scores.figure)


def main():
    test_route_ties()
    test_evaluation_trial_replay()
    test_process_metric()
    test_discovered_capabilities()
    test_consistent_numeric_inputs()
    test_plot_labels()


if __name__ == '__main__':
    main()
