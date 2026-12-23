"""Check the same experiment at discovery, execution, replay and plotting boundaries."""

import math

import networkx as nx
import numpy as np

import graph_tiger as tiger


def test_node_inputs_on_replay():
    for graph in (nx.path_graph(5), nx.path_graph(5).to_directed()):
        for key in ('threshold', 'limit', 'seats'):
            nx.set_node_attributes(graph, 1 if key != 'seats' else 10, key)
            if key == 'seats':
                settings = dict(maximize={'delivered': dict(trips=[(0, 4, 8)], node_capacity=key)})
            else:
                event = tiger.start('linear_threshold', seeds=[0])
                if key != 'threshold':
                    event['threshold'] = key
                settings = dict(maximize='active_count', timeline=[tiger.decision(), event, tiger.advance(2)])
            plan = tiger.optimize(graph, 'add_edge', 1, seed=7, **settings)
            graph.nodes[0]['color'] = 'blue'
            assert list(tiger.evaluate(graph, plan).scores.values()) == [plan['after']]
            changed = graph.copy()
            changed.nodes[1][key] = 3
            with np.testing.assert_raises(ValueError):
                tiger.evaluate(changed, plan)
            del changed.nodes[1][key]
            with np.testing.assert_raises(ValueError):
                tiger.evaluate(changed, plan)


def test_validate_before_shortcuts():
    graph = nx.path_graph(4)
    for trace in ('graphs', 'false', 1, None, {}):
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, trace=trace)
    for options in (dict(floors={'reachable_pairs': True}, method='joint'),
                    dict(numerics=True), dict(numerics={'screen': 'probes'}),
                    dict(numerics={'screen': dict(method='probes', keep=2, probes=0)})):
        with np.testing.assert_raises((ValueError, TypeError)):
            tiger.optimize(graph, 'add_edge', 0, maximize='number_spanning_trees', **options)
    for seed in (True, 2.5, '3', -1, 2**32):
        for call in (lambda: tiger.load_graph('ER', n=5, seed=seed),
                     lambda: tiger.measure(graph, 'diameter', seed=seed),
                     lambda: tiger.sample_failures(graph, count=1, seed=seed),
                     lambda: tiger.simulate(graph, 'SIR', steps=1, seed=seed),
                     lambda: tiger.evaluate(graph, seed=seed),
                     lambda: tiger.optimize(graph, 'add_edge', 0, maximize='reachable_pairs', seed=seed)):
            with np.testing.assert_raises(ValueError):
                call()


def test_default_budgets_and_discovery():
    graph = nx.path_graph(5)
    nx.set_edge_attributes(graph, .2, 'p')
    models = tiger.get_simulations(graph, edge_fields={'probability': 'p'}, details=True)
    assert 'lateral_movement' not in models
    assert 'lateral_movement' in tiger.get_simulations(graph, timeline=True, edge_fields={'probability': 'p'})
    assert 'lateral_movement' in tiger.get_simulations(graph, edge_fields={})
    assert 'lateral_movement' not in tiger.get_simulations(nx.Graph(), edge_fields={'probability': 'p'})
    for model in ('attack', 'motter_lai', 'local_load_sharing', 'crucitti', 'legacy_redistribution'):
        assert models[model]['attack_budget'] == 5
        options = {} if model == 'attack' else {'steps': 2}
        for method, limit in [('degree', 5), ('random_edge', 4)]:
            if method == 'random_edge' and model in ('crucitti', 'local_load_sharing'):
                continue
            settings = dict(attack=method, trials=1, seed=4, **options)
            implicit = tiger.simulate(graph, model, **settings)
            explicit = tiger.simulate(graph, model, attack_budget=limit, **settings)
            assert implicit.history() == explicit.history()
            with np.testing.assert_raises(ValueError):
                tiger.simulate(graph, model, attack_budget=limit + 1, **settings)
    with np.testing.assert_raises(ValueError):
        tiger.get_simulations(graph, edge_fields={'capacity': 'missing'})
    with np.testing.assert_raises(ValueError):
        tiger.get_simulations(edge_fields={})


def test_trial_curves_and_seeds():
    graph = nx.path_graph(8)
    for model, options in [('SIS', dict(infected=[0], transmission=.6, recovery=.1)),
                           ('independent_cascade', dict(seeds=[0], probability=.6)),
                           ('attack', dict(attack='random_node', metric='reachable_pairs')),
                           ('motter_lai', dict(attack='random_node', attack_budget=1))]:
        settings = dict(steps=4, trials=5, seed=17, **options)
        plain = tiger.simulate(graph, model, **settings)
        assert 'trials' not in plain
        with np.testing.assert_raises(ValueError):
            plain.trial(0)
        for jobs in (1, 2):
            result = tiger.simulate(graph, model, n_jobs=jobs, keep_trials=True, **settings)
            assert result.history() == plain.history()
            trials = [result.trial(i) for i in range(5)]
            assert len({trial.seed for trial in trials}) == 5
            curves = np.asarray([trial.history() for trial in trials])
            np.testing.assert_allclose(curves.mean(axis=0), result.history())
            name, = result.scores
            expected = curves[:, -1].std(ddof=1) / math.sqrt(5)
            np.testing.assert_allclose(result.standard_error[name], expected, atol=1e-14)
            for i, trial in enumerate(trials):
                assert result.history(trial=i) == trial.history()
                replay = tiger.simulate(graph, model, trial_seed=trial.seed, steps=4, **options)
                assert replay.history() == trial.history()
                assert trial.scores[name] == trial.history()[-1]
    report = tiger.evaluate(graph, metrics={'betweenness': dict(node=3, k=3)}, trials=2, seed=7)
    for i in range(2):
        run = report.trial(i)
        assert tiger.measure(graph, 'betweenness', node=3, k=3, seed=run.seed) == run.scores['betweenness']
    for options in (dict(keep_trials=1), dict(trial_seed=True), dict(trial_seed=2, trials=2),
                    dict(trial_seed=2, seed=1)):
        with np.testing.assert_raises((ValueError, TypeError)):
            tiger.simulate(graph, 'SIR', steps=1, **options)


def test_all_model_replays():
    graph = nx.cycle_graph(12)
    settings = dict(independent_cascade=dict(seeds=[0]), linear_threshold=dict(seeds=[0], threshold=.4),
                    competitive_cascade=dict(message_seeds={1: [0], 2: [1]}),
                    voter=dict(initial_state={v: v % 2 for v in graph}),
                    defense=dict(attack_budget=1, defense='degree', defense_budget=1))
    for current in (graph, graph.to_directed()):
        for model in tiger.get_simulations(current):
            options = dict(steps=4, **settings.get(model, {}))
            serial, parallel = [tiger.simulate(current, model, seed=7, trials=4, keep_trials=True,
                                               n_jobs=jobs, **options) for jobs in (1, 2)]
            assert serial == parallel, model
            for i in range(4):
                trial = serial.trial(i)
                replay = tiger.simulate(current, model, trial_seed=trial.seed, **options)
                assert trial.history() == replay.history(), model


def test_metric_history():
    import matplotlib.pyplot as plt

    graph = nx.path_graph(5)
    events = [tiger.decision(), {'remove_edges': [(1, 2)]}, {'remove_nodes': [0]}]
    measures = {'reachable_pairs': {}, 'share': dict(measure='reachable_pairs', normalized=True)}
    result = tiger.evaluate(graph, metrics=measures, trace='metrics', timeline=events)
    assert [f['scores']['reachable_pairs'] for f in result.history()] == [10, 4, 3]
    assert [f['scores']['share'] for f in result.history()] == [1, .4, .5]
    assert result.scores == result.history()[-1]['scores']
    assert 'graph' not in result.history()[0]
    assert 'scores' not in tiger.evaluate(graph, timeline=events, trace=True).history()[0]
    ax = result.plot('reachable_pairs')
    assert list(ax.lines[0].get_ydata()) == [10, 4, 3]
    assert ax.get_xlabel() == 'Event'
    plt.close(ax.figure)
    events = [tiger.decision(), tiger.start('crucitti'), {'remove_nodes': [0]}, tiger.advance(1)]
    plan = tiger.optimize(graph, 'add_edge', 0, maximize='original_pair_efficiency', timeline=events)
    for trace in (True, 'graph', 'metrics'):
        report = tiger.evaluate(graph, plan, trace=trace, trials=2, n_jobs=2)
        last = report.trial(0).history()[-1]
        assert last['outcomes']['original_pair_efficiency'] == plan['after']
        if trace == 'metrics':
            assert last['scores'] == report.trial(0).scores


def test_metric_trace_cost_and_reducers():
    graph = nx.path_graph(5)
    observed = []

    def size(current):
        observed.append(len(current))
        return len(current)

    events = [tiger.decision(), tiger.attack('degree'), tiger.start('SIS', infected=[0]), tiger.advance(2)]
    for trace in (False, True, 'graph', 'metrics'):
        observed.clear()
        result = tiger.evaluate(graph, timeline=events, metrics=[size, 'infected_count', 'peak_size'],
                                trace=trace, reducers={'peak_size': lambda history: max(f['nodes'] for f in history)})
        assert observed == ([5, 4, 4, 4, 4] if trace == 'metrics' else [4])
        assert result.scores['peak_size'] == 5
        if trace == 'metrics':
            assert result.history()[0]['scores'] == {'size': 5}
            assert result.history()[-1]['scores']['infected_count'] == result.scores['infected_count']
            assert 'peak_size' not in result.history()[-1]['scores']


def test_legacy_plan_labels():
    graph = nx.cycle_graph(4)
    variants = {
        'log_spanning_trees': ('number_spanning_trees', dict(log=True)),
        'normalized_laplacian_connectivity': ('algebraic_connectivity', dict(laplacian='normalized')),
        'relative_spectral_gap': ('spectral_gap', dict(relative=True)),
        'largest_component_fraction': ('largest_connected_component', dict(normalized=True)),
        'reachable_pair_fraction': ('reachable_pairs', dict(normalized=True)),
        'pair_resistance': ('effective_resistance', dict(source=0, target=1))
    }
    for old, (measure, options) in variants.items():
        assert old not in tiger.get_measures(graph)
        for call in (lambda: tiger.measure(graph, old),
                     lambda: tiger.evaluate(graph, metrics=old),
                     lambda: tiger.optimize(graph, 'add_edge', 0, maximize=old),
                     lambda: tiger.simulate(graph, 'attack', steps=0, metric=old)):
            with np.testing.assert_raises(ValueError):
                call()
        plan = tiger.optimize(graph, 'add_edge', 1, maximize={measure: options}, spend='exact')
        metadata = plan['metadata']
        del metadata['node_fields']
        metadata['objective'] = old
        metadata['measure_options'] = {old: options} if old == 'pair_resistance' else {}
        replay = tiger.evaluate(graph, plan)
        assert math.isclose(replay.scores[old], plan['after'])


def main():
    test_node_inputs_on_replay()
    test_validate_before_shortcuts()
    test_default_budgets_and_discovery()
    test_trial_curves_and_seeds()
    test_all_model_replays()
    test_metric_history()
    test_metric_trace_cost_and_reducers()
    test_legacy_plan_labels()


if __name__ == '__main__':
    main()
