"""A simulation and its timeline use the same inputs, outcomes and validation."""

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.cascading import Cascading
from graph_tiger.evaluation import evaluate
from graph_tiger.graphs import graph_loader
from graph_tiger.influence import Influence
from graph_tiger.structure import alternative_betweenness
from graph_tiger.utils import (automatic_gpu_threshold, get_adjacency_spectrum,
                               get_laplacian_spectrum, select_networkx_backend)


def test_remaining_policy_targets():
    for graph in (nx.path_graph(4), nx.path_graph(4).to_directed()):
        budget = 4 if graph.is_directed() else 2
        pairs = 6 if graph.is_directed() else 3
        for policy, feasible, score in [(tiger.attack('random_edge', budget), {0, 3}, 0),
                                        (tiger.defend('add_edge_random', budget), {1, 2}, pairs)]:
            for method in ('ranked', 'greedy', 'joint'):
                plan = tiger.optimize(graph, 'remove_node', 1, minimize='reachable_pairs', method=method,
                                      timeline=[tiger.decision(), policy], spend='exact', seed=11)
                assert plan['feasible'] and plan['after'] == score
                assert plan['actions'][0]['removed_nodes'][0] in feasible
                assert tiger.evaluate(graph, plan).scores == {'reachable_pairs': score}
    graph = nx.path_graph(4)
    for event in (tiger.attack('netmelt'), tiger.defend('netgel')):
        plan = tiger.optimize(graph, 'remove_node', 1, minimize='reachable_pairs', spend='exact',
                              timeline=[tiger.decision(), event])
        assert plan['actions'][0]['removed_nodes'][0] in {0, 3}
    for method in ('joint', 'greedy'):
        plan = tiger.optimize(graph, 'remove_node', 1, minimize='reachable_pairs', method=method, spend='exact',
                              timeline=[tiger.decision(), tiger.attack('random_edge', 3)])
        assert plan['feasible'] is (False if method == 'joint' else None)
    for event in (tiger.attack('random_edge', 20), tiger.defend('add_edge_random', 20),
                  tiger.attack('nonexistent', 1)):
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, timeline=[event])
        with np.testing.assert_raises(ValueError):
            tiger.optimize(graph, 'remove_node', 1, minimize='reachable_pairs', timeline=[event, tiger.decision()])


def test_threshold_edits():
    for graph in (nx.path_graph(5), nx.path_graph(5).to_directed()):
        nx.set_node_attributes(graph, 2, 'theta')
        start = tiger.start('linear_threshold', seeds=[0], threshold='theta')
        for value in (0, -1, True, np.nan, np.inf):
            edit = {'set_nodes': [(4, {'theta': value})]}
            for events in ([edit, start], [start, edit]):
                with np.testing.assert_raises_regex(ValueError, 'threshold'):
                    tiger.evaluate(graph, timeline=events + [tiger.advance(1)], metrics='process')
            with np.testing.assert_raises_regex(ValueError, 'threshold'):
                tiger.optimize(graph, 'add_edge', 1, maximize='process',
                               timeline=[tiger.decision(), start, edit, tiger.advance(1)])
        events = [start, {'set_nodes': [(1, {'theta': 1, 'other': -1})]}, tiger.advance(1)]
        assert tiger.evaluate(graph, timeline=events, metrics='process').scores == {'active_count': 2}
        plan = {'actions': [{'protected_nodes': [1]}]}
        events = [tiger.decision(), start, {'set_nodes': [(1, {'theta': 0})]}, tiger.advance(1)]
        assert tiger.evaluate(graph, plan, timeline=events, metrics='process').scores == {'active_count': 1}
        assert graph.nodes[1] == {'theta': 2}


def test_trial_precision():
    graph = nx.path_graph(3)
    metric = {'weighted_degree': {'node': 0}}
    fields = {'strength': 'qty'}
    for value in (2**53 + 1, 1e308):
        nx.set_edge_attributes(graph, value, 'qty')
        expected = tiger.evaluate(graph, metrics=metric, edge_fields=fields, trials=2)
        assert expected.scores['weighted_degree'] == value
        for model in ('attack', 'defense', 'motter_lai', 'local_load_sharing'):
            result = tiger.simulate(graph, model, attack_budget=0, metric=metric,
                                    edge_fields=fields, trials=2, keep_trials=True)
            if isinstance(value, int):
                assert int(result.scores['weighted_degree']) == value
            assert result.scores == expected.scores
            assert result.standard_error == {'weighted_degree': 0}
            assert all(score == value for score in result.history())
            assert all(trial['curve'] == result.history() for trial in result['trials'])

    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 2**53 + 2), (0, 2, 2**53)], weight='qty')
    result = tiger.simulate(graph, 'attack', attack='random_edge', attack_budget=1, metric=metric,
                            trials=2, seed=0, edge_fields=fields, keep_trials=True)
    assert sorted(run['curve'][-1] for run in result['trials']) == [2**53, 2**53 + 2]
    assert result.scores == {'weighted_degree': 2**53 + 1}
    assert np.isclose(result.standard_error['weighted_degree'], 1)


def test_explicit_model_options():
    graph = nx.path_graph(4)
    for model, settings, key, value in [
            ('independent_cascade', dict(seeds=[0]), 'threshold', 'threshold'),
            ('linear_threshold', dict(threshold=1), 'probability', -.1),
            ('competitive_cascade', dict(message_seeds={1: [0]}), 'seeds', []),
            ('voter', dict(initial_state=dict.fromkeys(graph, 1)), 'probability', 45),
            ('motter_lai', {}, 'beta', 0), ('crucitti', {}, 'allocation', 'degree'),
            ('local_load_sharing', {}, 'l', .8), ('local_load_sharing', {}, 'c', 1)]:
        for timeline in (True, False):
            model_inputs = tiger.get_simulations(graph, timeline=timeline, details=True)[model]['parameters']
            assert key not in model_inputs and settings.keys() <= set(model_inputs)
        options = dict(settings, **{key: value})
        cls = Cascading if model in Cascading.models else Influence
        for call in (lambda: cls(graph, model, **options),
                     lambda: tiger.simulate(graph, model, **options),
                     lambda: tiger.evaluate(graph, timeline=[tiger.start(model, **options)]),
                     lambda: tiger.optimize(graph, 'add_edge', 1, maximize='process',
                                            timeline=[tiger.decision(), tiger.start(model, **options)])):
            with np.testing.assert_raises_regex(ValueError, key):
                call()
    with np.testing.assert_raises_regex(ValueError, 'probability'):
        Influence(graph, 'linear_threshold', 1, 1, [0], .2, .5)


def test_module_replay():
    graph = nx.path_graph(4)
    cases = [{'remove_nodes': [1]}, {'remove_nodes': [3]}]
    for metric in ('reachable_pairs', lambda g: g.size()):
        plan = tiger.optimize(graph, 'add_edge', 1, maximize=metric, scenarios=cases, aggregate='min')
        assert evaluate(graph, plan) == tiger.evaluate(graph, plan)
        assert list(evaluate(graph, plan)['scores'].values()) == [plan['after']]
        assert evaluate(graph, plan, scenarios=None, metrics='component_count')['scores'] == {'component_count': 1}
    assert evaluate(graph, scenarios=cases, seed=7) == tiger.evaluate(graph, scenarios=cases, seed=7)
    plan = tiger.optimize(graph, 'add_edge', 1, maximize='peak', reducers={'peak': lambda h: max(f['edges'] for f in h)},
                          timeline=[tiger.decision(), tiger.attack('degree')], seed=7)
    for run in (evaluate, tiger.evaluate):
        assert run(graph, plan)['scores'] == {'peak': 4}
        assert run(graph, plan, timeline=[tiger.decision()], metrics='reachable_pairs')['scores'] == {'reachable_pairs': 6}


def test_boolean_options():
    for load in (tiger.load_graph, graph_loader):
        for flag in ('False', 0, None):
            with np.testing.assert_raises_regex(TypeError, 'simple'):
                load('c4_3_bridge', simple=flag)
        assert load('c4_3_bridge', simple=False).size() == 11
        assert load('c4_3_bridge', simple=True).size() == 9
    for key in ('gif_animation', 'gif_snaps', 'plot_transition'):
        with np.testing.assert_raises_regex(TypeError, key):
            tiger.simulate(nx.path_graph(4), 'SIS', **{key: 'False'})


def test_numerical_flags():
    graph = nx.path_graph(4)
    for call in (lambda: automatic_gpu_threshold('betweenness', exact='False'),
                 lambda: select_networkx_backend(graph, backend='cpu', min_gpu_nodes=1, exact=0),
                 lambda: get_adjacency_spectrum(graph, eigvals_only='False'),
                 lambda: get_laplacian_spectrum(graph, eigvals_only=1),
                 lambda: alternative_betweenness(graph, node=1, k=2, normalized='False'),
                 lambda: tiger.measure(graph, 'alternative_betweenness', node=1, k=2, normalized='False')):
        with np.testing.assert_raises_regex(TypeError, 'boolean'):
            call()


def main():
    test_remaining_policy_targets()
    test_threshold_edits()
    test_trial_precision()
    test_explicit_model_options()
    test_module_replay()
    test_boolean_options()
    test_numerical_flags()


if __name__ == '__main__':
    main()
