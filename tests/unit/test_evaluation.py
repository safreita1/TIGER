import math

import networkx as nx

from graph_tiger.measures import run_measure


def test_full_precision():
    graph = nx.path_graph(100)
    assert run_measure(graph, 'algebraic_connectivity') == 0
    raw = run_measure(graph, 'algebraic_connectivity', raw=True)
    assert abs(raw - (2 - 2 * math.cos(math.pi / 100))) < 1e-10
    assert abs(run_measure(nx.path_graph(4), 'average_inverse_distance', raw=True) - 13 / 18) < 1e-10


def test_dense_retained_modes():
    from graph_tiger.evaluation import evaluate

    graph = nx.complete_graph(4)
    options = {'natural_connectivity': {'k': 1},
               'number_spanning_trees': {'k': 2},
               'effective_resistance': {'k': 2}}
    scores = evaluate(graph, metrics=list(options), measure_options=options)['scores']
    assert abs(scores['natural_connectivity'] - (3 - math.log(4))) < 1e-10
    assert abs(scores['number_spanning_trees'] - 1) < 1e-10
    assert abs(scores['effective_resistance'] - 1) < 1e-10
    for name in ['natural_connectivity', 'effective_resistance']:
        options[name]['normalized'] = True
    scaled = evaluate(graph, metrics=list(options), measure_options=options)['scores']
    assert math.isclose(scaled['natural_connectivity'], scores['natural_connectivity'] /
                        math.log((math.exp(3) + 3 / math.e) / 4))
    assert math.isclose(scaled['effective_resistance'], 1 / 6)


def test_normalized_observation_scope():
    from graph_tiger.evaluation import evaluate
    from graph_tiger.optimization import optimize

    graph = nx.path_graph(4)
    names = ['largest_connected_component', 'effective_resistance', 'number_spanning_trees', 'diameter']
    options = {name: {'normalized': True} for name in names}
    options['number_spanning_trees']['log'] = True
    args = dict(metrics=names, measure_options=options, scenarios=[{'remove_nodes': [1]}])
    scores = evaluate(graph, **args)['scores']
    assert scores == dict(largest_connected_component=2 / 3, effective_resistance=math.inf,
                          number_spanning_trees=-math.inf, diameter=None)
    scores = evaluate(graph, disconnected='largest_component', **args)['scores']
    assert scores == dict(largest_connected_component=1, effective_resistance=1, number_spanning_trees=0, diameter=1)
    for n in [0, 1]:
        scores = evaluate(nx.empty_graph(n), metrics=names, measure_options=options)['scores']
        assert scores['largest_connected_component'] == n
        assert scores['effective_resistance'] is None
        assert scores['number_spanning_trees'] == (0 if n else None)
        assert scores['diameter'] == (0 if n else None)

    # On a clique, removing a vertex reduces effective resistance but increases the mean per pair.
    graph = nx.complete_graph(5)
    name = 'effective_resistance'
    assert optimize(graph, 'remove_node', 1, name, 'minimize')['spent'] == 1
    plan = optimize(graph, 'remove_node', 1, name, 'minimize', measure_options=options)
    assert plan['spent'] == 0 and math.isclose(plan['before'], 2 / 5)
    plan = optimize(graph, 'remove_node', 1, name, 'minimize', measure_options=options, spend='exact')
    replay = evaluate(graph, plan, metrics=names)['scores']
    assert math.isclose(replay[name], 2 / 4) and math.isclose(plan['after'], replay[name])
    assert math.isclose(replay['number_spanning_trees'], math.log(16) / 4)


def test_atomic_replay():
    from graph_tiger.evaluation import evaluate

    graph = nx.path_graph('ABCD')
    plan = {'actions': [{'removed': [('A', 'B')], 'added': [('A', 'C')]}]}
    result = evaluate(graph, plan, metrics=['effective_resistance', 'diameter'],
                      connectivity='require')
    assert abs(result['scores']['effective_resistance'] - 9) < 1e-10
    assert result['scores']['diameter'] == 2
    assert nx.utils.graphs_equal(graph, nx.path_graph('ABCD'))


def test_disconnected_and_retention():
    from graph_tiger.evaluation import evaluate

    graph = nx.path_graph(4)
    metrics = ['reachable_pair_retention', 'retained_efficiency', 'average_inverse_distance',
               'algebraic_connectivity', 'number_spanning_trees', 'effective_resistance', 'diameter']
    result = evaluate(graph, metrics=metrics, scenarios=[{'remove_nodes': [1]}])
    scores = result['scores']
    assert scores['reachable_pair_retention'] == 1 / 6
    assert abs(scores['retained_efficiency'] - 3 / 13) < 1e-10
    assert scores['average_inverse_distance'] == 1 / 3
    assert scores['algebraic_connectivity'] == scores['number_spanning_trees'] == 0
    assert math.isinf(scores['effective_resistance'])
    assert scores['diameter'] is None
    assert result['cases'][0]['status']['diameter'] == 'undefined'

    cases = [{'remove_nodes': [1], 'weight': 3}, {'weight': 1}]
    report = evaluate(graph, metrics=['reachable_pair_retention'], scenarios=cases, aggregate='mean')
    assert report['scores']['reachable_pair_retention'] == 0.375


def test_replay_observation_scope():
    from graph_tiger.evaluation import evaluate
    from graph_tiger.optimization import optimize

    graph = nx.path_graph(5)
    plan = optimize(graph, 'remove_node', 1, 'diameter', 'minimize',
                    candidates=[2], disconnected='largest_component')
    assert plan['after'] == 1
    assert evaluate(graph, plan, metrics='diameter')['scores']['diameter'] == plan['after']
    whole = evaluate(graph, plan, metrics='diameter', disconnected='by_measure')
    assert whole['scores']['diameter'] is None


def test_cascade_timing():
    from graph_tiger.evaluation import evaluate

    graph = nx.Graph([('S', 'A'), ('A', 'T'), ('S', 'B'), ('B', 'T'),
                      ('S', 'C'), ('C', 'D'), ('D', 'T')])
    for delay, expected in [(None, 0), (0, 10), (1, 6), (2, 1)]:
        events = [{'start': 'motter_lai', 'r': 0.2}, {'remove_nodes': ['A']}]
        if delay is not None:
            events += [{'advance': delay}, {'decision': 'upgrade'}]
        events.append({'advance': 5 - (delay or 0)})
        plan = {'actions': [{'added': [('S', 'T')]}]} if delay is not None else None
        result = evaluate(graph, plan, metrics=['reachable_pair_retention'],
                          scenarios=[{'timeline': events}], trace=True)
        assert result['scores']['reachable_pair_retention'] == expected / 15
        assert result['cases'][0]['trace'][-1]['time'] == 5


def test_cut_and_distance_metrics_share_one_reference():
    from unittest.mock import patch
    from graph_tiger.evaluation import evaluate
    from graph_tiger.indices import cut_indices

    graph = nx.path_graph(4)
    expected = dict(edge_expansion=.5, toughness=.5, scattering_number=1, vertex_integrity=3,
                    vertex_tenacity=1.5, radius=2, bridges=3, articulation_points=2,
                    retained_efficiency=1., detour_fraction=1.)
    with patch('graph_tiger._metrics.cut_indices', wraps=cut_indices) as cuts:
        report = evaluate(graph, metrics=list(expected))
    assert report['scores'] == expected and cuts.call_count == 1


def test_timeout_and_graph_error_status():
    from unittest.mock import Mock, patch
    import pytest
    from graph_tiger.evaluation import evaluate
    from graph_tiger.measures import FutureTimeoutError, measures

    graph = nx.path_graph(3)
    with patch.dict(measures, diameter=Mock(side_effect=FutureTimeoutError)):
        with pytest.raises(FutureTimeoutError):
            run_measure(graph, 'diameter', raw=True)
        report = evaluate(graph, metrics=['diameter', 'reachable_pairs'], trials=2)
        case = report['cases'][0]
        assert report['scores'] == {'diameter': None, 'reachable_pairs': 3}
        assert case['standard_error'] == {'reachable_pairs': 0}
        assert all(run['status']['diameter'] == 'timeout' for run in case['trials'])
    with patch.dict(measures, diameter=Mock(side_effect=nx.NetworkXError)):
        with pytest.raises(nx.NetworkXError):
            run_measure(graph, 'diameter', raw=True)


def test_preserve_connectivity_checks_survivors_per_component():
    from graph_tiger.evaluation import evaluate

    graph = nx.disjoint_union(nx.path_graph(4), nx.path_graph(2))
    graph.add_node(6)
    # Removing an entire component is allowed. The surviving sites of
    # each other component must remain connected after the whole move.
    plan = dict(actions=[dict(removed_nodes=[1, 6], added=[(0, 2)])])
    result = evaluate(graph, plan, metrics=['component_count', 'reachable_pairs'],
                      connectivity='preserve')
    assert result['scores'] == {'component_count': 2, 'reachable_pairs': 4}
    assert set(graph) == set(range(7)) and not graph.has_edge(0, 2)


def main():
    test_preserve_connectivity_checks_survivors_per_component()
    test_cut_and_distance_metrics_share_one_reference()
    test_timeout_and_graph_error_status()
    test_full_precision()
    test_dense_retained_modes()
    test_normalized_observation_scope()
    test_atomic_replay()
    test_disconnected_and_retention()
    test_replay_observation_scope()
    test_cascade_timing()


if __name__ == '__main__':
    main()
