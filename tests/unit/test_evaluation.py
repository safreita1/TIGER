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


def main():
    test_full_precision()
    test_dense_retained_modes()
    test_atomic_replay()
    test_disconnected_and_retention()
    test_replay_observation_scope()
    test_cascade_timing()


if __name__ == '__main__':
    main()
