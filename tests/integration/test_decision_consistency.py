"""Check scoring, decisions and replay on the same small experiments."""

import math

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.attacks import run_attack_method
from graph_tiger.evaluation import evaluate


def test_original_pairs_exclude_relays():
    events = [tiger.decision(), tiger.start('crucitti'), tiger.advance(1)]
    shortcut = dict(added=[(0, 2)])
    leaf = dict(relays=[3], added=[(0, 3)])
    graph = nx.path_graph(3)
    plan = tiger.optimize(graph, 'portfolio', 1, maximize='original_pair_efficiency',
                          method='joint', candidates=[leaf, shortcut], timeline=events)
    assert plan['after'] == 1 and plan['actions'][0]['added'] == [(0, 2)]
    assert tiger.evaluate(graph, plan).scores['original_pair_efficiency'] == 1

    # A relay may shorten a route without adding a new pair to the denominator.
    for directed in (False, True):
        for weighted in (False, True):
            graph = nx.path_graph(5)
            if directed:
                graph = graph.to_directed()
            fields = {'efficiency': 'quality'} if weighted else {}
            nx.set_edge_attributes(graph, .5, 'quality')
            for edges in ([(0, 5)], [(0, 5), (5, 4)]):
                move = dict(relays=[5], added=edges, attributes=[dict(quality=1) for _ in edges])
                for failed in ([], [2]):
                    timeline = [tiger.decision(), tiger.start('crucitti'), dict(remove_nodes=failed)]
                    result = tiger.evaluate(graph, {'actions': [move]}, timeline=timeline, trace='graph',
                                            metrics=['process', 'original_pair_efficiency'], edge_fields=fields)
                    current = result.graph()
                    paths = dict(nx.all_pairs_dijkstra_path_length(
                        current, weight=lambda u, v, data: 1 / data['quality'] if weighted else 1))
                    for key, nodes in [('original_pair_efficiency', graph), ('network_efficiency', current)]:
                        total = sum(1 / d for u in nodes for v, d in paths.get(u, {}).items() if d and v in nodes)
                        assert math.isclose(result.scores[key], total / (len(nodes) * (len(nodes) - 1)))
                    assert result.scores == result.history()[-1]['outcomes']


def test_start_after_decision():
    models = dict(SIS=dict(infected=[0]), SIR=dict(infected=[0]),
                  independent_cascade=dict(seeds=[0], probability=1),
                  linear_threshold=dict(seeds=[0], threshold=.5),
                  competitive_cascade=dict(message_seeds={1: [0], 2: [4]}))
    path = nx.path_graph(5)
    for graph in (path, path.to_directed()):
        for model, settings in models.items():
            events = [tiger.decision(), tiger.start(model, **settings), tiger.advance(3)]
            for method in ('greedy', 'ranked', 'joint'):
                options = dict(method=method, minimize='process', timeline=events, seed=3, spend='exact')
                plan = tiger.optimize(graph, 'remove_node', 1, **options)
                valid = [1, 2, 3] if model == 'competitive_cascade' else [1, 2, 3, 4]
                restricted = tiger.optimize(graph, 'remove_node', 1, candidates=valid, **options)
                assert plan['feasible'] and plan['actions'] == restricted['actions']
                assert list(tiger.evaluate(graph, plan).scores.values()) == [plan['after']]
            with np.testing.assert_raises(ValueError):
                tiger.evaluate(graph, {'actions': [dict(removed_nodes=[0])]}, timeline=events)
    for event in (tiger.start('SIS', infected=[9]), tiger.start('independent_cascade', seeds=[9]),
                  tiger.start('competitive_cascade', message_seeds={1: [9]})):
        with np.testing.assert_raises(ValueError):
            tiger.optimize(path, 'remove_node', 1, minimize='process', timeline=[tiger.decision(), event])


def test_initial_node_mappings():
    graph = nx.path_graph(5)
    state = {v: int(v == 0) for v in graph}
    thresholds = dict.fromkeys(graph, .5)
    loads = dict.fromkeys(graph, 1)
    models = dict(voter=dict(initial_state=state), linear_threshold=dict(seeds=[0], threshold=thresholds),
                  local_load_sharing=dict(initial_load=loads, capacities=dict.fromkeys(graph, 3)))
    for model, settings in models.items():
        events = [tiger.decision(), tiger.start(model, **settings)]
        report = tiger.evaluate(graph, timeline=[dict(remove_nodes=[2]), events[1]], metrics='process')
        assert list(report.scores.values()) == [2 if model == 'local_load_sharing' else 1]
        plan = tiger.optimize(graph, 'remove_node', 1, timeline=events, minimize='process',
                              method='joint', spend='exact', seed=3)
        assert plan['feasible'] and list(tiger.evaluate(graph, plan).scores.values()) == [plan['after']]
    assert all(set(data) == set(graph) for data in (state, thresholds, loads))
    for threshold in ({0: 1}, {**thresholds, 42: 1}):
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, timeline=[dict(remove_nodes=[2]), tiger.start('linear_threshold',
                                                                              threshold=threshold)])


def test_competing_probability_replay():
    for graph in (nx.path_graph(5), nx.path_graph(5, create_using=nx.DiGraph)):
        nx.set_edge_attributes(graph, 1., 'red')
        nx.set_edge_attributes(graph, 0., 'blue')
        events = [tiger.decision(), tiger.start('competitive_cascade', message_seeds={1: [0], 2: [4]},
                                               probability={1: 'red', 2: 'blue'}), tiger.advance(5)]
        plan = tiger.optimize(graph, 'protect_node', 1, maximize='process', timeline=events, seed=7)
        nx.set_edge_attributes(graph, 'unused', 'color')
        assert tiger.evaluate(graph, plan).scores['active_count'] == plan['after'] == 4
        for field in ('red', 'blue'):
            changed = graph.copy()
            changed[0][1][field] = .25
            with np.testing.assert_raises(ValueError):
                tiger.evaluate(changed, plan)
            with np.testing.assert_raises(ValueError):
                evaluate(changed, plan, scenarios=plan['scenarios'], metrics='active_count')


def test_large_exact_scores():
    graph = nx.path_graph(3)
    demand = 10**12
    metric = {'delivered': dict(trips=[(0, 1, demand), (0, 2, 1)], routes=[[[0, 1]], [[0, 2]]])}
    for method in ('ranked', 'greedy', 'joint'):
        plan = tiger.optimize(graph, 'add_edge', 1, maximize=metric, method=method)
        assert plan['before'] == demand and plan['after'] == demand + 1
        assert tiger.evaluate(graph, plan).scores['delivered'] == plan['after']
        for sign in (1, -1):
            def score(g):
                return sign * (10**20 + 2 * g.has_edge(0, 2) + g.has_edge(0, 3))

            options = {'maximize' if sign == 1 else 'minimize': score}
            plan = tiger.optimize(nx.path_graph(4), 'add_edge', 1, method=method,
                                  candidates=[(0, 3), (0, 2)], trials=2, **options)
            assert plan['actions'][0]['added'] == [(0, 2)]
            assert plan['after'] == sign * (10**20 + 2)


def test_zero_budget_samples():
    graph = nx.path_graph(5)
    for count in (0, 1):
        for samples in (True, 0, 1, 1.5, -1):
            with np.testing.assert_raises(ValueError):
                run_attack_method(graph, 'betweenness', k=count, approx=samples)
            with np.testing.assert_raises(ValueError):
                tiger.evaluate(graph, timeline=[tiger.attack('betweenness', count, attack_samples=samples)])
            for model in ('attack', 'defense', 'motter_lai'):
                with np.testing.assert_raises(ValueError):
                    tiger.simulate(graph, model, attack='betweenness', attack_budget=count, attack_samples=samples,
                                   trials=1)
    assert run_attack_method(graph, 'edge_betweenness', k=0, approx=1) == []
    assert run_attack_method(graph, 'betweenness', k=0, approx=2) == []


def test_plot_event_axes_and_process():
    import matplotlib.pyplot as plt

    graph = nx.path_graph(5)
    for trace in (True, 'graph', 'metrics'):
        events = [tiger.decision(), dict(remove_nodes=[1]), dict(remove_nodes=[2])]
        result = tiger.evaluate(graph, timeline=events, trace=trace)
        ax = result.plot()
        assert ax.get_xlabel() == 'Event' and list(ax.lines[0].get_xdata()) == [0, 1, 2]
        plt.close(ax.figure)
        events = [tiger.start('SIS', infected=[0], transmission=1, recovery=0), tiger.advance(2)]
        result = tiger.evaluate(graph, timeline=events, metrics='process', trace=trace)
        ax = result.plot('process')
        assert ax.get_ylabel() == 'infected count' and list(ax.lines[0].get_ydata()) == [1, 2, 3]
        plt.close(ax.figure)
    result = tiger.simulate(graph, 'SIS', infected=[0], transmission=1, recovery=0, steps=2, trials=1)
    ax = result.plot('process')
    assert list(ax.lines[0].get_ydata()) == [1, 2, 3]
    plt.close(ax.figure)
    result = tiger.evaluate(graph, timeline=events, trace='metrics',
                            metrics={'process': {'measure': 'reachable_pairs'}})
    ax = result.plot('process')
    assert list(ax.lines[0].get_ydata()) == [10, 10, 10]
    plt.close(ax.figure)


def main():
    test_original_pairs_exclude_relays()
    test_start_after_decision()
    test_initial_node_mappings()
    test_competing_probability_replay()
    test_large_exact_scores()
    test_zero_budget_samples()
    test_plot_event_axes_and_process()


if __name__ == '__main__':
    main()
