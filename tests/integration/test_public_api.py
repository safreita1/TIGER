"""Public shortcuts preserve the behavior of the underlying experiments."""

from copy import deepcopy
import math

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.attacks import Attack, get_node_id, run_attack_method
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import add_edge_degree, run_defense_method
from graph_tiger.diffusion import Diffusion
from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures
from graph_tiger.graphs import erdos_reyni
from graph_tiger.indices import natural_bounds
from graph_tiger.influence import Influence
from graph_tiger.measures import run_measure
from graph_tiger.optimization import optimize


def test_numeric_inputs():
    graph = nx.path_graph(4)
    for flag in (True, False, np.bool_(True)):
        for call in (lambda: run_attack_method(graph, 'degree', k=flag),
                     lambda: get_node_id(graph, k=flag),
                     lambda: add_edge_degree(graph, k=flag),
                     lambda: erdos_reyni(4, seed=flag),
                     lambda: Cascading(graph, model='local_load_sharing', initial_failures=[], beta=flag),
                     lambda: run_defense_method(graph, 'degree', k=flag),
                     lambda: optimize(graph, 'add_edge', flag, 'reachable_pairs', 'maximize'),
                     lambda: evaluate(graph, trials=flag),
                     lambda: evaluate(graph, seed=flag),
                     lambda: evaluate(graph, scenarios={'timeline': [dict(attack='degree', budget=flag)]}),
                     lambda: evaluate(graph, plan={'actions': [{'removed_nodes': [0], 'cost': flag}]}),
                     lambda: sample_failures(graph, count=flag),
                     lambda: sample_failures(graph, probability=flag),
                     lambda: natural_bounds(graph, k=flag),
                     lambda: tiger.load_graph('ER', n=4, seed=flag),
                     lambda: Influence(graph, probability=flag),
                     lambda: Diffusion(graph, b=flag),
                     lambda: Attack(graph, seed=flag),
                     lambda: run_measure(graph, 'diameter', seed=flag)):
            with np.testing.assert_raises((ValueError, TypeError)):
                call()
    for threshold in (1.5, True):
        with np.testing.assert_raises((ValueError, TypeError)):
            run_attack_method(graph, 'degree', min_gpu_nodes=threshold)
    assert run_attack_method(graph, 'degree', k=np.int64(1), recalculate=True) == [1]
    assert run_measure(graph, 'degree', normalized=True, node=1) == 2/3


def test_measure_and_discovery():
    graph = tiger.load_graph('p4')
    assert tiger.measure(graph, 'average_distance') == 5/3
    assert run_measure(graph, 'average_distance') == 1.67
    assert tiger.measure(graph, {'degree': {'node': 1}}) == 2
    split = nx.empty_graph(3)
    with np.testing.assert_raises(nx.NetworkXException):
        tiger.measure(split, 'average_distance')
    assert tiger.measure(split, 'average_distance', errors='coerce') is None
    with np.testing.assert_raises((ValueError, TypeError)):
        tiger.measure(graph, 'degree', mistake=True, errors='coerce')
    for getter, key in [(tiger.get_measures, 'degree'), (tiger.get_attacks, 'degree'),
                        (tiger.get_defenses, 'netgel'), (tiger.get_simulations, 'SIR'),
                        (tiger.get_generators, 'BA'), (tiger.get_datasets, 'karate')]:
        keys = getter()
        assert isinstance(keys, list) and key in keys
    assert 'netshield' not in tiger.get_attacks(graph=nx.DiGraph(graph))


def test_replay_and_overrides():
    graph = nx.path_graph(4)
    case = {'remove_nodes': [1]}
    plan = tiger.optimize(graph, 'add_edge', 1, maximize='reachable_pairs', scenarios=case)
    assert plan['before'] == 1 and plan['after'] == 3
    case['remove_nodes'].clear()
    assert tiger.evaluate(graph, plan).scores == {'reachable_pairs': 3}
    assert tiger.evaluate(graph, plan, scenarios=None).scores == {'reachable_pairs': 6}
    assert tiger.evaluate(graph, plan, metrics='component_count').scores == {'component_count': 1}
    assert evaluate(graph, plan)['scores'] == {'largest_connected_component': 4}
    assert tiger.optimize(graph, 'remove_edge', 1, minimize='reachable_pairs')['after'] == 2
    for opts in [{}, dict(maximize='diameter', minimize='diameter'),
                 dict(minimize='diameter', direction='maximize')]:
        with np.testing.assert_raises((TypeError, ValueError)):
            tiger.optimize(graph, 'add_edge', 1, **opts)
    plan = tiger.optimize(graph, 'add_edge', 1, maximize=lambda g: g.number_of_edges())
    assert list(tiger.evaluate(graph, plan).scores.values()) == [4]


def test_labels_and_results():
    graph = nx.DiGraph([(0, 1), (2, 1), (1, 0)])
    metrics = {'incoming': dict(measure='degree', node=1, direction='in'),
               'outgoing': dict(measure='degree', node=1, direction='out')}
    original = deepcopy(metrics)
    report = tiger.evaluate(graph, metrics=metrics, trace='graph', trials=2,
                            scenarios={'timeline': [tiger.attack('degree', budget=1, direction='out')]})
    assert metrics == original
    assert report.scores == report['scores'] == {'incoming': 1, 'outgoing': 0}
    assert report.standard_error == {'incoming': 0, 'outgoing': 0}
    with np.testing.assert_raises(ValueError):
        report.history()
    assert set(report.graph(trial=0)) == {1, 2}
    assert report.history(trial=1)[-1]['failed'] == [0]
    assert len(graph) == 3
    with np.testing.assert_raises(ValueError):
        tiger.evaluate(graph, metrics={'pagerank': dict(measure='degree', node=1)})


def test_simulation_and_events():
    graph = nx.path_graph(4)
    sim = tiger.simulate(graph, 'SIS', transmission=0, recovery=1, initial_fraction=.5, trials=2, steps=2)
    assert sim.history() == [2, 0, 0]
    assert sim.scores['infected_count'] == 0
    assert Diffusion(graph, b=0, d=1, c=.5, runs=2, steps=2).run_simulation() == sim.history()
    with np.testing.assert_raises((TypeError, ValueError)):
        Diffusion(graph, b=.1, transmission=.2)
    steps = [tiger.defend('degree'), tiger.attack('degree'),
             tiger.start('SIR', infected=[0], transmission=1, recovery=0), tiger.advance(2)]
    report = tiger.evaluate(graph, scenarios={'timeline': steps}, metrics='infected_count', trace=True)
    assert report.scores['infected_count'] == 3
    assert report.history()[1]['blocked'] == [1]
    assert tiger.simulate(graph, 'attack', attack='degree', steps=1,
                          trials=1, metric='reachable_pairs').history() == [6, 1]
    assert math.isclose(tiger.measure(graph, 'average_inverse_distance'), 13/18)


def test_simulation_registry_and_plots():
    import matplotlib.pyplot as plt

    graph = nx.cycle_graph(12)
    settings = dict(independent_cascade=dict(seeds=[0]), linear_threshold=dict(seeds=[0], threshold=.4),
                    competitive_cascade=dict(message_seeds={1: [0], 2: [1]}),
                    voter=dict(initial_state={v: v % 2 for v in graph}),
                    defense=dict(attack_budget=1, defense='degree', defense_budget=1))
    for name in tiger.get_simulations():
        report = tiger.simulate(graph, name, trials=2, steps=2, seed=4, **settings.get(name, {}))
        assert len(report.history()) == 3
        assert list(report.scores.values()) == [report.history()[-1]]
    figure, ax = plt.subplots()
    try:
        assert report.plot(ax=ax) is ax
        assert list(ax.lines[0].get_ydata()) == report.history()
        report = tiger.evaluate(graph, timeline=[tiger.start('SIS', infected=[0], transmission=1,
                                                            recovery=0), tiger.advance(2)], trace=True)
        report.plot('infected_count', ax=ax)
        assert list(ax.lines[1].get_ydata()) == [1, 3, 5]
    finally:
        plt.close(figure)
    with np.testing.assert_raises((TypeError, ValueError)):
        tiger.simulate(graph, 'motter_lai', initial_fraction=.25)


def test_simulation_units_and_precision():
    graph = nx.path_graph(4)
    for model, key, value, settings in [
            ('SIS', 'infected_fraction', .5, dict(initial_fraction=.5, transmission=0, recovery=0)),
            ('SIR', 'recovered_fraction', 1, dict(initial_fraction=1, recovery=1)),
            ('independent_cascade', 'active_fraction', .25, dict(seeds=[0], probability=0))]:
        report = tiger.simulate(graph, model, steps=1, normalized=True, trials=1, **settings)
        assert report.scores == {key: value}
    name = 'average_inverse_distance'
    for raw in (True, False):
        report = tiger.simulate(graph, 'attack', metric={name: {'raw': raw}}, attack_budget=1, trials=1)
        assert math.isclose(report.history()[0], 13/18 if raw else .72)
        assert math.isclose(report.scores[name], 1/3 if raw else .33)


def test_stochastic_replay():
    graph = nx.path_graph(5)
    cases = [dict(timeline=[dict(decision='install'), tiger.start('SIS', infected=[v], transmission=.5,
                                                                 recovery=.2), tiger.advance(3)])
             for v in (0, 4)]
    plan = tiger.optimize(graph, 'add_edge', 1, maximize='infected_count', scenarios=cases,
                          trials=3, seed=42)
    result = tiger.evaluate(graph, plan, trace=True)
    assert result.scores['infected_count'] == plan['after']
    with np.testing.assert_raises(ValueError):
        result.history()
    assert result.history(case=1, trial=2)[-1]['time'] == 3
    with np.testing.assert_raises(ValueError):
        result.graph(case=0, trial=0)
    assert result['cases'] == tiger.evaluate(graph, plan, trace=True, n_jobs=2)['cases']


def main():
    test_numeric_inputs()
    test_measure_and_discovery()
    test_replay_and_overrides()
    test_labels_and_results()
    test_simulation_and_events()
    test_simulation_registry_and_plots()
    test_simulation_units_and_precision()
    test_stochastic_replay()


if __name__ == '__main__':
    main()
