import os

import networkx as nx
import numpy as np
import pytest
from scipy.linalg import expm

from graph_tiger.attacks import Attack
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense
from graph_tiger.diffusion import Diffusion
from graph_tiger.evaluation import evaluate
from graph_tiger.influence import Influence
from graph_tiger.optimization import optimize
from graph_tiger.structure import alternative_betweenness


def test_scenario_trial_order_and_nested_calls():
    graph = nx.path_graph(12)
    events = [{'start': 'SIS', 'infected': [0, 5], 'b': 0.4, 'd': 0.2}, {'advance': 6}]
    cases = [{'timeline': events}, {'timeline': events[:-1] + [{'advance': 2}], 'weight': 3}]
    options = dict(metrics=['infected_count', 'observations'], scenarios=cases, aggregate='mean',
                   reducers={'observations': lambda history: len(history)}, trials=5, trace=True, seed=29)
    report = evaluate(graph, **options)
    assert evaluate(graph, n_jobs=2, **options) == report
    assert len({run['seed'] for case in report['cases'] for run in case['trials']}) == 10

    def worker(g):
        pid = os.getpid()
        inner = evaluate(g, metrics=lambda h: os.getpid(), trials=2, n_jobs=2)
        assert inner['scores']['<lambda>'] == pid
        return pid

    result = evaluate(graph, metrics=worker, trials=4, n_jobs=2)
    assert all(run['scores']['worker'] != os.getpid() for run in result['cases'][0]['trials'])


def test_ordered_candidates_and_search_limits():
    graph = nx.path_graph(7)
    original = graph.copy()
    for method, solver in [('greedy', None), ('ranked', None), ('joint', None),
                           ('joint', 'beam'), ('miobi', None)]:
        options = dict(action='add_edge', budget=2, direction='maximize', method=method,
                       objective='natural_connectivity' if method == 'miobi' else 'largest_connected_component',
                       seed=15, solver=solver, spend='exact')
        serial = optimize(graph, **options)
        parallel = optimize(graph, n_jobs=2, **options)
        if method == 'miobi':
            # BLAS thread counts can change the last digits of eigenvalues.
            # Check both scores independently using the matrix exponential.
            edited = graph.copy()
            for move in serial['actions']:
                edited.add_edges_from(move['added'])
            target = np.log(np.trace(expm(nx.to_numpy_array(edited))) / len(edited))
            assert abs(parallel['after'] - serial['after']) < 1e-14
            for plan in [serial, parallel]:
                assert abs(plan.pop('after') - target) < 1e-12
        assert parallel == serial
    options = dict(action='portfolio', budget=2, direction='maximize', method='joint',
                   candidates=[{'added': [(0, 3)]}, {'added': [(0, 6)], 'cost': 2},
                               {'added': [(3, 6)]}], scenarios=[{}, {'remove_nodes': [2]}],
                   aggregate='mean', objective='reachable_pairs', seed=7,
                   floors={'largest_connected_component': 6}, spend='exact')
    assert optimize(graph, n_jobs=2, **options) == optimize(graph, **options)
    options = dict(action='remove_node', budget=2, direction='minimize', spend='exact',
                   objective=lambda g: len(g) if 0 in g else None, seed=33)
    result = optimize(graph, n_jobs=2, **options)
    assert result == optimize(graph, **options)
    assert result['metadata']['skipped'] == 2
    protected = dict(action='remove_edge', budget=1, direction='minimize', connectivity='require',
                     objective='largest_connected_component', seed=8)
    assert optimize(graph, n_jobs=2, **protected) == optimize(graph, **protected)
    with pytest.raises(ValueError, match='max_evaluations'):
        optimize(graph, n_jobs=2, max_evaluations=7, **options)
    assert nx.utils.graphs_equal(graph, original)


def test_parallel_alternative_paths():
    graph = nx.disjoint_union(nx.cycle_graph(7), nx.path_graph(3))
    graph = nx.relabel_nodes(graph, {1: 'A', 3: (3, 4)})
    for q in [None, 19, 1]:
        for target in [{}, {'node': 'A'}, {'edge': ((3, 4), 2)}]:
            options = dict(k=3, q=q, seed=5, **target)
            assert alternative_betweenness(graph, n_jobs=2, **options) == alternative_betweenness(graph, **options)
    labels = nx.path_graph([object() for _ in range(4)])
    assert alternative_betweenness(labels, k=1, n_jobs=2) == alternative_betweenness(labels, k=1)
    metric = 'alternative_betweenness'
    options = dict(metrics=metric, measure_options={metric: dict(node='A', k=3, q=18)}, seed=4)
    assert evaluate(graph, n_jobs=2, **options) == evaluate(graph, **options)


def test_repeated_simulation_streams():
    graph = nx.cycle_graph(10)
    for cls, params in [(Diffusion, dict(b=0.4, d=0.2, c=0.3)), (Influence, dict(seeds=[1], probability=0.5)),
                        (Attack, dict(attack='rnd_node')), (Defense, dict(defense='add_edge_random')),
                        (Cascading, dict(attack='rnd_node', k_a=1))]:
        first = cls(graph, runs=4, steps=3, seed=17, **params)
        second = cls(graph, runs=4, steps=3, seed=17, **params)
        for _ in range(2):
            assert first.run_simulation() == second.run_simulation(n_jobs=2)
            assert first._run_seed == second._run_seed
            assert first.sim_info == second.sim_info
        assert first.run_single_sim() == second.run_single_sim()
    assert nx.utils.graphs_equal(graph, nx.cycle_graph(10))


def test_constructor_setting_and_first_run_figures():
    graph = nx.path_graph(8)
    options = dict(runs=5, steps=4, seed=23, b=0.4, d=0.2, c=0.25)
    serial = Diffusion(graph, **options)
    parallel = Diffusion(graph, n_jobs=2, **options)
    calls = []
    parallel.prm['plot_transition'] = True
    parallel.plot_graph_transition = lambda history: calls.append((os.getpid(), len(history)))
    assert parallel.run_simulation() == serial.run_simulation()
    assert calls == [(os.getpid(), 5)]
    assert parallel.run_simulation(n_jobs=1) == serial.run_simulation()
    assert parallel._run_seed == serial._run_seed
    with pytest.raises(ValueError, match='n_jobs'):
        Diffusion(graph, n_jobs=0)
    with pytest.raises(ValueError, match='n_jobs'):
        parallel.run_simulation(n_jobs=-2)


def test_worker_settings_and_errors():
    graph = nx.path_graph(5)
    for jobs in [True, False, 0, -2, 1.5, '2', None]:
        with pytest.raises(ValueError, match='n_jobs'):
            evaluate(graph, n_jobs=jobs)
        with pytest.raises(ValueError, match='n_jobs'):
            optimize(graph, 'remove_edge', 0, 'diameter', 'minimize', n_jobs=jobs)
        with pytest.raises(ValueError, match='n_jobs'):
            alternative_betweenness(graph, k=2, n_jobs=jobs)
    assert evaluate(graph, seed=4, trials=2, n_jobs=-1) == evaluate(graph, seed=4, trials=2)
    with pytest.raises(ValueError, match='cpu'):
        evaluate(graph, trials=2, backend='gpu', n_jobs=2)
    with pytest.raises(ValueError, match='top level'):
        evaluate(graph, measure_options={'alternative_betweenness': {'k': 2, 'node': 0, 'n_jobs': 2}})
    with pytest.raises(ValueError, match='unknown'):
        evaluate(graph, metrics='unknown_metric', trials=2, n_jobs=2)


def main():
    test_scenario_trial_order_and_nested_calls()
    test_ordered_candidates_and_search_limits()
    test_parallel_alternative_paths()
    test_repeated_simulation_streams()
    test_constructor_setting_and_first_run_figures()
    test_worker_settings_and_errors()


if __name__ == '__main__':
    main()
