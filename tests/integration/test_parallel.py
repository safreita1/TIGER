import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from unittest.mock import patch

import networkx as nx
import numpy as np
import pytest
from scipy.linalg import expm
from threadpoolctl import threadpool_info, threadpool_limits

from graph_tiger import _parallel
from graph_tiger.attacks import Attack
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense, get_defense_category, get_defense_methods
from graph_tiger.diffusion import Diffusion
from graph_tiger.evaluation import evaluate
from graph_tiger.influence import Influence
from graph_tiger.measures import run_measure
from graph_tiger.optimization import optimize
from graph_tiger.structure import alternative_betweenness


_THREAD_ENV = dict(OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')


def _worker_pid():
    for pool in threadpool_info():
        assert pool['num_threads'] == 1, pool
    assert os.environ['OPENBLAS_NUM_THREADS'] == '1'
    return os.getpid()


def _check_threads(graph):
    # Exercise SciPy before inspecting the loaded numerical libraries.
    value = run_measure(graph, 'effective_resistance', raw=True)
    assert abs(value - (len(graph) ** 3 - len(graph)) / 6) < 1e-9
    return _worker_pid()


def test_native_worker_limits():
    from ..experiments.robustness import scalability_experiments as sweep

    measure_time = sweep.measure_time

    def timed(graph, measure, timeout):
        size, seconds = measure_time(graph, measure, timeout)
        assert seconds is not None
        return size, _worker_pid()

    def serial(graph):
        assert threadpool_info() == before
        return os.getpid()

    graphs = [nx.watts_strogatz_graph(n, 6, 0.12, seed=53) for n in [130, 132]]
    with patch.dict(os.environ, _THREAD_ENV), threadpool_limits(limits=4):
        before = threadpool_info()
        for jobs in [1, 2]:
            # A single trial stays in the caller even when more workers are available.
            assert evaluate(graphs[0], metrics=serial, n_jobs=jobs)['scores']['serial'] == os.getpid()
        result = evaluate(nx.path_graph(5), metrics=_check_threads, n_jobs=2, trials=2)
        assert all(t['scores']['_check_threads'] != os.getpid() for t in result['cases'][0]['trials'])
        with patch.object(sweep, 'measure_time', timed):
            for measure in ['natural_connectivity_approx', 'spectral_scaling', 'number_spanning_trees']:
                pids = sweep.parallelize_evaluation(graphs, measure, 10, n_jobs=2)
                assert len(pids) == 2 and os.getpid() not in pids
        assert os.environ['OPENBLAS_NUM_THREADS'] == '4'
        assert threadpool_info() == before


def test_reproduction_worker_limits():
    # Fork inherits the loaded library. Spawn reads the environment.
    with patch.dict(os.environ, _THREAD_ENV), threadpool_limits(limits=4):
        before = threadpool_info()
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn'),
                                 initializer=_parallel.init_worker) as pool:
            assert pool.submit(_check_threads, nx.path_graph(4)).result() != os.getpid()
        assert os.environ['OPENBLAS_NUM_THREADS'] == '4'
        assert threadpool_info() == before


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


def test_independent_trace_events():
    graph = nx.path_graph(4)
    positions = np.array([.1, .2])
    case = {'timeline': [{'remove_nodes': [1]}, {'set_nodes': [(0, {'pos': positions})]},
                         {'start': 'SIS', 'infected': [0]}, {'advance': 2}]}
    for jobs in (1, 2):
        report = evaluate(graph, scenarios=case, trials=8, n_jobs=jobs, trace=True)
        histories = [run['trace'] for run in report['cases'][0]['trials']]
        histories[0][0]['event']['remove_nodes'].clear()
        histories[0][1]['event']['set_nodes'][0][1]['pos'][0] = 7
        histories[0][-1]['event']['advance'] = 42
        assert positions[0] == .1
        assert all(h[1]['event']['set_nodes'][0][1]['pos'][0] == .1 for h in histories[1:])
        assert all(history[0]['event']['remove_nodes'] == [1] for history in histories[1:])
        assert histories[0][-2]['event']['advance'] == 2
        assert case['timeline'][0]['remove_nodes'] == [1]


def test_parallel_traces_keep_node_labels():
    nodes = [object() for _ in range(4)]
    graph = nx.path_graph(nodes)
    report = evaluate(graph, scenarios={'remove_nodes': [nodes[0]]}, trials=2, n_jobs=2, trace='graph')
    for trial in report['cases'][0]['trials']:
        point = trial['trace'][-1]
        assert point['failed'] == [nodes[0]]
        assert list(point['graph']) == nodes[1:]

    relay = object()
    add = {'actions': [dict(relays=[relay], added=[(nodes[0], relay)])]}
    for plan, case in [(add, None), (None, {'timeline': [add]})]:
        report = evaluate(graph, plan, scenarios=case, trials=2, n_jobs=2, trace='graph')
        for trial in report['cases'][0]['trials']:
            assert trial['trace'][-1]['graph'].has_edge(nodes[0], relay)

    sim = Attack(graph, runs=2, steps=1, attack='id_edge', _prepare_plots=False)
    sim.run_simulation(n_jobs=2)
    assert graph.has_edge(*sim.sim_info[1]['failed_edges'][0])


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


def test_line_graph_attacks_with_string_labels():
    graph = nx.relabel_nodes(nx.star_graph(12), lambda v: 'port-{}'.format(v))
    for method in ['deg_line_edge', 'pr_line_edge', 'eig_line_edge', 'ns_line_edge']:
        scenario = {'timeline': [{'attack': method, 'budget': 2}]}
        options = dict(scenarios=scenario, trace=True, trials=3, seed=17)
        assert evaluate(graph, n_jobs=2, **options) == evaluate(graph, **options)


def test_seeded_defenses_with_string_labels():
    graph = nx.relabel_nodes(nx.barbell_graph(4, 4), lambda v: 'station-{}'.format(v))
    for method in ['add_edge_random', 'add_edge_deg', 'rewire_edge_random_neighbor']:
        scenario = {'timeline': [{'defense': method, 'budget': 2}]}
        options = dict(scenarios=scenario, metrics='average_inverse_distance',
                       trace=True, trials=5, seed=17)
        assert evaluate(graph, n_jobs=2, **options) == evaluate(graph, **options)

    prepared = Defense.prepare_graph(graph)
    params = dict(runs=7, steps=3, seed=59, attack='rnd_node', k_a=1,
                  defense='add_edge_random', k_d=3)
    assert Defense(prepared, **params).run_simulation(2) == Defense(prepared, **params).run_simulation()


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


def _replay_policies():
    graph = nx.barbell_graph(4, 4)
    labels = {v: ('port', v) if v % 2 else 'station-{}'.format(v) for v in graph}
    graph = nx.relabel_nodes(graph, labels)
    attacks = ['deg_line_edge', 'pr_line_edge', 'eig_line_edge', 'ns_line_edge']
    cases = [[{'attack': method, 'budget': 2}] for method in attacks]
    cases.extend([{'defense': method, 'budget': 2}] for method in get_defense_methods()
                 if get_defense_category(method) == 'edge')
    cases.append([{'attack': 'rnd_node'}, {'defense': 'add_edge_random', 'budget': 3}])
    for events in cases:
        result = evaluate(graph, scenarios={'timeline': events}, metrics='reachable_pairs',
                          seed=17, trace=True, trials=3)
        print(result['cases'][0]['trials'])


def test_replay_across_hash_seeds():
    command = [sys.executable, '-c', f'from {__spec__.name} import _replay_policies; _replay_policies()']
    first, second = [subprocess.check_output(command, env=dict(os.environ, PYTHONHASHSEED=seed))
                     for seed in ['1', '29']]
    assert first and first == second


def test_worker_initialization_limits_loaded_and_late_libraries():
    before = threadpool_info()
    with patch.dict(os.environ, _THREAD_ENV), threadpool_limits(limits=4):
        _parallel.init_worker()
        assert _worker_pid() == os.getpid()
        for name in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
            assert os.environ[name] == '1'
    assert threadpool_info() == before


def test_alternative_paths_preserve_mixed_labels_in_single_batch():
    graph = nx.path_graph([0, 'stop', (2, 3)])
    expected = {0: 0., 'stop': 1., (2, 3): 0.}
    assert alternative_betweenness(graph, k=1, n_jobs=2) == expected
    # The one sampled pair joins the endpoints and represents all three pairs.
    expected['stop'] = 3.
    assert alternative_betweenness(graph, k=1, q=1, seed=0, n_jobs=2) == expected


def test_timeline_does_not_need_a_plot_directory():
    # A reused worker can outlive the temporary directory of an earlier call.
    graph = nx.path_graph(3)
    for start in [{'start': 'SIS', 'infected': [0], 'b': 1, 'd': 0},
                  {'start': 'independent_cascade', 'seeds': [0], 'probability': 1},
                  {'start': 'local_load_sharing'}]:
        case = {'timeline': [start, {'advance': 1}]}
        with patch('os.getcwd', side_effect=FileNotFoundError):
            result = evaluate(graph, scenarios=case, metrics='reachable_pairs', seed=17)
        assert result['scores']['reachable_pairs'] == 3


def test_recovery_after_worker_error():
    graph = nx.path_graph(8)
    parent = os.getpid()

    def fail(g):
        assert os.getpid() != parent
        raise RuntimeError('trial failed')

    with pytest.raises(RuntimeError, match='trial failed'):
        evaluate(graph, metrics=fail, trials=3, n_jobs=2)
    options = dict(trials=4, scenarios={'timeline': [{'attack': 'rnd_node'}]},
                   metrics='reachable_pairs', seed=23, trace=True)
    assert evaluate(graph, n_jobs=2, **options) == evaluate(graph, **options)


def main():
    test_independent_trace_events()
    test_parallel_traces_keep_node_labels()
    test_timeline_does_not_need_a_plot_directory()
    test_recovery_after_worker_error()
    test_worker_initialization_limits_loaded_and_late_libraries()
    test_alternative_paths_preserve_mixed_labels_in_single_batch()
    test_replay_across_hash_seeds()
    test_native_worker_limits()
    test_reproduction_worker_limits()
    test_scenario_trial_order_and_nested_calls()
    test_ordered_candidates_and_search_limits()
    test_parallel_alternative_paths()
    test_repeated_simulation_streams()
    test_line_graph_attacks_with_string_labels()
    test_seeded_defenses_with_string_labels()
    test_constructor_setting_and_first_run_figures()
    test_worker_settings_and_errors()


if __name__ == '__main__':
    main()
