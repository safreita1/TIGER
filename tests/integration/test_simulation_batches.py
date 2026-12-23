"""Check batched simulations against the public, step-by-step implementation."""

from statistics import fmean
from unittest.mock import patch

import networkx as nx
import numpy as np
import pytest

from graph_tiger import _parallel, simulations
from graph_tiger.attacks import Attack
from graph_tiger.cascading import Cascading, _largest_surviving_component
from graph_tiger.defenses import Defense
from graph_tiger.diffusion import Diffusion
from graph_tiger.influence import Influence


def _check_runs(cls, graph, jobs, **params):
    options = dict(runs=7, steps=5, seed=31, **params)
    serial = cls(graph, **options)
    batched = cls(graph, **options)
    for _ in range(2):
        curves = []
        for _ in range(options['runs']):
            curves.append(serial.run_single_sim())
            serial.reset_simulation()
        expected = [fmean(column) for column in zip(*curves)]
        assert batched.run_simulation(n_jobs=jobs) == expected
        assert batched._run_seed == serial._run_seed
        assert batched.sim_info == serial.sim_info
        assert nx.utils.graphs_equal(batched.graph, serial.graph)
        assert batched.random.getstate() == serial.random.getstate()
        for name in ('rng', '_reset_rng'):
            state = getattr(batched, name).get_state()
            reference = getattr(serial, name).get_state()
            assert all(np.array_equal(a, b) for a, b in zip(state, reference))
    assert batched.run_single_sim() == serial.run_single_sim()
    assert batched.sim_info == serial.sim_info


def test_batched_model_state_and_seeds():
    graph = nx.cycle_graph(12)
    for cls, params in [
            (Diffusion, dict(model='SIS', c=0.25, b=0.4, d=0.3)),
            (Diffusion, dict(model='SIR', c=0.5, b=0.7, d=0.1)),
            (Diffusion, dict(c=0.3, diffusion='min', method='rnd_node', k=2)),
            (Influence, dict(seeds=[0], probability=0.7)),
            (Influence, dict(model='linear_threshold', seeds=[1, 3], threshold=1)),
            (Influence, dict(model='competitive_cascade', message_seeds={'a': [1], 'b': [3]},
                             probability=0.8, tracked_state='a')),
            (Influence, dict(model='voter', initial_state={n: n % 2 for n in graph})),
            (Cascading, dict(attack='rnd_node', k_a=2)),
            (Cascading, dict(model='local_load_sharing', attack='rnd_node', k_a=2)),
            (Attack, dict(attack='rnd_node', defense='id_node', k_d=2)),
            (Defense, dict(attack='rnd_node', k_a=1, defense='add_edge_random', k_d=3))]:
        for jobs in (1, 2):
            _check_runs(cls, graph, jobs, **params)
    assert nx.utils.graphs_equal(graph, nx.cycle_graph(12))


def test_prepared_graph_and_lazy_sparse_matrix():
    graph = nx.path_graph(['a', 3, ('c',), 9])
    original = graph.copy()
    prepared = Diffusion.prepare_graph(graph)
    graph.remove_node(3)
    with patch.object(simulations, 'get_sparse_graph', wraps=simulations.get_sparse_graph) as convert:
        for model in ['SIR', 'SIS']:
            params = dict(model=model, b=0.6, d=0.4, c=0.5, runs=5, steps=6, seed=33)
            model = Diffusion(prepared, **params)
            assert model.run_simulation(n_jobs=2) == Diffusion(original, **params).run_simulation()
        assert not convert.called
        assert np.array_equal(model.sparse_graph.toarray(), nx.to_numpy_array(original))
        assert model.sparse_graph is model.sparse_graph
        assert convert.call_count == 1


def test_exact_curves_and_modified_first_run():
    for graph in [nx.path_graph(19), nx.empty_graph(7), nx.DiGraph([(1, 2), (2, 2), (2, 3)])]:
        for model in ('SIS', 'SIR'):
            options = dict(model=model, b=0.8, d=0.2, c=0.5, runs=11, steps=6, seed=119)
            serial = Diffusion(graph, **options)
            serial.infected = {1}
            serial.vaccinated = {2}
            curves = []
            for _ in range(11):
                curves.append(serial.run_single_sim())
                serial.reset_simulation()
            for jobs in [1, 3]:
                sim = Diffusion(graph, **options)
                sim.infected = {1}
                sim.vaccinated = {2}
                assert sim._run_repetitions(11, jobs) == curves
                sim.reset_simulation()
                assert sim._run_seed == serial._run_seed
    first = Diffusion(nx.path_graph(6), b=1, c=0, d=0, runs=4, steps=1)
    first.infected = {0}
    first.graph.remove_edge(0, 1)
    assert first.run_simulation(n_jobs=2) == [0.25, 0.25]


def test_compact_diffusion_limits_setup_work():
    graph = nx.cycle_graph(60)
    sim = Diffusion(graph, c=0.3, b=0.4, runs=15, steps=3)
    with patch.object(sim, '_edge_arrays', wraps=sim._edge_arrays) as prepare:
        sim.run_simulation(n_jobs=2)
        assert prepare.call_count == 1
    assert list(sim.sim_info) == [0]
    sim.run_single_sim()
    assert list(sim.sim_info) == [0, 1, 2, 3]
    for jobs in (1, 3):
        one = Diffusion(graph, runs=1, steps=0, seed=5)
        assert one.run_simulation(n_jobs=jobs) == [60]


def test_surviving_components_and_graph_edits():
    graph = nx.disjoint_union(nx.path_graph(4), nx.cycle_graph(3))
    for mask in range(2 ** len(graph)):
        nodes = {n for n in graph if mask & (1 << n)}
        reference = max(map(len, nx.connected_components(graph.subgraph(nodes))), default=0)
        assert _largest_surviving_component(graph, nodes.copy()) == reference
    for model in ['crucitti', 'local_load_sharing']:
        _check_runs(Cascading, nx.cycle_graph(9), 2, model=model, attack='rnd_node',
                    k_a=1, defense='add_edge_random', k_d=1)
    for model in ['motter_lai', 'legacy_redistribution']:
        _check_runs(Cascading, nx.cycle_graph(9), 2, model=model, attack='rnd_edge', k_a=1)


def test_simulation_worker_budget():
    graph = nx.path_graph(8)
    sim = Diffusion(graph, runs=7, steps=3, seed=5, n_jobs='auto')
    with patch('joblib.Parallel', side_effect=AssertionError('unexpected pool')):
        assert sim.run_simulation() == Diffusion(graph, runs=7, steps=3, seed=5).run_simulation()
    with patch('joblib.cpu_count', return_value=8):
        assert _parallel.simulation_workers('auto', 'cpu', graph, 4, 10000000) == 4
        assert _parallel.simulation_workers(2, 'cpu', graph, 4, 3) == 2
    with pytest.raises(ValueError, match='cpu'):
        sim = Diffusion(graph, n_jobs='auto', backend='gpu')


def test_model_aware_workers_and_batch_dispatch():
    graph = nx.barabasi_albert_graph(120, 4, seed=17)
    with patch('joblib.cpu_count', return_value=12):
        def budget(model):
            return _parallel.simulation_workers('auto', 'cpu', graph, 16, 4, model, 12)

        assert budget('voter') == budget('SIR') == 1
        assert 1 < budget('motter_lai') < budget('crucitti') <= 12
        assert _parallel.simulation_workers(4, 'cpu', graph, 16, 4, 'voter') == 4
        medium = nx.barabasi_albert_graph(1000, 4, seed=17)
        assert _parallel.simulation_workers('auto', 'cpu', medium, 32, 20, 'SIR') == 8
        assert _parallel.simulation_workers('auto', 'cpu', medium, 32, 20, 'voter') == 1
        assert _parallel.simulation_workers('auto', 'cpu', medium, 32, 200, 'SIR') == 12

    from threadpoolctl import threadpool_info

    def task(i):
        assert _parallel.workers(2) == 1
        assert all(pool['num_threads'] == 1 for pool in threadpool_info())
        return i * 2

    assert _parallel.simulation_batches(task, [2, 1]) == [4, 2]
    with pytest.raises(ZeroDivisionError):
        _parallel.simulation_batches(lambda i: 1 / i, [1, 0])
    assert _parallel.simulation_batches(abs, [-2, 3]) == [2, 3]


def test_prepared_load_cache_and_seed_stream():
    graph = nx.barabasi_albert_graph(24, 3, seed=6)
    prepared = Cascading.prepare_graph(graph)
    options = dict(attack='rnd_node', k_a=1, runs=4, steps=3)
    centrality = nx.betweenness_centrality
    for c in (None, 5):
        with patch.object(nx, 'betweenness_centrality', wraps=centrality) as load:
            first = Cascading(prepared, c=c, seed=3, **options)
            first.capacity_og[0] = -1
            second = Cascading(prepared, c=c, seed=3, r=0.5, **options)
            assert load.call_count == 1
            other = Cascading(prepared, c=c, seed=4, **options)
            assert load.call_count == (1 if c is None else 2)
        direct = Cascading(graph, c=c, seed=3, r=0.5, **options)
        assert second.capacity_og == direct.capacity_og
        assert other.capacity_og == Cascading(graph, c=c, seed=4, **options).capacity_og
        assert second.run_simulation(n_jobs=2) == direct.run_simulation()
        assert second._run_seed == direct._run_seed
    assert nx.utils.graphs_equal(graph, prepared.graph)


def test_prepared_worker_state_and_history():
    graph = nx.barabasi_albert_graph(20, 3, seed=13)
    prepared = Attack.prepare_graph(graph)
    for cls, opts in [(Attack, dict(attack='rnd_node')),
                      (Defense, dict(attack='rnd_node', k_a=2, defense='add_edge_random', k_d=2)),
                      (Influence, dict(seeds=[1], probability=0.5)),
                      (Cascading, dict(model='legacy_redistribution', attack='rnd_node', k_a=1))]:
        options = dict(runs=5, steps=4, seed=19, **opts)
        serial = cls(graph, **options)
        parallel = cls(prepared, **options)
        template = parallel._batch_template()
        assert template._prepared is None
        assert template.graph is template.graph_og
        assert getattr(template, 'graph_', None) is None
        assert parallel._prepared is prepared
        for _ in range(2):
            assert parallel.run_simulation(n_jobs=3) == serial.run_simulation()
            assert parallel.sim_info == serial.sim_info
            assert parallel._run_seed == serial._run_seed
    assert nx.utils.graphs_equal(graph, prepared.graph)


def test_dispatch_complete_bounded_windows():
    from joblib import Parallel

    with patch('joblib.Parallel', wraps=Parallel) as parallel:
        assert list(_parallel.ordered(abs, range(-9, 0), 2)) == [(i, -i) for i in range(-9, 0)]
    assert parallel.call_count == 2
    assert all(call[1]['pre_dispatch'] == 'all' for call in parallel.call_args_list)


def test_repeated_single_runs_continue_the_same_stream():
    graph = nx.cycle_graph(10)
    for cls, options in [(Diffusion, dict(model='SIS', c=.4, b=.4, d=.3)),
                         (Diffusion, dict(model='SIR', c=.4, b=.4, d=.3)),
                         (Influence, dict(seeds=[0], probability=.7)),
                         (Influence, dict(model='competitive_cascade', probability=.8,
                                          message_seeds={1: [0], 2: [4]})),
                         (Influence, dict(model='voter', initial_state={n: n % 2 for n in graph}))]:
        for seed in [5, 11, 29]:
            full = cls(graph, steps=6, seed=seed, **options).run_single_sim()
            split = cls(graph, steps=3, seed=seed, **options)
            assert split.run_single_sim() == full[:4]
            assert split.run_single_sim() == full[3:], (options, seed)


def test_partial_diffusion_before_parallel_batch():
    graph = nx.cycle_graph(10)
    options = dict(model='SIS', c=.4, b=.4, d=.3, seed=11)
    continued = Diffusion(graph, steps=6, **options).run_single_sim()[3:]
    for jobs in [1, 2]:
        model = Diffusion(graph, steps=3, runs=3, **options)
        model.run_single_sim()
        reference = Diffusion(graph, steps=3, **options)
        curves = [continued]
        for _ in range(2):
            reference.reset_simulation()
            curves.append(reference.run_single_sim())
        assert model.run_simulation(n_jobs=jobs) == [fmean(column) for column in zip(*curves)]


def test_auto_worker_limits_across_processes():
    graph = nx.path_graph(1000)
    with patch('joblib.cpu_count', return_value=12):
        for name, expected in [('Attack', 12), ('Defense', 12), ('legacy_redistribution', 8),
                               ('local_load_sharing', 8), ('independent_cascade', 1),
                               ('linear_threshold', 1), ('competitive_cascade', 1)]:
            jobs = _parallel.simulation_workers('auto', 'cpu', graph, 20, 10, name)
            assert jobs == expected
            assert _parallel.simulation_workers('auto', 'cpu', graph, 4, 1000, name) == 4


def test_worker_fallback_preserves_run_state():
    graph = nx.path_graph(9)
    options = dict(steps=3, runs=4, seed=13, attack='rnd_node', k_a=1)
    serial = Cascading(graph, model='crucitti', **options)
    batched = Cascading(graph, model='crucitti', **options)
    with patch('joblib._parallel_backends.LokyBackend.effective_n_jobs', return_value=1):
        assert batched.run_simulation(n_jobs=2) == serial.run_simulation()
    assert batched._run_seed == serial._run_seed
    assert batched.run_single_sim() == serial.run_single_sim()


def test_prepared_sampling_requires_seed_for_reuse():
    graph = nx.cycle_graph(10)
    prepared = Cascading.prepare_graph(graph)
    with patch.object(nx, 'betweenness_centrality', wraps=nx.betweenness_centrality) as load:
        for _ in range(2):
            Cascading(prepared, c=4, seed=None, attack=None)
        assert load.call_count == 2 and prepared.cascade_load is None


def test_simulation_hooks_keep_history_and_reject_inconsistent_lengths():
    model = Attack(nx.path_graph(6), attack='id_node', runs=2, steps=1)
    with patch.object(model, 'run_single_sim', side_effect=[[6, 5], [6]]):
        assert model._history_mode() == 'all'
        with pytest.raises(ValueError, match='timeline lengths'):
            model.run_simulation()
    assert model._record_history


def test_headless_models_skip_plot_directories():
    graph = nx.path_graph(6)
    for model in [Attack, Defense]:
        params = dict(steps=2, runs=1, seed=5)
        expected = model(graph, **params).run_single_sim()
        with patch('os.makedirs') as mkdir:
            assert model(graph, _prepare_plots=False, **params).run_single_sim() == expected
            mkdir.assert_not_called()


def main():
    test_headless_models_skip_plot_directories()
    test_auto_worker_limits_across_processes()
    test_worker_fallback_preserves_run_state()
    test_prepared_sampling_requires_seed_for_reuse()
    test_simulation_hooks_keep_history_and_reject_inconsistent_lengths()
    test_repeated_single_runs_continue_the_same_stream()
    test_partial_diffusion_before_parallel_batch()
    test_batched_model_state_and_seeds()
    test_prepared_graph_and_lazy_sparse_matrix()
    test_exact_curves_and_modified_first_run()
    test_compact_diffusion_limits_setup_work()
    test_surviving_components_and_graph_edits()
    test_simulation_worker_budget()
    test_model_aware_workers_and_batch_dispatch()
    test_prepared_load_cache_and_seed_stream()
    test_prepared_worker_state_and_history()
    test_dispatch_complete_bounded_windows()


if __name__ == '__main__':
    main()
