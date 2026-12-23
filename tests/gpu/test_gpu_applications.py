import networkx as nx
import pytest

from graph_tiger.attacks import run_attack_method
from graph_tiger.attacks import Attack
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense, run_defense_method
from graph_tiger.diffusion import Diffusion
from graph_tiger.influence import Influence
from graph_tiger.measures import run_measure
from graph_tiger.utils import gpu_available, networkx_gpu_status


@pytest.mark.parametrize('model', ['SIS', 'SIR'])
def test_diffusion_cpu_gpu_parity(model):
    if not gpu_available():
        pytest.skip('CUDA device unavailable')
    graph = nx.barabasi_albert_graph(250, 4, seed=17)
    params = {
        'model': model, 'runs': 1, 'steps': 12, 'b': 0.2,
        'd': 0.1, 'c': 0.05, 'seed': 17
    }
    cpu = Diffusion(graph, backend='cpu', **params)
    gpu = Diffusion(graph, backend='gpu', **params)

    assert gpu.run_single_sim() == cpu.run_single_sim()
    assert gpu.infected == cpu.infected
    assert gpu.vaccinated == cpu.vaccinated

    # Fixed starting nodes must also survive resets and the CPU batch path.
    params.pop('c')
    params.update(infected=[0, 4, 12], runs=3, normalized=True)
    cpu = Diffusion(graph, backend='cpu', **params)
    gpu = Diffusion(graph, backend='gpu', **params)
    assert gpu.run_simulation() == cpu.run_simulation()


def test_progressive_influence_cpu_gpu_parity():
    if not gpu_available():
        pytest.skip('CUDA device unavailable')
    graph = nx.barabasi_albert_graph(250, 4, seed=17)
    params = {
        'model': 'independent_cascade', 'seeds': {0},
        'probability': 0.3, 'runs': 1, 'steps': 8, 'seed': 17, '_prepare_plots': False
    }
    cpu = Influence(graph, backend='cpu', **params)
    gpu = Influence(graph, backend='gpu', **params)

    assert gpu.run_single_sim() == cpu.run_single_sim()
    assert gpu.state == cpu.state


def test_linear_threshold_cpu_gpu_parity():
    if not gpu_available():
        pytest.skip('CUDA device unavailable')
    graph = nx.barabasi_albert_graph(250, 4, seed=17)
    params = {
        'model': 'linear_threshold', 'seeds': {0, 1},
        'threshold': 2, 'runs': 1, 'steps': 8,
        'seed': 17
    }
    cpu = Influence(graph, backend='cpu', **params)
    gpu = Influence(graph, backend='gpu', **params)

    assert gpu.run_single_sim() == cpu.run_single_sim()
    assert gpu.state == cpu.state
    assert gpu.influence == pytest.approx(cpu.influence)

    graph = nx.DiGraph()
    graph.add_weighted_edges_from([(0, 3, .1), (0, 1, 1), (0, 2, 1), (1, 3, .2), (2, 3, .7)])
    params.update(seeds={0}, threshold=1, steps=2, edge_fields={'strength': 'weight'})
    for backend in ('cpu', 'gpu'):
        assert Influence(graph, backend=backend, **params).run_single_sim() == [1, 3, 4]

    graph = nx.DiGraph()
    graph.add_weighted_edges_from([(0, 2, 2**53), (1, 2, 1.5)])
    params.update(seeds={0, 1}, threshold=2**53 + 2, steps=1)
    for backend in ('cpu', 'gpu'):
        assert Influence(graph, backend=backend, **params).run_single_sim() == [2, 2]


@pytest.mark.parametrize('tie_break', ['priority', 'random'])
def test_competitive_influence_cpu_gpu_parity(tie_break):
    if not gpu_available():
        pytest.skip('CUDA device unavailable')
    graph = nx.barabasi_albert_graph(250, 4, seed=17)
    params = {
        'model': 'competitive_cascade',
        'message_seeds': {'claim': {0}, 'correction': {1}},
        'probability': 0.3, 'tracked_state': 'correction',
        'tie_break': tie_break,
        'runs': 1, 'steps': 8, 'seed': 17
    }
    if tie_break == 'priority':
        params['priority'] = ['correction', 'claim']
    cpu = Influence(graph, backend='cpu', **params)
    gpu = Influence(graph, backend='gpu', **params)

    assert gpu.run_single_sim() == cpu.run_single_sim()
    assert gpu.state == cpu.state


def test_eigenvector_rankings_on_device():
    if not networkx_gpu_status()['available'] or not gpu_available():
        pytest.skip('CUDA backends unavailable')
    for graph, method, expected in [(nx.graph_atlas(436), 'eig_line_edge', [(3, 6)]),
                                    (nx.path_graph(101), 'eig_node', [50])]:
        assert run_attack_method(graph, method, k=1, backend='gpu') == expected


def test_networkx_centrality_attack_and_defense_parity():
    if not networkx_gpu_status()['available']:
        pytest.skip('nx-cugraph unavailable')
    graph = nx.barabasi_albert_graph(500, 4, seed=17)

    cpu_attack = run_attack_method(
        graph, 'ib_node', 8, approx=50, seed=7, backend='cpu'
    )
    gpu_attack = run_attack_method(
        graph, 'ib_node', 8, approx=50, seed=7, backend='gpu'
    )
    cpu_defense = run_defense_method(
        graph, 'add_edge_pr', 8, backend='cpu'
    )
    gpu_defense = run_defense_method(
        graph, 'add_edge_pr', 8, backend='gpu'
    )

    assert gpu_attack == cpu_attack
    assert gpu_defense == cpu_defense


def test_networkx_approximate_edge_betweenness_parity():
    if not networkx_gpu_status()['available']:
        pytest.skip('nx-cugraph unavailable')
    graph = nx.barabasi_albert_graph(500, 4, seed=17)

    cpu = run_measure(
        graph, 'average_edge_betweenness', k=50,
        seed=7, backend='cpu'
    )
    gpu = run_measure(
        graph, 'average_edge_betweenness', k=50,
        seed=7, backend='gpu'
    )

    assert gpu == pytest.approx(cpu, rel=1e-5, abs=1e-2)


def test_remaining_measure_cpu_gpu_parity():
    if not networkx_gpu_status()['available']:
        pytest.skip('nx-cugraph unavailable')

    graph = nx.barabasi_albert_graph(120, 3, seed=17)
    for measure in [
            'diameter', 'average_distance', 'average_inverse_distance',
            'average_clustering_coefficient', 'largest_connected_component']:
        cpu = run_measure(graph, measure, backend='cpu')
        gpu = run_measure(graph, measure, backend='gpu')
        assert gpu == pytest.approx(cpu)


def test_remaining_measures_flow_through_attack_and_defense():
    if not networkx_gpu_status()['available']:
        pytest.skip('nx-cugraph unavailable')

    graph = nx.barabasi_albert_graph(120, 3, seed=17)
    measures = [
        'diameter', 'average_distance', 'average_inverse_distance',
        'average_clustering_coefficient', 'largest_connected_component'
    ]
    for measure in measures:
        for simulation_type, parameters in [
                (Attack, {'attack': 'id_node', 'steps': 2}),
                (Defense, {
                    'attack': 'id_node', 'k_a': 2,
                    'defense': 'id_node', 'k_d': 1, 'steps': 2
                })]:
            cpu = simulation_type(
                graph, runs=1, robust_measure=measure,
                backend='cpu', seed=17, **parameters
            )
            gpu = simulation_type(
                graph, runs=1, robust_measure=measure,
                backend='gpu', seed=17, **parameters
            )
            assert gpu.run_single_sim() == cpu.run_single_sim()


def test_motter_lai_cpu_gpu_state_parity():
    if not networkx_gpu_status()['available']:
        pytest.skip('nx-cugraph unavailable')
    graph = nx.barabasi_albert_graph(150, 3, seed=17)
    params = {
        'model': 'motter_lai', 'runs': 1, 'steps': 3,
        'r': 0.2, 'k_a': 2, 'attack': 'id_node',
        'c': 150, 'seed': 17
    }
    cpu = Cascading(graph, backend='cpu', **params)
    gpu = Cascading(graph, backend='gpu', **params)

    assert gpu.run_single_sim() == cpu.run_single_sim()
    assert gpu.failed == cpu.failed
    assert gpu.sim_info.keys() == cpu.sim_info.keys()


def test_gpu_backend_rejects_asynchronous_voter_model():
    with pytest.raises(ValueError):
        Influence(
            nx.path_graph(2), model='voter', initial_state={0: 0, 1: 1},
            tracked_state=1, runs=1, steps=1, backend='gpu'
        )


def test_dispatch_after_topology_edits():
    if not networkx_gpu_status()['available']:
        pytest.skip('nx-cugraph unavailable')

    graph = nx.path_graph(4)
    for edit, expected in [(None, 0.), (graph.add_edge, 7 / 12), (graph.remove_edge, 0.)]:
        if edit:
            edit(0, 2)
        for backend in ['cpu', 'gpu', 'auto']:
            value = run_measure(graph, 'average_clustering_coefficient', backend=backend,
                                min_gpu_nodes=0, raw=True)
            assert value == pytest.approx(expected)


def test_edge_field_device_parity():
    if not gpu_available():
        pytest.skip('CUDA device unavailable')
    graph = nx.path_graph(120)
    for u, v in graph.edges:
        graph[u][v].update(flow=(u % 5 + 1) / 5, g=u % 3 + 1, p=u % 4 / 3, weight=20)
    fields = {'strength': 'flow', 'conductance': 'g', 'probability': 'p'}
    for name in ['spectral_radius', 'natural_connectivity', 'algebraic_connectivity', 'effective_resistance']:
        cpu = run_measure(graph, name, edge_fields=fields, backend='cpu', raw=True)
        gpu = run_measure(graph, name, edge_fields=fields, backend='gpu', raw=True)
        assert gpu == pytest.approx(cpu, rel=1e-6)
    for model, options in [('SIS', {'c': .4}), ('SIR', {'c': .4}),
                           ('independent_cascade', {'seeds': {0, 2, 30}}),
                           ('linear_threshold', {'seeds': {1, 2}, 'threshold': .7}),
                           ('competitive_cascade', {'message_seeds': {1: [3], 2: [6]}})]:
        cls = Diffusion if model in ['SIS', 'SIR'] else Influence
        params = dict(model=model, edge_fields=fields, runs=1, steps=8, seed=13, **options)
        cpu = cls(graph, backend='cpu', **params)
        gpu = cls(graph, backend='gpu', **params)
        assert gpu.run_single_sim() == cpu.run_single_sim()
        if cls is Diffusion:
            assert cpu.infected == gpu.infected and cpu.vaccinated == gpu.vaccinated
        cpu = cls(graph, backend='cpu', normalized=True, **params)
        gpu = cls(graph, backend='gpu', normalized=True, **params)
        assert gpu.run_single_sim() == cpu.run_single_sim()
    for cls in [Attack, Defense, Cascading]:
        params = dict(runs=1, steps=2, attack='id_node', edge_fields=fields,
                      robust_measure='spectral_radius', normalized=True, weight_bound=2, raw=True)
        if cls is not Attack:
            params['k_a'] = 1
        if cls is Cascading and not networkx_gpu_status()['available']:
            # Unweighted load needs nx-cugraph. Weighted load can use CPU paths with a CuPy score.
            with pytest.raises(RuntimeError, match='GPU requested but unavailable'):
                cls(graph, backend='gpu', **params)
            params['edge_fields'] = dict(fields, distance='flow')
        cpu = cls(graph, backend='cpu', **params).run_single_sim()
        gpu = cls(graph, backend='gpu', **params).run_single_sim()
        assert gpu == pytest.approx(cpu, rel=1e-6)
    if networkx_gpu_status()['available']:
        # Ignore a misleading default weight and converge on long, nearly tied paths.
        for u, v in graph.edges:
            graph[u][v]['weight'] = 1 + u % 5
        assert run_attack_method(graph, 'pr_node', k=2, backend='gpu') == run_attack_method(graph, 'pr_node', k=2)


def test_weighted_complete_graph_modes():
    if not gpu_available():
        pytest.skip('CUDA device unavailable')
    n = 101
    graph = nx.complete_graph(n)
    for value in [1e-9, 1e6]:
        nx.set_edge_attributes(graph, value, 'g')
        expected = {'effective_resistance': 4 / value, 'number_spanning_trees': (n * value) ** 4 / n,
                    'algebraic_connectivity': n * value}
        for name, result in expected.items():
            rank = float('inf') if name == 'algebraic_connectivity' else 5
            found = run_measure(graph, name, k=rank, backend='gpu', raw=True, edge_fields={'conductance': 'g'})
            assert found == pytest.approx(result, rel=1e-7, abs=0)
