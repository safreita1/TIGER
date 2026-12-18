import networkx as nx
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from graph_tiger import graphs
from graph_tiger.attacks import Attack, get_node_ns, run_attack_method
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense, run_defense_method
from graph_tiger.diffusion import Diffusion
from graph_tiger.influence import Influence


def test_dataset_projections_without_downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(graphs, 'graph_dir', str(tmp_path) + '/')
    for key, (url, _) in graphs.graph_urls.items():
        path = tmp_path / url.rsplit('/', 1)[1]
        if key == 'ky2':
            path.write_text('P-1\tJ-1\tJ-2\t1\t2\t3\t0\tOpen\t;\nJ-1\t2\t3\nJ-2\t3\t4\nJ-3\t5\t6\n')
        elif key == 'electrical':
            nx.write_gml(nx.Graph([(0, 1), (1, 2), (3, 4), (1, 1)]), path)
        else:
            path.write_text('A B\nC B\nD E\nB B\n')
        graph = graphs.graph_loader(key)
        raw = graphs.graph_loader(key, remove_self_loops=False)
        assert nx.utils.graphs_equal(raw, graphs.datasets[key]())
        assert not graph.is_directed() and not nx.number_of_selfloops(graph)
        assert nx.utils.graphs_equal(graph, graphs.graph_loader(key, remove_self_loops=True))
        largest = graphs.graph_loader(key, largest_component=True)
        if key == 'ky2':
            assert graph.nodes[2]['pos'] == [5., 6.] and graph.degree(2) == 0
            assert set(largest) == {0, 1} and largest.nodes[0]['pos'] == [2., 3.]
        else:
            labels = list(range(5)) if key in ['as_733', 'electrical'] else list('ABCDE')
            assert set(graph) == set(labels) and graph.size() == 3
            assert graph.has_edge(*labels[3:])
            assert set(largest) == set(labels[:3]) and largest.size() == 2
    with pytest.raises(ValueError, match='bundled'):
        graphs.download_dataset('karate')
    for generator in (graphs.erdos_reyni, graphs.barabasi_albert, graphs.clustered_scale_free):
        first = generator(n=16, seed=7)
        assert len(first) == 16 and nx.utils.graphs_equal(first, generator(n=16, seed=7))


def test_sparse_netshield_contract():
    matrix = csr_matrix(nx.to_numpy_array(nx.star_graph(5)))
    assert get_node_ns(matrix, k=0) == []
    assert get_node_ns(csr_matrix((6, 6)), k=3) == [0, 1, 2]
    assert get_node_ns(matrix.astype(int), k=1) == [0]
    path = csr_matrix(nx.to_numpy_array(nx.path_graph(3)))
    assert get_node_ns(path * 1e-16, k=1) == [1]
    assert get_node_ns(matrix, k=1) == [0]
    with pytest.raises(ValueError, match='k must'):
        get_node_ns(matrix, k=7)
    with pytest.raises(ValueError, match='NetworkX'):
        get_node_ns(matrix, k=1, backend='gpu')


def test_backend_validation_and_budget(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = nx.path_graph(6)
    for model in [Attack, Defense, Cascading, Diffusion, Influence, run_attack_method, run_defense_method]:
        args = [graph, 'id_node'] if model in (run_attack_method, run_defense_method) else [graph]
        with pytest.raises(ValueError, match='backend'):
            model(*args, backend='unknown')
        with pytest.raises(ValueError, match='nonnegative'):
            model(*args, min_gpu_nodes=-1)
    with pytest.raises(ValueError, match='available edges'):
        run_defense_method(graph, 'rewire_edge_random', k=9)
    changes = run_defense_method(graph.to_directed(), 'add_edge_random', k=19, excluded={(0, 2)})
    assert (0, 2) not in changes['added'] and (2, 0) in changes['added']


def test_process_parameters_and_limits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = nx.path_graph(6)
    for options in [dict(model='invalid'), dict(l=-.1), dict(r=-1), dict(overload_tolerance=-1),
                    dict(overload_tolerance=.1), dict(c=0)]:
        with pytest.raises(ValueError):
            Cascading(graph, **options)
    process = Cascading(graph, attack=None, k_a=0, c=3, seed=7)
    assert process.get_efficiency(nx.empty_graph(1)) == 0
    assert set(process.get_load(graph)) == set(graph)
    for options in [dict(diffusion='unknown'), dict(diffusion='min', k=-1)]:
        with pytest.raises(ValueError):
            Diffusion(graph, **options)
    assert np.isinf(Diffusion(graph, d=0).get_effective_strength())
    for options in [dict(message_seeds={}), dict(message_seeds={1: [99]}),
                    dict(message_seeds={1: [0]}, tie_break='unknown'),
                    dict(message_seeds={1: [0], 2: [2]}, probability={1: .5})]:
        with pytest.raises(ValueError):
            Influence(graph, model='competitive_cascade', **options)
    with pytest.raises(ValueError, match='tracked_state'):
        Influence(graph, model='voter', initial_state=dict.fromkeys(graph, 1), tracked_state=2)
    with pytest.raises(ValueError, match='threshold'):
        Influence(graph, model='linear_threshold', seeds=[0], threshold={0: .5})


def test_zero_order_and_edgeless_inputs():
    assert len(graphs.graph_loader('ER', n=0)) == 0
    assert sorted(d for _, d in graphs.graph_loader('s4').degree()) == [1, 1, 1, 3]
    for model in ['independent_cascade', 'linear_threshold']:
        process = Influence(nx.Graph(), model=model, steps=2)
        assert process.run_single_sim() == [0, 0, 0]


def test_competition_reserves_unclaimed_state():
    with pytest.raises(ValueError, match='None'):
        Influence(nx.path_graph(3), model='competitive_cascade',
                  message_seeds={None: [0], 1: [2]})


def test_competitive_draws_do_not_overlap():
    from unittest.mock import patch
    from graph_tiger.utils import counter_random

    process = Influence(nx.path_graph(5), model='competitive_cascade', steps=4,
                        message_seeds={1: [0], 2: [4]}, probability=.5)
    used = set()

    def draw(xp, size, seed, offset):
        counters = range(offset, offset + size)
        assert used.isdisjoint(counters)
        used.update(counters)
        return counter_random(xp, size, seed, offset)

    with patch('graph_tiger.influence.counter_random', draw):
        process.run_single_sim()


def test_competitive_continuation_keeps_earlier_claims():
    process = Influence(nx.path_graph(5, create_using=nx.DiGraph), model='competitive_cascade', steps=1,
                        message_seeds={1: [0], 2: [4]}, probability=1)
    process.run_competitive_cascade_step()
    process.run_single_sim()
    assert process.state[0] == 1 and process.state[4] == 2


def test_attack_status_distinguishes_tuple_nodes_from_edges():
    graph = nx.Graph([(0, 1), (1, 2), (2, (0, 1))])
    process = Attack(graph, steps=3, attack='id_edge', defense='id_node', k_d=4)
    process.run_single_sim()
    assert process.sim_info[3]['failed'] == 3
    assert process.sim_info[3]['blocked'] == 0
    idle = Attack(graph, steps=1, attack=None)
    idle.run_single_sim()
    assert idle.sim_info[1]['blocked'] == 0


def test_invalid_interventions_are_not_silent():
    graph = nx.path_graph(6)
    for cls in [Attack, Defense, Cascading]:
        with pytest.raises(ValueError):
            cls(graph, attack=None, defense='id_node', k_d=-1)
    for options in [dict(diffusion='min', method='bad'), dict(diffusion='max', method='id_node')]:
        with pytest.raises(ValueError):
            Diffusion(graph, k=1, **options)
    with pytest.raises(ValueError):
        Cascading(graph, attack=None, k_d=1, defense='bad')


def test_cascade_sampling_and_capacity_limits():
    graph = nx.path_graph(6)
    for invalid in [1, .5, 2.5, True, np.nan]:
        with pytest.raises(ValueError):
            Cascading(graph, attack=None, c=invalid)
    process = Cascading(graph, attack=None, defense='id_node', k_d=5, min_gpu_nodes=None)
    assert max(process.capacity.values()) <= process.prm['max_val']
    process.get_visual_settings(0)


def test_optional_layout_dependencies():
    from unittest.mock import patch

    for module, options in [('fa2', dict(node_style='force_atlas')),
                            ('datashader.bundling', dict(node_style='spectral', edge_style='bundled'))]:
        model = Diffusion(nx.path_graph(4), **options)
        with patch.dict('sys.modules', {module: None}):
            with pytest.raises(ImportError, match='visualization') as error:
                model.get_graph_coordinates()
            assert isinstance(error.value.__cause__, ImportError)


def test_zero_budget_and_edge_diffusion():
    graph = nx.path_graph(6)
    protected = Diffusion(graph, diffusion='min', method='id_edge', k=2, seed=9)
    assert protected.graph.size() == 3 and not protected.vaccinated
    for key, invalid in [('runs', 0), ('steps', -1)]:
        before = protected.prm[key]
        protected.prm[key] = invalid
        with pytest.raises(ValueError, match=key):
            protected.validate_parameters()
        protected.prm[key] = before
    idle = Diffusion(graph, diffusion='min', method='id_edge', k=0, seed=9)
    assert nx.utils.graphs_equal(graph, idle.graph)
    model = Cascading(graph, attack='id_node', k_a=0, defense='id_node', k_d=0, seed=9)
    assert not model.failed and not model.protected and graph.size() == 5
    assert graphs.erdos_reyni(6, p=0., seed=2).size() == 0


def test_threshold_attributes_and_competing_priorities():
    graph = nx.path_graph(3)
    nx.set_node_attributes(graph, {0: 2, 1: 1, 2: 2}, 'quota')
    options = dict(model='linear_threshold', seeds=[0], edge_fields={}, threshold='quota', steps=3)
    model = Influence(graph, **options)
    assert not model._absorbed()
    model.run_linear_threshold_step()
    assert model.active == {0, 1}
    model.run_linear_threshold_step()
    assert model._absorbed()
    assert Influence(graph, **options).run_single_sim() == [1, 2, 2, 2]

    model = Influence(graph, model='competitive_cascade', message_seeds={'a': [0], 'b': [2]},
                      probability=1, tracked_state='b', tie_break='priority', priority=['b', 'a'])
    assert not model._absorbed()
    model.run_competitive_cascade_step()
    assert model.state[1] == 'b'
    model.run_competitive_cascade_step()
    assert model._absorbed()
