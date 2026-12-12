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
    inputs = [('ca-GrQc', graphs.ca_grqc), ('cit-HepTh', graphs.cit_hep_th),
              ('wiki-Vote', graphs.wiki_vote), ('email-EuAll', graphs.email_eu_all),
              ('dblp', graphs.dblp), ('ca-AstroPh', graphs.ca_astro_ph),
              ('ca-HepTh', graphs.ca_hep_th), ('email-enron', graphs.enron_email)]
    for name, load in inputs:
        (tmp_path / (name + '.txt')).write_text('A B\nC B\nD E\n')
        graph = load()
        assert not graph.is_directed() and set(graph) == set('ABC') and graph.size() == 2
    with pytest.raises(ValueError, match='bundled'):
        graphs.download_dataset('karate')
    for generator in (graphs.erdos_reyni, graphs.barabasi_albert, graphs.clustered_scale_free):
        first = generator(n=16, seed=7)
        assert len(first) == 16 and nx.utils.graphs_equal(first, generator(n=16, seed=7))


def test_sparse_netshield_contract():
    matrix = csr_matrix(nx.to_numpy_array(nx.star_graph(5)))
    assert get_node_ns(matrix, k=0) == []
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
    with pytest.raises(ValueError, match='undirected'):
        run_defense_method(graph.to_directed(), 'add_edge_random', excluded={(0, 2)})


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
