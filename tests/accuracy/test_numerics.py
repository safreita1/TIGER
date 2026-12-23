import networkx as nx
import numpy as np

from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize


def test_signed_replacement_scores():
    graphs = [nx.path_graph(5), nx.cycle_graph(6), nx.barabasi_albert_graph(9, 2, seed=23)]
    objectives = [('effective_resistance', 'minimize'), ('number_spanning_trees', 'maximize')]
    for graph in graphs:
        for metric, direction in objectives:
            for mode in ['replacement', 'fixed_endpoint', 'degree_preserving']:
                options = dict(mode=mode, connectivity='require', spend='exact', seed=29)
                cost = 2 if mode == 'degree_preserving' else 1
                direct = optimize(graph, 'rewire_edge', cost, metric, direction, **options)
                updated = optimize(graph, 'rewire_edge', cost, metric, direction,
                                   numerics={'update': 'low_rank'}, **options)
                assert direct['spent'] == updated['spent']
                assert np.isclose(direct['after'], updated['after'], atol=1e-10, rtol=1e-10)
                assert updated['metadata']['updates'] or updated['metadata']['fallbacks']


def test_verified_spectral_shortlists():
    graph = nx.barabasi_albert_graph(12, 2, seed=19)
    for metric in ['spectral_radius', 'spectral_gap', 'natural_connectivity', 'algebraic_connectivity']:
        for action, direction in [('remove_edge', 'minimize'), ('add_edge', 'maximize')]:
            numerics = {'screen': {'method': 'first_order', 'keep': 5}}
            plan = optimize(graph, action, 1, metric, direction, numerics=numerics, seed=29)
            score = evaluate(graph, plan, metrics=metric)['scores'][metric]
            assert np.isclose(score, plan['after'], atol=1e-10, rtol=1e-10)
            assert plan['metadata']['evaluations'] == 5
            assert not plan['metadata']['optimal']


def test_spectral_scaling_large_eigenvalue():
    from graph_tiger.measures import spectral_scaling

    # Every vertex has the same Perron weight. The negative modes are
    # exponentially small relative to the leading eigenvalue of 800.
    graph = nx.complete_graph(3)
    nx.set_edge_attributes(graph, 400., 'weight')
    with np.errstate(over='raise', invalid='raise'):
        assert abs(spectral_scaling(graph, edge_fields={'strength': 'weight'})) < 1e-12


def test_edgeless_sparse_eigenvectors():
    from graph_tiger.utils import get_adjacency_spectrum, get_laplacian_spectrum

    graph = nx.empty_graph(101)
    for spectrum in [get_adjacency_spectrum, get_laplacian_spectrum]:
        values, vectors = spectrum(graph, k=3, eigvals_only=False)
        assert np.array_equal(values, np.zeros(3))
        assert vectors.shape == (101, 3)
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(3))


def test_odd_walks_and_truncated_log_domain():
    from scipy.linalg import expm
    from graph_tiger.measures import odd_subgraph_centrality, spectral_scaling

    graph = nx.Graph([(0, 3), (1, 2), (1, 3), (2, 3)])
    matrix = nx.to_numpy_array(graph)
    values, vectors = np.linalg.eigh(matrix)
    odd = [odd_subgraph_centrality(i, values, vectors) for i in range(len(graph))]
    np.testing.assert_allclose(odd, np.diag(expm(matrix) - expm(-matrix)) / 2, atol=1e-12)
    # The two largest modes by magnitude give a negative count at the leaf.
    assert spectral_scaling(graph, k=2) is None
    assert np.isfinite(spectral_scaling(graph))


def main():
    test_odd_walks_and_truncated_log_domain()
    test_spectral_scaling_large_eigenvalue()
    test_edgeless_sparse_eigenvectors()
    test_signed_replacement_scores()
    test_verified_spectral_shortlists()


if __name__ == '__main__':
    main()
