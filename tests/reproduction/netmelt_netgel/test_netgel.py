import networkx as nx
import numpy as np
import pytest

from graph_tiger.defenses import run_defense_method
from graph_tiger.edge_manipulation import get_edge_netgel


@pytest.mark.parametrize('directed', [True, False])
def test_additions_match_all_missing_edges(directed):
    graph = nx.cycle_graph(12, create_using=nx.DiGraph if directed else nx.Graph)
    graph.add_edges_from([(0, 3), (0, 6), (2, 7), (5, 9)])
    matrix = nx.to_numpy_array(graph)

    def perron(a):
        values, vectors = np.linalg.eig(a)
        return np.abs(vectors[:, values.real.argmax()])

    impacts = np.outer(perron(matrix.T), perron(matrix))
    if not directed:
        impacts += impacts.T.copy()
    k = 5
    expected = sorted((impacts[u, v] for u, v in nx.non_edges(graph)), reverse=True)[:k]
    chosen = get_edge_netgel(graph, k)
    assert len(set(chosen)) == k and all(not graph.has_edge(*e) for e in chosen)
    np.testing.assert_allclose([impacts[e] for e in chosen], expected, atol=1e-9)
    if not directed:
        assert run_defense_method(graph, 'add_edge_netgel', k=k)['added'] == chosen
    graph.add_edges_from(chosen)
    assert max(np.linalg.eigvals(nx.to_numpy_array(graph)).real) > max(np.linalg.eigvals(matrix).real)
