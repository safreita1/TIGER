"""Small counterexamples for selection and region sizes on all supported versions."""

import networkx as nx
import numpy as np

from graph_tiger.attacks import run_attack_method
from graph_tiger.edge_manipulation import get_edge_netgel
from graph_tiger.evaluation import evaluate
from graph_tiger.structure import subgraph_size


def test_netgel_keeps_eligible_endpoints():
    directed = nx.DiGraph([(0, 1), (0, 2), (1, 0), (1, 2), (1, 3), (2, 1), (2, 3), (3, 0)])
    for graph in [nx.graph_atlas(430), directed, directed.reverse()]:
        matrix = nx.to_numpy_array(graph)

        def leading(a):
            values, vectors = np.linalg.eig(a)
            return np.abs(vectors[:, values.real.argmax()])

        impact = np.outer(leading(matrix.T), leading(matrix))
        scores = sorted((impact[e] for e in nx.non_edges(graph)), reverse=True)
        for k in range(1, len(scores) + 1):
            chosen = get_edge_netgel(graph, k)
            np.testing.assert_allclose([impact[e] for e in chosen], scores[:k], atol=1e-9)


def test_vertex_region_keeps_separator_vertices():
    assert subgraph_size(nx.empty_graph(4), 'vertex', 1) == 0
    for index, k, size in [(181, 3, 4), (1030, 3, 5), (1219, 4, 5)]:
        graph = nx.graph_atlas(index)
        options = {'subgraph_size': dict(kind='vertex', k=k)}
        assert subgraph_size(graph, 'vertex', k) == size
        assert evaluate(graph, metrics='subgraph_size', measure_options=options)['scores']['subgraph_size'] == size


def test_line_graph_eigenvector_ranking():
    graph = nx.graph_atlas(436)
    edges = list(graph.edges)
    incidence = np.array([[int(v in edge) for edge in edges] for v in graph])
    line = incidence.T @ incidence - 2 * np.eye(len(edges))
    scores = abs(np.linalg.eigh(line)[1][:, -1])
    choice = run_attack_method(graph, 'eig_line_edge', k=1)[0]
    assert np.isclose(scores[edges.index(choice)], max(scores))


def test_slow_eigenvector_convergence():
    graph = nx.path_graph(101)
    graph[0][1]['weight'] = 1000  # The policy ranks the unweighted graph.
    assert run_attack_method(graph, 'eig_node', k=1) == [50]


def main():
    test_netgel_keeps_eligible_endpoints()
    test_vertex_region_keeps_separator_vertices()
    test_line_graph_eigenvector_ranking()
    test_slow_eigenvector_convergence()


if __name__ == '__main__':
    main()
