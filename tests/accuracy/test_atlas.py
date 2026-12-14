"""Independent checks on all unlabeled simple graphs of order two through six."""

from itertools import combinations

import networkx as nx
import numpy as np

from graph_tiger.attacks import run_attack_method
from graph_tiger.defenses import run_defense_method
from graph_tiger.edge_manipulation import get_edge_netgel, get_edge_netmelt
from graph_tiger.evaluation import evaluate
from graph_tiger.structure import subgraph_size
from tests.accuracy.test_objectives import min_vertex_cut, reference


def test_vertex_regions_against_induced_subgraphs():
    for graph in nx.graph_atlas_g():
        n = len(graph)
        if n < 2 or n > 6:
            continue
        expected = [0] * n
        for size in range(2, n + 1):
            for nodes in combinations(graph, size):
                connectivity = min_vertex_cut(graph.subgraph(nodes))
                for k in range(1, connectivity + 1):
                    expected[k] = size
        for k in range(1, n):
            assert subgraph_size(graph, 'vertex', k) == expected[k], (graph.name, k)


def test_spectral_rankings_against_full_matrices():
    for graph in nx.graph_atlas_g():
        if not 3 <= len(graph) <= 6 or not nx.is_connected(graph):
            continue
        edges = list(graph.edges)
        vector = abs(np.linalg.eigh(nx.to_numpy_array(graph))[1][:, -1])
        impact = np.outer(vector, vector)
        for select, pool in [(get_edge_netgel, nx.non_edges(graph)), (get_edge_netmelt, edges)]:
            expected = sorted((impact[edge] for edge in pool), reverse=True)
            for k in range(1, len(expected) + 1):
                chosen = select(graph, k)
                np.testing.assert_allclose([impact[edge] for edge in chosen], expected[:k], atol=1e-9)

        line = nx.to_numpy_array(nx.line_graph(graph), nodelist=edges)
        scores = abs(np.linalg.eigh(line)[1][:, -1])
        ordered = run_attack_method(graph, 'eig_line_edge', k=len(edges))
        np.testing.assert_allclose([scores[edges.index(e)] for e in ordered], sorted(scores, reverse=True),
                                   atol=1e-7)


def test_connected_nonbipartite_objectives():
    for graph in nx.graph_atlas_g():
        if 3 <= len(graph) <= 6 and nx.is_connected(graph) and not nx.is_bipartite(graph):
            expected = reference(graph)
            scores = evaluate(graph, metrics=list(expected))['scores']
            for key, value in expected.items():
                assert np.isclose(scores[key], value, atol=1e-8, rtol=1e-7), (graph.name, key)


def test_centrality_orders_against_dense_solves():
    # Include the full order so a missed runner-up cannot pass a top-one test.
    graph = nx.gnp_random_graph(18, .4, seed=1263)
    for g in [nx.path_graph(101), graph, nx.disjoint_union(nx.path_graph(5), nx.path_graph(5))]:
        for line in [False, True]:
            keys = list(g.edges) if line else list(g)
            a = nx.to_numpy_array(nx.line_graph(g) if line else g, nodelist=keys)
            n = len(keys)
            degree = a.sum(axis=1, keepdims=True)
            transition = np.divide(a, degree, out=np.full_like(a, 1 / n), where=degree > 0)
            pr = np.linalg.solve(np.eye(n) - .85 * transition.T, np.full(n, .15 / n))
            values, vectors = np.linalg.eigh(a)
            top = vectors[:, np.isclose(values, values[-1], rtol=1e-12)]
            eig = top @ top.T @ np.ones(n)
            for name, vector in [('pr', pr), ('eig', eig / np.linalg.norm(eig))]:
                method = name + ('_line_edge' if line else '_node')
                scores = dict(zip(keys, vector))
                selected = run_attack_method(g, method, k=n)
                np.testing.assert_allclose([scores[v] for v in selected], sorted(vector, reverse=True),
                                           rtol=0, atol=1e-7)
                if not line:
                    assert run_defense_method(g, method, k=n) == selected
                    expected = sorted((scores[u] * scores[v] for u, v in nx.non_edges(g)), reverse=True)
                    links = run_defense_method(g, 'add_edge_' + name, k=len(expected))['added']
                    np.testing.assert_allclose([scores[u] * scores[v] for u, v in links], expected,
                                               rtol=0, atol=1e-7)


def main():
    test_centrality_orders_against_dense_solves()
    test_vertex_regions_against_induced_subgraphs()
    test_spectral_rankings_against_full_matrices()
    test_connected_nonbipartite_objectives()


if __name__ == '__main__':
    main()
