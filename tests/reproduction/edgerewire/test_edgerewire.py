"""Independent degree-preserving checks for TIGER's verified EdgeRewire variant."""

import networkx as nx
import numpy as np
from scipy import sparse

from graph_tiger.edge_manipulation import _fiedler, _swap_filter
from graph_tiger.optimization import optimize
from tests.accuracy.test_objectives import actions


def laplacian(graph):
    matrix = nx.to_numpy_array(graph, weight=None)
    return np.diag(matrix.sum(axis=1)) - matrix


def value(graph):
    return np.linalg.eigvalsh(laplacian(graph))[1]


def test_swap_filter_never_discards_a_verified_improvement():
    checked = rejected = improved = 0
    for graph in nx.graph_atlas_g():
        if len(graph) != 6 or not nx.is_connected(graph):
            continue
        before = value(graph)
        index = {v: i for i, v in enumerate(graph)}
        possible = _swap_filter(sparse.csr_matrix(laplacian(graph)), index, before)
        for mode, _, removed, added in actions(graph):
            if mode != 'degree_preserving':
                continue
            changed = graph.copy()
            changed.remove_edges_from(removed)
            changed.add_edges_from(added)
            gain = value(changed) - before
            for pair in (removed, (removed[0], removed[1][::-1])):
                keep = possible(dict(removed=pair, added=added))
                checked += 1
                rejected += int(not keep)
                if gain > 1e-10:
                    assert keep
                    improved += 1
    assert checked > 1000 and rejected > 0 and improved > 0


def test_verified_trace_is_feasible_and_bounded_by_exhaustive_search():
    graph = nx.barbell_graph(4, 2)
    plan = optimize(graph, 'rewire_edge', 2, 'algebraic_connectivity', 'maximize',
                    mode='degree_preserving', method='edgerewire', budget_unit='swaps')
    assert plan['spent'] == 2
    degrees = dict(graph.degree())
    for move, record in zip(plan['actions'], plan['metadata']['gains']):
        before = value(graph)
        best = before
        for mode, _, removed, added in actions(graph):
            if mode == 'degree_preserving':
                trial = graph.copy()
                trial.remove_edges_from(removed)
                trial.add_edges_from(added)
                best = max(best, value(trial))
        graph.remove_edges_from(move['removed'])
        graph.add_edges_from(move['added'])
        assert nx.is_connected(graph) and dict(graph.degree()) == degrees
        assert before + 1e-10 < value(graph) <= best + 1e-10
        assert abs(value(graph) - before - record['verified']) < 1e-9


def test_large_sparse_mode_residual_and_cut_bound():
    graph = nx.disjoint_union(nx.random_regular_graph(8, 2010, seed=13),
                              nx.random_regular_graph(8, 2010, seed=31))
    graph.add_edge(0, 2010)
    matrix = nx.laplacian_matrix(graph).astype(float)
    eigenvalue, vector = _fiedler(matrix)
    assert 0 < eigenvalue <= 2 / 2010
    assert abs(vector.sum()) < 1e-6
    assert np.linalg.norm(matrix @ vector - eigenvalue * vector) < 1e-8
