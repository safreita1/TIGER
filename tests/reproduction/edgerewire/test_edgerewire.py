"""Independent degree-preserving checks for TIGER's verified EdgeRewire variant."""

import networkx as nx
import numpy as np
from scipy import sparse

from graph_tiger.edge_manipulation import _fiedler, _swap_filter, _trial_swap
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
        matrix = sparse.csr_matrix(laplacian(graph))
        values, vectors = np.linalg.eigh(matrix.toarray())
        before = values[1]
        index = {v: i for i, v in enumerate(graph)}
        possible = _swap_filter(matrix, index, before)
        for mode, _, removed, added in actions(graph):
            if mode != 'degree_preserving':
                continue
            changed = graph.copy()
            changed.remove_edges_from(removed)
            changed.add_edges_from(added)
            gain = value(changed) - before
            for pair in (removed, (removed[0], removed[1][::-1])):
                move = dict(removed=pair, added=added)
                keep = possible(move)
                trial = _trial_swap(matrix, index, move, vectors[:, 1], before)
                if trial is not None:
                    assert nx.is_connected(changed)
                    np.testing.assert_allclose(trial.toarray(), laplacian(changed))
                checked += 1
                rejected += int(not keep)
                if gain > 1e-10:
                    assert keep and trial is not None
                    improved += 1
    assert checked > 1000 and rejected > 0 and improved > 0


def test_verified_trace_is_feasible_and_bounded_by_exhaustive_search():
    tree = nx.empty_graph(6)
    tree.add_edges_from([(0, 5), (1, 3), (1, 5), (2, 3), (3, 4)])
    # Pruning sibling leaves must still permit the improving swap.
    _check_trace(tree, 1)
    _check_trace(nx.barbell_graph(4, 2), 2)
    # Some proposals have no legal partner or fail the curvature check.
    for n, edges in [(7, [(0, 2), (0, 3), (0, 6), (1, 4), (1, 6), (3, 5), (3, 6), (4, 6)]),
                     (8, [(0, 1), (0, 2), (0, 3), (0, 4), (0, 6), (0, 7), (2, 7), (3, 6), (3, 7), (5, 6)])]:
        graph = nx.empty_graph(n)
        graph.add_edges_from(edges)
        _check_trace(graph, 1)


def _check_trace(graph, swaps):
    plan = optimize(graph, 'rewire_edge', 2, 'algebraic_connectivity', 'maximize',
                    mode='degree_preserving', method='edgerewire', budget_unit='swaps')
    assert plan['spent'] == swaps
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
    # A previous estimate outside the admissible range must use the direct solve.
    direct, _ = _fiedler(matrix, start=matrix.diagonal().min())
    assert abs(direct - eigenvalue) < 1e-9

    # If the scaled iteration stalls, the direct solve still determines the score.
    from unittest.mock import patch
    from scipy.sparse.linalg import LinearOperator, eigsh

    def stalled(operator, **kwargs):
        if isinstance(operator, LinearOperator):
            return np.array([.9, .9999999, 1.]), np.eye(len(graph), 3)
        return eigsh(operator, **kwargs)

    with patch('graph_tiger.edge_manipulation.eigsh', side_effect=stalled):
        fallback, _ = _fiedler(matrix)
    assert abs(fallback - eigenvalue) < 1e-9


def test_campaign_rejects_nonfinite_checkpoint():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from tests.reproduction.edgerewire import campaign_report

    with TemporaryDirectory() as directory, patch.object(campaign_report, 'PUBLISHED', {'sample': (1., 2.)}):
        folder = Path(directory)
        header = 'graph,step,n,m,score,seconds,independent'
        rows = ['sample,{0},20,30,{1},{0},{1}'.format(i, i + 1) for i in range(201)]
        rows[40] = 'sample,40,20,30,41,40,nan'
        (folder / 'sample.csv').write_text('\n'.join([header] + rows))
        with np.testing.assert_raises(AssertionError):
            campaign_report.summarize(folder, folder / 'summary.csv')


def test_verified_swap_rejection_and_budget_bound():
    # All connected realizations of this degree sequence are paths.
    graph = nx.path_graph(101)
    options = dict(mode='degree_preserving', method='edgerewire')
    args = 'rewire_edge', 2, 'algebraic_connectivity', 'maximize'
    result = optimize(graph, *args, **options)
    assert not result['actions'] and result['stop_reason'] == 'shortlist_exhausted'
    assert result['metadata']['candidates'] > 20
    assert result['before'] == result['after']
    with np.testing.assert_raises_regex(ValueError, 'max_evaluations'):
        optimize(graph, *args, max_evaluations=1, **options)
    assert nx.utils.graphs_equal(graph, nx.path_graph(101))
