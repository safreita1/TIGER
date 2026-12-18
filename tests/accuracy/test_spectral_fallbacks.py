"""Compare verified edits with dense references and exercise unreliable solver results."""

from unittest.mock import patch

import networkx as nx
import numpy as np
import pytest
from scipy.sparse.linalg import ArpackNoConvergence

from graph_tiger import edge_manipulation as edges, indices
from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize
from graph_tiger.utils import get_laplacian


def test_directed_perron_and_solver_failures():
    graph = nx.DiGraph([(0, 1), (1, 2), (2, 0), (0, 2)])
    value, left, right, nodes = edges.leading_eigenpair(graph)
    matrix = nx.to_numpy_array(graph, nodelist=nodes)
    np.testing.assert_allclose(left @ matrix, value * left)
    np.testing.assert_allclose(matrix @ right, value * right)
    assert np.isclose(left @ right, 1)

    with patch.object(edges, 'eigsh', return_value=([np.nan], np.ones((4, 1)))):
        with pytest.raises(RuntimeError, match='finite'):
            edges.leading_eigenpair(nx.path_graph(4))
    graph = nx.cycle_graph(4, create_using=nx.DiGraph)
    unit = np.eye(4)[:, :1]
    for a, b, reason in [(unit, np.roll(unit, 1, axis=0), 'inner product'),
                         (unit, -1j * unit, 'real'), (unit, unit - .2, 'nonnegative'),
                         (unit, unit * np.nan, 'finite')]:
        with patch.object(edges, 'eigs', side_effect=[([1.], a), ([1.], b)]):
            with pytest.raises(RuntimeError, match=reason):
                edges.leading_eigenpair(graph)
    with patch.object(edges, 'eigs', side_effect=[([1.], unit), ([2.], unit)]):
        with pytest.raises(RuntimeError, match='did not agree'):
            edges.leading_eigenpair(graph)


def test_invalid_laplacian_modes():
    graph = nx.path_graph(6)
    lap = get_laplacian(graph)
    all_pairs = edges.spectral_candidates(graph, modes=5, minimum_degree=1)
    assert set(all_pairs['additions']) == set(nx.non_edges(graph))
    for error in [1., np.nan]:
        values, vectors = np.linalg.eigh(lap.toarray())
        vectors[0, 1] += error
        with patch.object(np.linalg, 'eigh', return_value=(values, vectors)):
            with pytest.raises(ArithmeticError, match='residual'):
                edges.spectral_candidates(graph)
            with pytest.raises(ArithmeticError, match='Fiedler'):
                edges._fiedler(lap)


def test_bad_grounded_solve_and_signed_update():
    graph = nx.path_graph(5)
    for error in [1., np.nan]:
        with patch.object(indices, 'splu') as factor:
            factor.return_value.solve.side_effect = lambda rhs, error=error: rhs * error
            with pytest.raises(ArithmeticError, match='grounded'):
                indices.resistance_estimates(graph, [(0, 4)], probes=3, seed=17)
            with pytest.raises(ArithmeticError, match='signed'):
                evaluate(graph, {'actions': [dict(added=[(0, 4)])]}, metrics='resistance_decrease')

    large = nx.path_graph(19)
    move = dict(added=list(nx.non_edges(large))[:129])
    with pytest.raises(ValueError, match='128'):
        evaluate(large, {'actions': [move]}, metrics='resistance_decrease')


def test_signed_update_falls_back_to_direct_scoring():
    graph = nx.path_graph(6)
    args = graph, 'add_edge', 1, 'effective_resistance', 'minimize'
    direct = optimize(*args)
    for target, error in [('graph_tiger.indices.splu', RuntimeError('Factor is exactly singular')),
                          ('numpy.linalg.svd', np.linalg.LinAlgError('did not converge'))]:
        with patch(target, side_effect=error):
            result = optimize(*args, numerics={'update': 'low_rank'})
        assert result['actions'] == direct['actions'] and result['metadata']['fallbacks'] == 1
        assert np.isclose(result['after'], direct['after'])
    wrong = [({'added': [(0, 2)]}, 1.)]
    with patch('graph_tiger.optimization._low_rank_scores', return_value=wrong):
        result = optimize(*args, numerics={'update': 'low_rank'})
    assert result['actions'] == direct['actions'] and result['metadata']['fallbacks'] == 1

    pool = [dict(added=[(0, 5)])]
    assert indices._low_rank_scores(nx.empty_graph(2), pool, 'number_spanning_trees', 0) is None
    assert indices._low_rank_scores(graph, pool, 'number_spanning_trees', np.inf) is None
    with patch.object(np.linalg, 'det', return_value=-1):
        assert indices._low_rank_scores(graph, pool, 'number_spanning_trees', 1) is None


def test_failed_swap_does_not_edit_input():
    graph = nx.barbell_graph(5, 4)
    original = graph.copy()
    params = dict(mode='degree_preserving', method='edgerewire')
    error = ArpackNoConvergence('no convergence', np.zeros(0), np.empty((len(graph), 0)))
    with patch('graph_tiger.optimization._fiedler', side_effect=[edges._fiedler(get_laplacian(graph)), error]):
        with pytest.raises(ArpackNoConvergence):
            optimize(graph, 'rewire_edge', 2, 'algebraic_connectivity', 'maximize', **params)
    assert nx.utils.graphs_equal(graph, original)


def test_repeated_mode_after_improving_swap():
    graph = nx.Graph()
    graph.add_nodes_from(range(5))
    graph.add_edges_from([(0, 1), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4)])
    for budget, reason in [(1, 'budget'), (2, 'repeated_fiedler')]:
        plan = optimize(graph, 'rewire_edge', budget, 'algebraic_connectivity', 'maximize',
                        mode='degree_preserving', method='edgerewire', budget_unit='swaps')
        assert plan['spent'] == 1 and plan['stop_reason'] == reason
        result = graph.copy()
        result.remove_edges_from(plan['actions'][0]['removed'])
        result.add_edges_from(plan['actions'][0]['added'])
        assert dict(result.degree()) == dict(graph.degree())
        values = np.linalg.eigvalsh(nx.laplacian_matrix(result).toarray())
        assert np.isclose(values[1], values[2])
        assert np.isclose(plan['after'], values[1]) and plan['after'] > plan['before']


def main():
    test_repeated_mode_after_improving_swap()
    test_directed_perron_and_solver_failures()
    test_invalid_laplacian_modes()
    test_bad_grounded_solve_and_signed_update()
    test_signed_update_falls_back_to_direct_scoring()
    test_failed_swap_does_not_edit_input()


if __name__ == '__main__':
    main()
