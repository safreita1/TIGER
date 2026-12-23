import math

import networkx as nx
import numpy as np
import pytest

from graph_tiger.indices import cut_indices, resistance_estimates, natural_bounds
from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize


def test_small_indices():
    graph = nx.path_graph(4)
    assert cut_indices(graph) == {'edge_expansion': 0.5, 'toughness': 0.5, 'scattering_number': 1,
                                  'vertex_integrity': 3, 'vertex_tenacity': 1.5}
    with pytest.raises(ValueError):
        cut_indices(nx.path_graph(18))
    assert evaluate(graph, metrics='effective_resistance', measure_options={
        'effective_resistance': {'source': 0, 'target': 3}})['scores']['effective_resistance'] == pytest.approx(3)
    assert evaluate(graph, metrics={'number_spanning_trees': dict(log=True)})['scores']['number_spanning_trees'] == pytest.approx(0)
    graph.add_edge(0, 3)
    assert evaluate(graph, metrics={'number_spanning_trees': dict(log=True)})['scores']['number_spanning_trees'] == pytest.approx(math.log(4))
    for k in range(1, 5):
        low, high = natural_bounds(graph, k)
        direct = evaluate(graph, metrics='natural_connectivity')['scores']['natural_connectivity']
        assert low <= direct + 1e-12 and direct <= high + 1e-12


def test_probe_scores():
    graph = nx.path_graph(6)
    edges = [(0, 5), (0, 2), (0, 4)]
    values = resistance_estimates(graph, edges, probes=3000, seed=23)
    assert abs(values['total'] / 35 - 1) < .06
    assert np.allclose(values['resistance'], [5, 2, 4], rtol=.08)
    options = {'screen': {'method': 'probes', 'keep': 2, 'probes': 100}}
    plan = optimize(graph, 'add_edge', 1, 'effective_resistance', 'minimize',
                    candidates=edges, numerics=options, seed=23)
    assert plan['actions'][0]['added'] == [(0, 5)]
    assert plan['after'] == pytest.approx(17.5)
    assert plan['metadata']['evaluations'] == 2


def test_resistance_decrease():
    graph = nx.path_graph(6)
    options = dict(metrics='resistance_decrease')
    assert evaluate(graph, **options)['scores']['resistance_decrease'] == 0
    for change in [dict(added=[(0, 5)]), dict(removed=[(2, 3)], added=[(1, 4)]),
                   dict(removed=[(1, 2), (3, 4)], added=[(1, 3), (2, 4)])]:
        edited = graph.copy()
        edited.remove_edges_from(change.get('removed', []))
        edited.add_edges_from(change['added'])
        matrix = nx.laplacian_matrix(edited).toarray()
        expected = 35 - 6 * np.trace(np.linalg.pinv(matrix))
        actual = evaluate(graph, {'actions': [change]}, **options)['scores']['resistance_decrease']
        assert abs(actual - expected) < 1e-10
    for case in [{'remove_nodes': [5]}, {'remove_edges': [(1, 2)]}]:
        assert evaluate(graph, scenarios=case, **options)['scores']['resistance_decrease'] is None
    plan = optimize(graph, 'add_edge', 1, 'resistance_decrease', 'maximize')
    assert plan['actions'][0]['added'] == [(0, 5)]
    assert plan['after'] == pytest.approx(17.5)


def main():
    test_small_indices()
    test_probe_scores()
    test_resistance_decrease()


if __name__ == '__main__':
    main()
