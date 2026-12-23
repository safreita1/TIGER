"""Small deterministic checks on the panel, controls and restoration statistics."""

import math

import networkx as nx
import numpy as np

from graph_tiger.evaluation import evaluate
from .resilience import run_cases, scenarios
from .spectral import FAMILIES, modified, network, random_moves


def test_matched_controls():
    for family in FAMILIES:
        graph, seed = network(family, 0)
        before = graph.copy()
        assert len(graph) == 50 and nx.is_connected(graph)
        for edit, mode in [('rewire_edge', 'degree_preserving'), ('add_edge', None)]:
            moves = random_moves(graph, edit, mode, 3, seed)
            assert moves == random_moves(graph, edit, mode, 3, seed)
            target = graph
            for move in moves:
                target = modified(target, move)
                assert nx.is_connected(target)
            if mode:
                assert dict(target.degree) == dict(graph.degree)
            else:
                assert target.size() == graph.size() + 3
        assert nx.utils.graphs_equal(before, graph)


def test_repair_denominators():
    graph = nx.complete_graph(12)
    shocks = tuple(rows[:2] for rows in scenarios(graph, 29))
    values = run_cases(graph, shocks, 17)
    expected = [math.comb(n, 2) / 66 for n in range(2, 13, 2)]
    for i, fraction in enumerate(expected):
        np.testing.assert_allclose(values['pairs_' + str(i)], fraction)
    np.testing.assert_allclose(values['outage_efficiency'], expected[0])
    np.testing.assert_allclose(values['recovery_area'], sum(a + b for a, b in zip(expected, expected[1:])) / 10)
    for i, case in enumerate(shocks[0]):
        direct = evaluate(graph, scenarios=case, metrics='reachable_pair_retention')
        assert direct['scores']['reachable_pair_retention'] == values['pairs_0'][i]
    assert values == run_cases(graph, shocks, 17)


def main():
    test_matched_controls()
    test_repair_denominators()


if __name__ == '__main__':
    main()
