"""Check spectral tails and stochastic resistance scores with dense references."""

from itertools import combinations

import networkx as nx
import numpy as np

from graph_tiger.measures import run_measure
from graph_tiger.indices import natural_bounds, resistance_bounds, resistance_estimates


def test_spectral_intervals():
    for graph in [nx.path_graph(9), nx.cycle_graph(10), nx.star_graph(100),
                  nx.barabasi_albert_graph(101, 2, seed=5), nx.empty_graph(6)]:
        a = nx.to_numpy_array(graph)
        natural = np.log(np.exp(np.linalg.eigvalsh(a)).mean())
        lap = np.diag(a.sum(1)) - a
        resistance = len(graph) * np.trace(np.linalg.pinv(lap))
        for k in [2, 4, len(graph)]:
            low, high = natural_bounds(graph, k)
            assert low - 1e-9 <= natural <= high + 1e-9
            if nx.is_connected(graph):
                low, high = resistance_bounds(graph, k)
                assert low - 1e-7 <= resistance <= high + 1e-7
                if k == len(graph):
                    assert low == high
        if nx.is_connected(graph):
            low, high = resistance_bounds(graph, 2, rtol=.05)
            assert low - 1e-7 <= resistance <= high + 1e-7
            assert high <= 1.05 * low

    for graph, k, tol in [(nx.empty_graph(3), 2, None), (nx.path_graph(4), 1, None),
                          (nx.path_graph(4), 5, None), (nx.path_graph(4), 2, np.nan)]:
        with np.testing.assert_raises(ValueError):
            resistance_bounds(graph, k, rtol=tol)


def test_probe_formulas():
    # Form the full pseudoinverse once and apply each random sign directly.
    graph = nx.path_graph(8)
    n = len(graph)
    pairs = list(combinations(graph, 2))
    eye = np.eye(n)
    incidence = np.array([eye[u] - eye[v] for u, v in graph.edges])
    changes = np.array([eye[u] - eye[v] for u, v in pairs])
    inverse = np.linalg.pinv(incidence.T @ incidence)
    for seed, probes in [(13, 1), (27, 31)]:
        rng = np.random.default_rng(seed)
        z, y = zip(*[(rng.choice([-1., 1.], n), rng.choice([-1., 1.], len(incidence))) for _ in range(probes)])
        x = inverse @ np.transpose(z)
        trace = n * np.mean(np.sum(x * np.transpose(z), axis=0))
        pair = np.mean((changes @ inverse @ incidence.T @ np.transpose(y)) ** 2, axis=1)
        decrease = n * np.mean((changes @ x) ** 2, axis=1) / (1 + pair)
        for modes in [0, n - 1]:
            result = resistance_estimates(graph, pairs, probes, seed, modes)
            assert np.isclose(result['total'], n * np.trace(inverse) if modes else trace)
            assert np.allclose(result['resistance'], pair)
            assert np.allclose(result['decrease'], decrease)
            assert np.allclose(result['log_tree_gain'], np.log1p(pair))


def test_cycle_resistance_modes():
    # The first two positive Laplacian modes coincide on a cycle.
    graph = nx.cycle_graph(100)
    values = np.sort(2 - 2 * np.cos(2 * np.pi * np.arange(100) / 100))
    for k in [3, 4, 8]:
        expected = 100 * sum(1 / values[1:k])
        result = run_measure(graph, 'effective_resistance', k=k, raw=True, seed=17)
        assert np.isclose(result, expected, rtol=1e-8)


def main():
    test_cycle_resistance_modes()
    test_spectral_intervals()
    test_probe_formulas()


if __name__ == '__main__':
    main()
