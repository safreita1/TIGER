"""Oregon NetGel extension. The published deletion correlations do not test addition."""

import argparse
import csv
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigsh

from graph_tiger.edge_manipulation import get_edge_netgel
from tests.reproduction.miobi.data import load_graph


def leading(matrix):
    return eigsh(matrix, k=1, which='LA', v0=np.ones(matrix.shape[0]), tol=1e-11)


def verify_top_k(matrix, vector, chosen):
    """Scan all nonedges in blocks, independent of NetGel's pruning rule."""

    n, k = matrix.shape[0], len(chosen)
    best = np.zeros(k)
    for start in range(0, n, 64):
        stop = min(n, start + 64)
        scores = 2 * vector[start:stop, None] * vector
        scores[matrix[start:stop].nonzero()] = 0.
        for i in range(start, stop):
            scores[i - start, :i + 1] = 0.
        best = np.partition(np.concatenate((best, scores.ravel())), -k)[-k:]
    actual = [2 * vector[i] * vector[j] for i, j in chosen]
    np.testing.assert_allclose(actual, np.sort(best)[::-1], atol=1e-9)


def compare(matrix, k, trials, seed):
    graph = nx.from_scipy_sparse_array(matrix)
    chosen = get_edge_netgel(graph, k)
    base, vectors = leading(matrix)
    assert len(set(chosen)) == k and all(i < j and not graph.has_edge(i, j) for i, j in chosen)
    verify_top_k(matrix, vectors[:, 0], chosen)

    def gain(pairs):
        changed = matrix.tolil()
        for i, j in pairs:
            changed[i, j] = changed[j, i] = 1.
        return float(leading(changed.tocsr())[0][0] - base[0])

    rng = np.random.default_rng(seed)
    controls = []
    for _ in range(trials):
        sample = set()
        while len(sample) < k:
            i, j = sorted(rng.integers(len(graph), size=2))
            if i != j and not graph.has_edge(i, j):
                sample.add((i, j))
        controls.append(gain(sample))
    return gain(chosen), np.mean(controls), np.max(controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--graphs', nargs='+', default=['O-' + c for c in 'ABCDEFGHI'])
    args = parser.parse_args()
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['graph', 'k', 'trials', 'seed', 'gain', 'random_mean', 'random_max'])
        for name in args.graphs:
            matrix, _ = load_graph(name, args.archive, None)
            writer.writerow([name, 10, 20, 42, *compare(matrix, 10, 20, 42)])
            stream.flush()


if __name__ == '__main__':
    main()
