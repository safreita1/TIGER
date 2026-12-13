"""Single-stream probe quality against exact grounded solves for 200 nonedges."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
from scipy.sparse.linalg import splu

from graph_tiger.indices import resistance_estimates


def fixture(model, size):
    if model == 'grid':
        rows, cols = {2000: (40, 50), 3000: (47, 63), 10000: (86, 116), 30000: (150, 200)}[size]
        graph = nx.grid_2d_graph(rows, cols)
    elif model == 'blocks':
        half = size // 2
        a, b = 8.8 / (half - 1), 5 / half ** 2
        graph = nx.stochastic_block_model([half, half], [[a, b], [b, a]], seed=1)
    elif model == 'regular':
        graph = nx.random_regular_graph(4, size, seed=1)
    elif model == 'ws':
        graph = nx.connected_watts_strogatz_graph(size, 6, .1, seed=1)
    elif model == 'er':
        graph = nx.gnp_random_graph(size, 8.8 / (size - 1), seed=1)
    elif model == 'ba':
        graph = nx.barabasi_albert_graph(size, 2, seed=1)
    else:
        raise ValueError(model)
    if model in ['er', 'blocks']:
        graph = graph.subgraph(max(nx.connected_components(graph), key=len)).copy()
    return nx.convert_node_labels_to_integers(graph)


def reference(graph, edges):
    n = len(graph)
    lap = nx.laplacian_matrix(graph, nodelist=range(n)).astype(float).tocsc()
    factor = splu(lap[:-1, :-1], permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0)
    scores = []
    for u, v in edges:
        rhs = np.zeros(n)
        rhs[u], rhs[v] = 1, -1
        x = np.r_[factor.solve(rhs[:-1]), 0]
        x -= x.mean()
        assert np.linalg.norm(lap @ x - rhs) < 1e-7
        scores.append(n * (x @ x) / (1 + x[u] - x[v]))
    return np.asarray(scores)


def identity(graph, edges):
    """Fingerprints for the integer relabeling and the ordered candidate pool."""

    matrix = nx.to_scipy_sparse_array(graph, nodelist=range(len(graph)), format='csr')
    matrix.sort_indices()
    return dict(networkx=nx.__version__, numpy=np.__version__,
                adjacency_sha256=sha256(np.asarray(matrix.nonzero(), dtype='<i8').tobytes()).hexdigest(),
                candidates_sha256=sha256(np.asarray(edges, dtype='<i8').tobytes()).hexdigest())


def run(graph, model, size):
    n = len(graph)
    if n * (n - 1) // 2 - graph.size() < 200:
        raise ValueError('probe study requires at least 200 nonedges')
    rng = np.random.default_rng(11)
    edges = set()
    while len(edges) < 200:
        u, v = sorted(rng.choice(n, 2, replace=False))
        if not graph.has_edge(u, v):
            edges.add((u, v))
    edges = sorted(edges)
    start = perf_counter()
    exact = reference(graph, edges)
    result = dict(model=model, size=size, n=n, m=graph.size(), exact_s=perf_counter() - start,
                  exact_best=float(exact.max()), candidates=len(edges))
    result.update(identity(graph, edges))
    for count in [30, 100]:
        start = perf_counter()
        estimates = resistance_estimates(graph, edges, probes=count, seed=12345)
        scores = estimates['decrease']
        shortlist = np.argsort(scores)[-5:]
        result[str(count)] = dict(regret=float(1 - max(exact[shortlist]) / exact.max()),
                                  hit=bool(exact.argmax() in shortlist),
                                  median_relative_error=float(np.median(abs(scores / exact - 1))),
                                  seconds=perf_counter() - start)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('size', type=int)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run(fixture(args.model, args.size), args.model, args.size)
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2)


if __name__ == '__main__':
    main()
