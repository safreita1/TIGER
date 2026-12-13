"""Compare one addition on a fixed pool. Keep timing and allocation runs separate."""

import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter
import tracemalloc

import networkx as nx
import numpy as np

from graph_tiger.optimization import optimize


def compare(seed):
    graph = nx.barabasi_albert_graph(50, 2, seed=seed)
    edges = sorted(nx.non_edges(graph))
    rng = np.random.default_rng(seed)
    candidates = [edges[i] for i in rng.choice(len(edges), 80, replace=False)]
    n = len(graph)
    lap = nx.laplacian_matrix(graph, nodelist=list(range(n))).toarray().astype(float)
    # Rebuild every edited spectrum, independently of TIGER and its ranking.
    exact = []
    for u, v in candidates:
        b = np.zeros(n)
        b[u], b[v] = 1, -1
        values = np.linalg.eigvalsh(lap + np.outer(b, b))
        exact.append(n * np.sum(1 / values[1:]))
    baseline = n * np.sum(1 / np.linalg.eigvalsh(lap)[1:])
    for name, options in [('direct', {}), ('signed', {'update': 'low_rank'}),
                          ('probes', {'screen': {'method': 'probes', 'keep': 5, 'probes': 30}})]:
        def search(options=options):
            return optimize(graph, 'add_edge', 1, 'effective_resistance', 'minimize',
                            candidates=candidates, seed=29, numerics=options)

        times = []
        for _ in range(9):
            start = perf_counter()
            plan = search()
            times.append(perf_counter() - start)
        tracemalloc.start()
        try:
            measured = search()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert plan['actions'] == measured['actions']
        index = candidates.index(tuple(plan['actions'][0]['added'][0]))
        assert abs(plan['after'] - exact[index]) < 1e-8
        loss = (exact[index] - min(exact)) / (baseline - min(exact))
        if name != 'probes':
            assert loss < 1e-8
        yield [seed, name, index, plan['after'], plan['metadata']['evaluations'],
               loss, median(times[2:]), min(times[2:]), max(times[2:]), peak]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.output.open('x', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['seed', 'method', 'index', 'score', 'evaluations', 'regret',
                         'median_s', 'minimum_s', 'maximum_s', 'peak_traced_bytes'])
        for seed in range(5):
            writer.writerows(compare(seed))


if __name__ == '__main__':
    main()
