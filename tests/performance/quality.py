"""Record per-candidate error and decision quality on fixed addition pools."""

import argparse
import csv
from time import perf_counter
import tracemalloc

import networkx as nx
import numpy as np
from scipy.special import logsumexp
from scipy.stats import spearmanr

from graph_tiger.indices import resistance_estimates
from graph_tiger.measures import run_measure


def exact(graph, metric):
    matrix = nx.to_numpy_array(graph, weight=None)
    if metric == 'natural_connectivity':
        return logsumexp(np.linalg.eigvalsh(matrix)) - np.log(len(graph))
    lap = np.diag(matrix.sum(axis=1)) - matrix
    return len(graph) * np.trace(np.linalg.pinv(lap, hermitian=True))


def compare(name, graph, edges, metric, method, k, seed):
    """Compare predicted changes with full recomputation of every candidate."""

    base = exact(graph, metric)
    sign = 1 if metric == 'natural_connectivity' else -1

    def gains(score, initial):
        values = []
        for edge in edges:
            changed = graph.copy()
            changed.add_edge(*edge)
            values.append(sign * (score(changed) - initial))
        return np.array(values)

    truth = gains(lambda g: exact(g, metric), base)
    tracemalloc.start()
    start = perf_counter()
    try:
        if method == 'truncated':
            def score(g):
                return run_measure(g, metric, raw=True, k=k, seed=seed)
            predicted = gains(score, score(graph))
        else:
            predicted = resistance_estimates(graph, edges, probes=k, seed=seed)['decrease']
        elapsed = perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    error = np.abs(predicted - truth)
    expected = np.argsort(-truth, kind='stable')
    ranked = np.argsort(-predicted, kind='stable')
    top = min(5, len(edges))
    overlap = len(set(expected[:top]) & set(ranked[:top])) / top
    regret = truth.max() - truth[ranked[0]]
    verified = truth.max() - max(truth[i] for i in ranked[:top])
    return dict(graph=name, n=len(graph), candidates=len(edges), metric=metric, method=method,
                k=k, seed=seed, mae=error.mean(), max_absolute=error.max(),
                relative_l1=error.sum() / np.abs(truth).sum(), spearman=spearmanr(truth, predicted)[0],
                overlap5=overlap, regret=regret, verified_regret=verified,
                seconds=elapsed, python_peak_bytes=peak)


def pools():
    graphs = [('preferential', nx.barabasi_albert_graph(48, 2, seed=13)),
              ('small_world', nx.connected_watts_strogatz_graph(48, 4, .2, seed=41)),
              ('karate', nx.karate_club_graph())]
    for name, graph in graphs:
        nx.set_edge_attributes(graph, 1, 'weight')
        pool = sorted(tuple(sorted(e)) for e in nx.non_edges(graph))
        indices = np.random.default_rng(42).choice(len(pool), size=32, replace=False)
        edges = [pool[i] for i in indices]
        yield name, graph, edges


def run():
    for name, graph, edges in pools():
        for metric in ('natural_connectivity', 'effective_resistance'):
            for k in (4, 8, 16, len(graph)):
                yield compare(name, graph, edges, metric, 'truncated', k, 42)
            if metric == 'effective_resistance':
                for k in (8, 32, 128, 512):
                    for seed in (7, 19, 42):
                        yield compare(name, graph, edges, metric, 'probes', k, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output')
    args = parser.parse_args()
    with open(args.output, 'w', newline='') as stream:
        writer = None
        for row in run():
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == '__main__':
    main()
