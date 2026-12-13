"""Trace the first disagreement between independent Oregon-I edge-deletion runs."""

import argparse
from hashlib import sha256
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from graph_tiger._parallel import init_worker
from . import core
from .data import load_graph, TARGETS


def trial(job):
    archive, tolerance = job
    original, _ = load_graph('O-I', archive, None)
    initial = core.robustness(original)
    limit = TARGETS[2]['budget']['O-I']
    left, right = core.endpoints(original)
    active = np.ones(len(left), dtype=bool)
    trace = []
    for step in range(limit):
        if step % 50 == 0:
            left, right = left[active], right[active]
            active = np.ones(len(left), dtype=bool)
            matrix = core.graph(original.shape[0], left, right) if step else original
            values, vectors = core.eigenpairs(matrix)
            factors = np.exp(-2 * vectors[left] * vectors[right])
        scores = factors @ np.exp(values - values.max())
        scores[~active] = np.inf
        best = scores.argmin()
        chosen = np.argmax(scores <= scores[best] + tolerance) if tolerance else best
        minimum = scores[best]
        scores[best] = np.inf
        trace.append((int(left[chosen]), int(right[chosen]), float(scores.min() - minimum)))
        active[chosen] = False
        values -= 2 * vectors[left[chosen]] * vectors[right[chosen]]
    result = core.graph(original.shape[0], left[active], right[active])
    digest = sha256(np.array(result.nonzero(), dtype='<i8').tobytes()).hexdigest()
    return trace, dict(change_pct=core.measure(original, result, 2, limit, initial, 0)['change_pct'],
                       graph_sha256=digest)


def summarize(results):
    traces, values = zip(*results)
    for step, choices in enumerate(zip(*traces), 1):
        if len({pair[:2] for pair in choices}) > 1:
            return dict(runs=values, first_disagreement=step, score_margins=[x[2] for x in choices])
    return dict(runs=values, first_disagreement=None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    tolerances = [0., 1e-12]
    jobs = [(args.archive, tolerance) for tolerance in tolerances for _ in range(4)]
    with Pool(len(jobs), initializer=init_worker, maxtasksperchild=1) as pool:
        results = pool.map(trial, jobs, chunksize=1)
    with args.output.open('x', encoding='utf8') as stream:
        json.dump({str(t): summarize(results[4*i:4*i+4]) for i, t in enumerate(tolerances)}, stream, indent=2)


if __name__ == '__main__':
    main()
