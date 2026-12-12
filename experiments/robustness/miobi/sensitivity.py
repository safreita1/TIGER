"""Independent Oregon-I check of the refresh counter and node perturbation.

The alternative conventions are sensitivity checks only. The archive's
original settings and published targets remain unchanged.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.special import logsumexp

from experiments.robustness.miobi.data import TARGETS, load_graph


def run(archive, counter, shift):
    matrix, _ = load_graph('O-I', archive, None)
    n = matrix.shape[0]
    start = np.random.default_rng(37).normal(size=n)

    def statistic():
        vals = eigsh(matrix, 25, which='LM', v0=start, ncv=89, return_eigenvectors=False)
        return float(logsumexp(vals) - np.log(25))

    before = statistic()
    budget = TARGETS[3]['budget']['O-I']
    count, refreshes = 0, 0
    for step in range(budget):
        if not step or count >= 50:
            count = 0 if counter == 'reset' else count % 50
            values, basis = eigsh(matrix, 50, which='LM', v0=start, ncv=127)
            refreshes += 1
        products = basis * (matrix @ basis)
        scores = logsumexp(values - 2 * products, axis=1)
        degrees = np.diff(matrix.indptr)
        scores[degrees == 0] = np.inf
        i = int(scores.argmin())
        if shift == 'incident':
            values -= 2 * products[i]
        else:
            values -= basis[i] * (2 * basis.sum(axis=0) - basis[i])
        count += int(degrees[i]) * (1 if counter == 'distinct' else 2)
        matrix.data[matrix.indices == i] = 0
        matrix.data[matrix.indptr[i]:matrix.indptr[i + 1]] = 0
        matrix.eliminate_zeros()
    return [counter, shift, budget, refreshes, 100 * (1 - statistic() / before),
            TARGETS[3]['MIOBI-RC@50']['O-I']]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--counter', choices=['archive', 'reset', 'distinct'], default='archive')
    parser.add_argument('--shift', choices=['archive', 'incident'], default='archive')
    args = parser.parse_args()
    row = run(args.archive, args.counter, args.shift)
    with args.output.open('x', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['counter', 'perturbation', 'budget', 'solves', 'change_pct', 'paper_pct'])
        writer.writerow(row)


if __name__ == '__main__':
    main()
