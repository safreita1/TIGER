"""Follow-up checks for specific discrepancies. Keep these separate from results."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.special import logsumexp

from graph_tiger._parallel import init_worker
from .baselines import ranked_pairs
from .core import break_node, graph, robustness
from .data import GRAPHS, METHODS, TARGETS, budgets, load_graph
from .run import write_csv


def netgel(name, archive, snap_dir):
    """What if k positions in a symmetric score matrix count each pair twice?"""
    adj, _ = load_graph(name, archive, snap_dir)
    pts = budgets(name, 4)
    u, v = ranked_pairs(adj, 'NetGel', (max(pts) + 1) // 2)
    initial = robustness(adj)
    result = []
    for k in pts:
        actual = (k + 1) // 2
        final = adj + graph(adj.shape[0], u[:actual], v[:actual])
        if final.nnz - adj.nnz != 2 * actual:
            raise ArithmeticError('Nonedge count mismatch')
        pct = (robustness(final) / initial - 1) * 100
        reference = TARGETS[4]['NetGel'][name] if k == TARGETS[4]['budget'][name] else None
        result.append(dict(graph=name, k=k, unique_edges=actual, change_pct=pct,
                           paper_pct=reference, gap_pp=None if reference is None else pct - reference))
    return result


def cutoff(archive, snap_dir):
    """Enumerate both signs of every eigenvalue tied at the measurement cutoff."""
    adj, _ = load_graph('O-A', archive, snap_dir)
    initial = robustness(adj)
    out = []
    for rc, method in enumerate(METHODS):
        k = TARGETS[3]['budget']['O-A']
        snapshot = next(islice(break_node(adj, k, rc), k - 1, None))
        e = np.linalg.eigvalsh(snapshot().toarray())
        boundary = np.sort(abs(e))[-25]
        tied = e[abs(abs(e) - boundary) < 1e-9]
        greater = e[abs(e) > boundary + 1e-9]
        needed = 25 - len(greater)
        for pos in range(needed + 1):
            neg = needed - pos
            if pos > (tied > 0).sum() or neg > (tied < 0).sum():
                continue
            selected = np.r_[greater, np.full(pos, boundary), np.full(neg, -boundary)]
            pct = 100 * (1 - (logsumexp(selected) - np.log(25)) / initial)
            out.append(dict(graph='O-A', method=method, k=k, abs_cutoff=boundary, tied=len(tied),
                            positive_taken=pos, negative_taken=neg, change_pct=pct,
                            paper_pct=TARGETS[3][method]['O-A']))
    return out


def oregon_i(archive, snap_dir):
    """Cross-check RC@50 with another starting vector and explicit sparse updates."""
    adj, _ = load_graph('O-I', archive, snap_dir)
    n = adj.shape[0]
    v0 = np.random.default_rng(7).normal(size=n)
    k = TARGETS[3]['budget']['O-I']
    initial = robustness(adj)
    count = 0
    for j in range(k):
        if j == 0 or count >= 50:
            count %= 50
            e, vectors = eigsh(adj, 50, which='LM', v0=v0, ncv=115)
            vectors[:, -1] = abs(vectors[:, -1])
        scores = np.exp(e[None, :] - 2 * vectors * (adj @ vectors)).sum(axis=1)
        scores[adj.getnnz(axis=1) == 0] = np.inf
        vertex = scores.argmin()
        # Independent implementation of the full row/column perturbation.
        change = np.ones(n)
        change[vertex] = .5
        e -= 2 * vectors[vertex] * (change @ vectors)
        count += 2 * int(adj.indptr[vertex+1] - adj.indptr[vertex])
        adj.data[adj.indptr[vertex]:adj.indptr[vertex+1]] = 0
        adj.data[adj.indices == vertex] = 0
        adj.eliminate_zeros()
    after = logsumexp(eigsh(adj, 25, which='LM', v0=v0, return_eigenvectors=False)) - np.log(25)
    return [dict(graph='O-I', method=METHODS[1], k=k, seed=7, ncv=115,
                 change_pct=100 * (1 - after / initial), paper_pct=TARGETS[3][METHODS[1]]['O-I'])]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path.home() / 'Downloads' / 'MIOBI Codes.zip')
    parser.add_argument('--snap-dir', type=Path, default=Path('tmp/miobi/snap'))
    parser.add_argument('--out', type=Path, default=Path('results/miobi'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 1), mp_context=get_context('spawn'),
                             initializer=init_worker) as pool:
        alt = pool.submit(oregon_i, args.archive, args.snap_dir)
        ties = pool.submit(cutoff, args.archive, args.snap_dir)
        cases = [pool.submit(netgel, name, args.archive, args.snap_dir) for name in GRAPHS]
        write_csv(args.out / 'cutoff.csv', ties.result())
        write_csv(args.out / 'netgel_check.csv', [r for job in cases for r in job.result()])
        write_csv(args.out / 'oregon_i_check.csv', alt.result())
