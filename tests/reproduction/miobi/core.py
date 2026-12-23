"""Aggregate-only MIOBI experiment, following the released MATLAB routines.

In all three files [naR,naC] = find(isfinite(diffE)) is followed by
diffE(naR,naC) = 0. MATLAB selects the Cartesian product of the two index
vectors. Every row and column has a finite off-diagonal reciprocal, so the
entire correction vanishes. Keep the vectors fixed until the next eigensolve.
"""

from functools import partial
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.special import logsumexp


def eigenpairs(adj, count=50):
    # MATLAB eigs(A,k) defaults to largest magnitude. Put Perron first.
    v0 = np.random.default_rng(42).standard_normal(adj.shape[0])
    e, vectors = eigsh(adj, k=count, which='LM', v0=v0, tol=0)
    vectors = np.ascontiguousarray(vectors[:, ::-1])
    vectors[:, 0] = abs(vectors[:, 0])
    return e[::-1].copy(), vectors


def robustness(adj):
    """The authors' 25-term statistic, not the full-spectrum log average."""
    e, _ = eigenpairs(adj, 25)
    return float(logsumexp(e) - np.log(25))


def endpoints(adj):
    # MATLAB find(triu(A,1)) scans by column, then by row.
    lower = sparse.tril(adj, -1, format='csr')
    lower.sort_indices()
    j, i = lower.nonzero()
    return i, j


def graph(n, u, v):
    upper = sparse.csr_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    return upper + upper.T


def without_nodes(adj, mask):
    keep = sparse.diags((~mask).astype(float), format='csr')
    return keep @ adj @ keep


def break_edge(adj, limit, rc):
    """Yield cumulative results, materializing the remaining graph on demand."""
    p, r = endpoints(adj)
    active = np.ones(len(p), dtype=bool)
    for j in range(limit):
        if j == 0 or (rc and j % 50 == 0):
            p, r = p[active], r[active]
            active = np.ones(len(p), dtype=bool)
            e, vec = eigenpairs(adj if not j else graph(adj.shape[0], p, r))
            factors = np.exp(-2 * vec[p] * vec[r])
        weights = np.exp(e - e.max())
        scores = factors @ weights
        scores[~active] = np.inf
        i = scores.argmin()
        active[i] = False
        e -= 2 * vec[p[i]] * vec[r[i]]
        keep = active.copy()
        yield lambda p=p, r=r, keep=keep: graph(adj.shape[0], p[keep], r[keep])


def break_node(adj, limit, rc):
    removed = np.zeros(adj.shape[0], dtype=bool)
    degree = np.diff(adj.indptr).copy()
    count = 0
    for j in range(limit):
        if j == 0 or (rc and count >= 50):
            count %= 50
            current = without_nodes(adj, removed)
            e, vec = eigenpairs(current)
            sums = current @ vec
            total = vec.sum(axis=0)
        scores = np.exp(-2 * vec * sums) @ np.exp(e - e.max())
        scores[degree == 0] = np.inf
        i = scores.argmin()
        if not np.isfinite(scores[i]):
            raise ValueError('No incident edges left')
        # The archive uses a full row and column of -1 for deltaA, counting
        # the diagonal once, and counts both symmetric entries toward RC@50.
        e -= vec[i] * (2 * total - vec[i])
        count += 2 * int(degree[i])
        neighbors = adj.indices[adj.indptr[i]:adj.indptr[i+1]]
        neighbors = neighbors[~removed[neighbors]]
        sums[neighbors] -= vec[i]
        degree[neighbors] -= 1
        degree[i] = 0
        removed[i] = True
        yield partial(without_nodes, adj, removed.copy())


def best_addition(vec, order, weights, present, size):
    """Exact search within the archive's d_max + k candidate set.

    Bound the omitted suffix using the maximum absolute vector coordinate
    there and the maximum anywhere in the candidate set, separately per mode.
    Only stop if even this upper bound cannot beat the current best.
    """
    width = min(64, size)
    while True:
        subset = order[:width]
        i, j = np.triu_indices(width, 1)
        p, r = subset[i], subset[j]
        free = ~present[p, r]
        if free.any():
            p, r = p[free], r[free]
            scores = np.exp(2 * vec[p] * vec[r]) @ weights
            best = scores.argmax()
            if width == size:
                return p[best], r[best]
            maximum = abs(vec[order[:size]]).max(axis=0)
            tail = abs(vec[order[width:size]]).max(axis=0)
            bound = np.exp(2 * maximum * tail) @ weights
            if scores[best] > bound * (1 + 1e-13):
                return p[best], r[best]
        if width == size:
            raise ValueError('No non-edge within the candidate set')
        width = min(size, width * 2)


def make_edge(adj, limit, rc):
    n = adj.shape[0]
    present = adj.astype(bool).toarray()
    degree = np.diff(adj.indptr).copy()
    p, r = endpoints(adj)
    m = len(p)
    p, r = np.pad(p, (0, limit)), np.pad(r, (0, limit))
    for j in range(limit):
        if j == 0 or (rc and j % 50 == 0):
            e, vec = eigenpairs(adj if not j else graph(n, p[:m], r[:m]))
            order = np.argsort(-vec[:, 0], kind='stable')
        size = min(n, int(degree.max()) + limit)
        a, b = best_addition(vec, order, np.exp(e - e.max()), present, size)
        e += 2 * vec[a] * vec[b]
        p[m], r[m] = a, b
        m += 1
        present[a, b] = present[b, a] = True
        degree[a] += 1
        degree[b] += 1
        yield partial(graph, n, p[:m], r[:m])


def measure(initial, final, table, budget, before, seconds):
    if table in (2, 4):
        delta = (1 if table == 4 else -1) * 2 * budget
        if final.nnz != initial.nnz + delta:
            raise ValueError('Edge budget mismatch')
    if final.diagonal().any() or (final != final.T).nnz or final.max() > 1:
        raise ValueError('Invalid output graph')
    after = robustness(final) if budget else before
    change = (after - before) * (1 if table == 4 else -1) * 100 / before
    if not np.isfinite(change):
        raise ValueError('Nonfinite result')
    return dict(k=budget, before=before, after=after, change_pct=change,
                edges_after=final.nnz // 2, seconds=seconds)


def evaluate(adj, table, rc, checkpoints, before, timing=False):
    """Time selection separately from measuring robustness at checkpoints."""
    if not checkpoints or min(checkpoints) <= 0:
        raise ValueError('Expected positive budgets')
    if table == 4 and len(checkpoints) != 1:
        raise ValueError('MakeEdge uses the final budget during candidate selection')
    stream = {2: break_edge, 3: break_node, 4: make_edge}[table](adj, max(checkpoints), rc)
    results = []
    start = perf_counter()
    for k, snapshot in enumerate(stream, 1):
        if k in checkpoints:
            mark = perf_counter()
            if timing:
                results.append(dict(k=k, seconds=mark - start))
            else:
                results.append(measure(adj, snapshot(), table, k, before, mark - start))
            start += perf_counter() - mark
    return results
