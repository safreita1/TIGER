"""Static rankings for the competitors in section 5.1. No original scripts supplied."""

from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg.lapack import dpotrf, dpotri
from scipy.sparse.linalg import LinearOperator, eigsh

from .core import endpoints, graph, measure, without_nodes


def perron(adj):
    v0 = np.random.default_rng(42).standard_normal(adj.shape[0])
    return abs(eigsh(adj, k=1, which='LA', v0=v0, tol=1e-12)[1][:, 0])


def pagerank(adj, degrees):
    n = len(degrees)
    x = np.full(n, 1 / n)
    for _ in range(500):
        y = adj @ (x / np.maximum(1, degrees))
        y = .85 * (y + x[degrees == 0].sum() / n) + .15 / n
        if np.linalg.norm(x - y, 1) < 1e-12:
            return y
        x = y
    raise RuntimeError('PageRank failed to converge')


def resistance(adj, p, r):
    """Exact edge resistances from a grounded Laplacian, omitting leaves."""
    keep = np.diff(adj.indptr) > 1
    out = np.ones(len(p))
    mask = keep[p] & keep[r]
    if not mask.any():
        return out
    reduced = adj[keep][:, keep]
    _, labels = sparse.csgraph.connected_components(reduced, directed=False)
    pins = np.unique(labels, return_index=True)[1]
    lap = sparse.csgraph.laplacian(reduced).toarray(order='F')
    lap[pins, pins] += 1
    factor, info = dpotrf(lap, overwrite_a=True, clean=False)
    if info:
        raise ValueError('Failed to factor grounded Laplacian')
    inv, info = dpotri(factor, overwrite_c=True)
    if info:
        raise ValueError('Failed to invert grounded Laplacian')
    index = keep.cumsum() - 1
    a, b = index[p[mask]], index[r[mask]]
    out[mask] = inv[a, a] + inv[b, b] - 2 * inv[a, b]
    return out.round(12)


def common_neighbors(adj, p, r):
    # A sparse row per edge can be expensive for high-degree vertices.
    neighbors = [set(adj.indices[a:b]) for a, b in zip(adj.indptr, adj.indptr[1:])]
    return np.array([len(neighbors[a] & neighbors[b]) for a, b in zip(p, r)])


def edge_scores(adj, method, p, r, d):
    if method == 'Betweenness':
        import igraph
        g = igraph.Graph(n=adj.shape[0], edges=list(zip(p.tolist(), r.tolist())))
        return np.asarray(g.edge_betweenness(directed=False))
    if method == 'Resistance':
        return resistance(adj, p, r)
    if method == 'Embeddedness':
        return common_neighbors(adj, p, r)
    if method == 'NetMelt':
        v = perron(adj)
        return v[p] * v[r]
    if method == 'Rich-Poor':
        return abs(d[p] - d[r])
    if method in ('Rich-Rich', 'Poor-Poor'):
        return d[p] * d[r] * (1 if method == 'Rich-Rich' else -1)
    if method == 'LineDeg':
        return d[p] + d[r] - 2
    # Implicit line graph. Incidence transpose times incidence minus 2I.
    if method in ('LineEig', 'LinePage'):
        m = len(p)
        inc = sparse.csr_matrix((np.ones(m * 2), (np.r_[p, r], np.tile(np.arange(m), 2))),
                                shape=(len(d), m))
        line = LinearOperator((m, m), matvec=lambda x: inc.T @ (inc @ x) - 2 * x, dtype=float)
        if method == 'LineEig':
            return perron(line)
        return pagerank(line, d[p] + d[r] - 2)
    raise KeyError(method)


def node_scores(adj, method, p, r, d):
    if method == 'MaxDegree':
        return d
    if method == 'PageRank':
        return pagerank(adj, d)
    if method == '1stEigVecCentrality':
        return perron(adj)
    if method == 'ClusterCoef':
        counts = common_neighbors(adj, p, r)
        incident = np.bincount(np.r_[p, r], np.tile(counts, 2), minlength=len(d))
        return incident / np.maximum(1, d * (d - 1))
    raise KeyError(method)


def random_pairs(adj, k, rng):
    n = adj.shape[0]
    existing = set(zip(*endpoints(adj)))
    if not 0 < k <= n * (n - 1) // 2 - len(existing):
        raise ValueError('Expected a positive budget within the available nonedges')
    chosen = []
    while len(chosen) < k:
        for a, b in np.sort(rng.integers(adj.shape[0], size=(k + 32, 2)), axis=1):
            if a != b and (a, b) not in existing:
                chosen.append((a, b))
                existing.add((a, b))
                if len(chosen) == k:
                    break
    return np.array(chosen).T


def top_indices(values, k):
    if len(values) <= k:
        return np.argsort(-values, kind='stable')
    cutoff = np.partition(values, len(values) - k)[-k]
    high = np.flatnonzero(values > cutoff)
    ties = np.flatnonzero(values == cutoff)[:k - len(high)]
    return np.r_[high[np.argsort(-values[high], kind='stable')], ties]


def ranked_pairs(adj, method, k):
    """Global top k nonedges, processed in blocks to cap peak memory."""
    n = adj.shape[0]
    x = perron(adj) if method == 'NetGel' else np.diff(adj.indptr).astype(float)
    scores = np.empty(0)
    indices = np.empty(0, dtype=np.int64)
    for start in range(0, n, 128):
        rows = np.arange(start, min(start + 128, n))
        if method == 'Rich-Poor':
            block = abs(x[rows, None] - x)
        else:
            block = x[rows, None] * x
            if method == 'Poor-Poor':
                block *= -1
        block[rows[:, None] <= np.arange(n)] = -np.inf
        block[adj[rows].nonzero()] = -np.inf
        take = top_indices(block.ravel(), k)
        values = np.r_[scores, block.ravel()[take]]
        ids = np.r_[indices, start * n + take]
        select = top_indices(values, k)
        scores, indices = values[select], ids[select]
    if len(scores) != k or not np.isfinite(scores).all():
        raise ValueError('Insufficient nonedges')
    return indices % n, indices // n


def benchmark(adj, table, method, trial, points, before):
    n = adj.shape[0]
    rng = np.random.default_rng([42, n, table, trial])
    start = perf_counter()
    d = np.diff(adj.indptr)
    p, r = endpoints(adj)
    if table == 4:
        a, b = (random_pairs(adj, max(points), rng) if method == 'Random'
                else ranked_pairs(adj, method, max(points)))
    elif method == 'Random':
        order = rng.permutation(len(p) if table == 2 else n)
    else:
        scoring = edge_scores if table == 2 else node_scores
        order = np.argsort(-scoring(adj, method, p, r, d), kind='stable')
    seconds = perf_counter() - start
    rows = []
    for k in points:
        if table == 2:
            final = graph(n, p[order[k:]], r[order[k:]])
        elif table == 3:
            mask = np.zeros(n, dtype=bool)
            mask[order[:k]] = True
            final = without_nodes(adj, mask)
        else:
            final = adj + graph(n, a[:k], b[:k])
        rows.append(measure(adj, final, table, k, before, seconds))
    return rows
