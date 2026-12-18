"""Compare saved full-spectrum decreases with independent sparse Laplacian solves."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg


def verify(path):
    with np.load(path, allow_pickle=False) as data:
        summary = json.loads(str(data['summary']))
        n = summary['n']
        edges, candidates = data['edges'], data['candidates']
        expected, resistance = data['exact'], data['resistance']
    assert len(candidates) == len(expected) == len(resistance) == 200
    u, v = edges.T
    upper = coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    adjacency = (upper + upper.T).tocsr()
    laplacian = diags(adjacency.sum(axis=1).A1) - adjacency
    estimates, pairs, residuals = [], [], []
    for a, b in candidates:
        assert a != b and not adjacency[a, b]
        rhs = np.zeros(n)
        rhs[a], rhs[b] = 1, -1
        x, info = cg(laplacian, rhs, rtol=1e-10)
        assert info == 0
        x -= x.mean()
        residuals.append(np.linalg.norm(laplacian @ x - rhs))
        pairs.append(x[a] - x[b])
        estimates.append(n * (x @ x) / (1 + pairs[-1]))
    max_residual = float(np.max(residuals))
    assert max_residual < 1e-8
    assert np.allclose(estimates, expected, rtol=1e-8, atol=1e-8)
    assert np.allclose(pairs, resistance, rtol=1e-8, atol=1e-8)
    digest = sha256(np.asarray(adjacency.nonzero(), dtype='<i8').tobytes()).hexdigest()
    return dict(graph=summary['graph'], nodes=n, edges=len(edges), candidates=len(candidates),
                candidates_sha256=sha256(np.asarray(candidates, dtype='<i8').tobytes()).hexdigest(),
                adjacency_sha256=digest, max_residual=max_residual,
                max_relative_error=float(np.max(abs(estimates / expected - 1))),
                max_pair_error=float(np.max(abs(pairs - resistance))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = verify(args.input)
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2)


if __name__ == '__main__':
    main()
