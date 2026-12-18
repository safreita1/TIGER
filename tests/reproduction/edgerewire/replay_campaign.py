"""Audit saved swaps without importing the TIGER selector or its score functions."""

import argparse
import ast
import csv
from hashlib import sha256
import io
from pathlib import Path
import tarfile
from zipfile import ZipFile

import networkx as nx
import numpy as np
from scipy.io import loadmat
from scipy.sparse import csr_matrix, diags, eye
from scipy.sparse.linalg import LinearOperator, eigsh, splu


def read_matrix(key, archive, snap, konect):
    if key.startswith('O-'):
        name = dict(zip('ABCDEFGHI', '012834567'))[key[-1]]
        with ZipFile(archive) as z:
            raw = z.read('MIOBI Codes/dt_oregon.mat')
        matrix = csr_matrix(loadmat(io.BytesIO(raw))['A' + name], dtype=float)
        matrix = (matrix + matrix.T).astype(bool).astype(float)
        result = nx.from_scipy_sparse_array(matrix)
    else:
        if key.startswith('P-'):
            stamp = {'A': '08', 'B': '09', 'C': '06'}[key[-1]]
            source = snap / ('p2p-Gnutella' + stamp + '.txt')
            records = np.loadtxt(source, dtype=int, usecols=[0, 1])
        else:
            name = 'opsahl-' + ('openflights' if key == 'Flight' else 'usairport')
            with tarfile.open(konect / ('download.tsv.' + name + '.tar.bz2')) as z:
                records = np.loadtxt(z.extractfile(name + '/out.' + name), comments='%', usecols=(0, 1))
        graph = nx.Graph()
        graph.add_edges_from(records.astype(int))
        result = graph.subgraph(max(nx.connected_components(graph), key=len))
    return nx.to_scipy_sparse_array(result, nodelist=sorted(result), dtype=float, format='lil')


def run(key, archive, snap, konect, folder, start, end):
    matrix = read_matrix(key, archive, snap, konect)
    n = matrix.shape[0]
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    digest = sha256(np.asarray(matrix.tocsr().nonzero(), dtype='<i8').tobytes()).hexdigest()
    shift = .005
    previous = None
    errors = []
    residuals = []
    with (folder / (key + '.csv')).open(encoding='utf8') as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 201
    for step, row in enumerate(records[:end + 1]):
        assert int(row['step']) == step and row['graph'] == key
        assert int(row['n']) == n and int(row['m']) * 2 == degree.sum()
        if step:
            old, new = (ast.literal_eval(row[field]) for field in ['removed', 'added'])
            assert len(old) == len(new) == 2
            left = {v for edge in old for v in edge}
            assert len(left) == 4 and left == {v for edge in new for v in edge}
            assert all(matrix[u, v] == 1 for u, v in old) and all(matrix[u, v] == 0 for u, v in new)
            for u, v in old + new:
                matrix[u, v] = matrix[v, u] = int((u, v) in new)
        if step < start:
            continue
        adjacency = matrix.tocsr()
        assert np.array_equal(degree, adjacency.sum(axis=1))
        lap = diags(degree) - adjacency
        solve = splu((lap + shift * eye(n)).tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0)
        inverse = LinearOperator(lap.shape, dtype=float, matvec=solve.solve)
        vals, vectors = eigsh(lap, k=2, sigma=-shift, which='LM', OPinv=inverse, tol=1e-10,
                              v0=np.random.default_rng(step + 310).standard_normal(n))
        residual = float(np.linalg.norm(lap @ vectors[:, 1] - vals[1] * vectors[:, 1]))
        assert abs(vals[0]) < 1e-8 and vals[1] > 0 and residual < 1e-8
        if previous is not None:
            assert vals[1] > previous + 1e-10
        previous = vals[1]
        errors.append(abs(vals[1] - float(row['score'])))
        residuals.append(residual)
    assert errors and all(error < 1e-8 for error in errors)
    print(key, start, end, len(errors), max(errors), max(residuals), digest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    for arg in ['archive', 'snap', 'konect', 'folder']:
        parser.add_argument(arg, type=Path)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=200)
    run(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
