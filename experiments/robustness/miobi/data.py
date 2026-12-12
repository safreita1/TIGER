"""Inputs, published targets and budget grids for the MIOBI benchmarks."""

import csv
import gzip
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy import io as sio, sparse

PAPER = 'https://www.andrew.cmu.edu/user/lakoglu/pubs/14-sdm-miobi.pdf'
MAT = 'MIOBI Codes/dt_oregon.mat'
MAT_HASH = '43788e695e449639d55f68c2ddce99a524d5e1b5059236906804754ead847728'
SNAP = 'https://snap.stanford.edu/data/p2p-Gnutella{}.txt.gz'
# Key, source matrix or SNAP day, vertices, undirected edges (Table 1).
GRAPHS = {
    'O-A': ('A0', 633, 1086),
    'O-B': ('A1', 1503, 2810),
    'O-C': ('A2', 2504, 4723),
    'O-D': ('A8', 2854, 4932),
    'O-E': ('A3', 3995, 7710),
    'O-F': ('A4', 5296, 10097),
    'O-G': ('A5', 7352, 15665),
    'O-H': ('A6', 10860, 23409),
    'O-I': ('A7', 13947, 30584),
    'G-A': ('08', 6301, 20777),
    'G-B': ('09', 8114, 26013),
    'G-C': ('06', 8717, 31525),
    'G-D': ('05', 8846, 31839),
    'G-E': ('04', 10876, 39994),
}
METHODS = ('MIOBI-Naive', 'MIOBI-RC@50')
TASKS = {2: 'BreakEdge', 3: 'BreakNode', 4: 'MakeEdge'}
TIMING = {2: (10, 50, 100, 500, 1000), 3: (1, 3, 6, 10, 20), 4: (10, 50, 100, 200, 350)}


def published():
    targets = {t: {} for t in TASKS}
    with Path(__file__).with_name('published.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            table, name = int(row.pop('table')), row.pop('method')
            if list(row) != list(GRAPHS) or name in targets[table]:
                raise ValueError('Invalid reference table')
            cast = int if name == 'budget' else float
            targets[table][name] = {key: cast(val) for key, val in row.items()}
    return targets


TARGETS = published()


def budgets(name, table):
    """Use printed k. Infer the other Figure 1 points from the axes."""
    k = TARGETS[table]['budget'][name]
    if name not in ('O-G', 'G-D'):
        return [k]
    n, m = GRAPHS[name][1:]
    count = (2 * m if name == 'O-G' else m) if table == 2 else n
    divisor = 1000 if table == 3 else 100
    return sorted({k} | {int(count * x / divisor + 0.5) for x in (1, 5, 10, 15, 25)})


def load_graph(name, archive, snap_dir):
    key, n, m = GRAPHS[name]
    if name.startswith('O'):
        with ZipFile(archive) as source:
            raw = source.read(MAT)
        if hashlib.sha256(raw).hexdigest() != MAT_HASH:
            raise ValueError('Unexpected dt_oregon.mat file')
        matrix = sio.loadmat(io.BytesIO(raw), variable_names=[key], spmatrix=False)[key]
        adj = sparse.csr_matrix(matrix, dtype=float)
        source = MAT + '#' + key
    else:
        source = SNAP.format(key)
        path = Path(snap_dir) / source.split('/')[-1]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(source, timeout=60) as response:
                raw = response.read()
            gzip.decompress(raw)
            path.write_bytes(raw)
        raw = path.read_bytes()
        edges = np.loadtxt(io.BytesIO(gzip.decompress(raw)), dtype=np.int32)
        if edges.shape != (m, 2):
            raise ValueError(f'Unexpected SNAP edge count for {name}')
        # 04 has three unused IDs. Compact labels without losing any components.
        ids, indices = np.unique(edges.ravel(), return_inverse=True)
        rows, cols = indices.reshape(-1, 2).T
        adj = sparse.csr_matrix((np.ones(m), (rows, cols)), shape=(len(ids),) * 2)
    adj = adj.maximum(adj.T).tocsr()
    adj.data.fill(1.)
    adj.sort_indices()
    if adj.shape != (n, n) or adj.nnz != 2 * m or adj.diagonal().any():
        raise ValueError(f'{name} does not match Table 1, expected {n} vertices and {m} edges')
    facts = dict(graph=name, source=source, nodes=n, edges=m,
                 components=int(sparse.csgraph.connected_components(adj, directed=False)[0]),
                 sha256=hashlib.sha256(raw).hexdigest(),
                 csr_sha256=hashlib.sha256(adj.indptr.tobytes() + adj.indices.tobytes()).hexdigest())
    return adj, facts
