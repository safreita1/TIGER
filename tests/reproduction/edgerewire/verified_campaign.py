"""Select and independently check 200 degree-preserving swaps on each paper graph.

Run one process per graph, with a single BLAS thread per process. Input archives
are read as data. Output contains the actual ordered edits for local replay.
"""

import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
import tarfile
from time import perf_counter
from zipfile import ZipFile

import networkx as nx
import numpy as np
from scipy.io import loadmat
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import eigsh, LinearOperator, splu

from graph_tiger.optimization import optimize


FILES = {
    'P-A': ('p2p-Gnutella08.txt', 'fecc14ef3c36ac13210bf9618cec773d7354ec9b033fe716a3af3fb815049499'),
    'P-B': ('p2p-Gnutella09.txt', '8946466913c327f1e56d71be0c781c3f6e1f2a4638f42d60b18a0c8bfb9c2b76'),
    'P-C': ('p2p-Gnutella06.txt', '98b9272c97fa6764553e93526a9c91f50e4bf666eb5d311e10702f5e156c0f5b'),
    'Flight': ('opsahl-openflights', '3827492aaa7d489b3906448c83185de9caf755ed62d7ed39abc4fbad7f7ce980'),
    'Airport': ('opsahl-usairport', '05b4c5965cfd654c29695bdff4da33c422350f5d63fb4336617b46e951659cc1')
}
ORDER = dict(zip(['O-' + key for key in 'ABCDEFGHI'], [0, 1, 2, 8, 3, 4, 5, 6, 7]))


def read_graph(name, archive, snap, konect):
    if name in ORDER:
        with ZipFile(archive) as z:
            raw = z.read('MIOBI Codes/dt_oregon.mat')
        assert sha256(raw).hexdigest() == '43788e695e449639d55f68c2ddce99a524d5e1b5059236906804754ead847728'
        key = 'A' + str(ORDER[name])
        matrix = csr_matrix(loadmat(io.BytesIO(raw), variable_names=[key])[key], dtype=float)
        matrix = matrix.maximum(matrix.T)
        matrix.data.fill(1)
        graph = nx.from_scipy_sparse_array(matrix)
    else:
        file, digest = FILES[name]
        path = snap / file if name.startswith('P-') else konect / ('download.tsv.' + file + '.tar.bz2')
        assert sha256(path.read_bytes()).hexdigest() == digest
        if name.startswith('P-'):
            graph = nx.read_edgelist(path, nodetype=int, data=False)
        else:
            with tarfile.open(path) as z:
                data = np.loadtxt(z.extractfile(file + '/out.' + file), comments='%', usecols=(0, 1))
            graph = nx.Graph()
            graph.add_edges_from(data.astype(int))
    graph = graph.subgraph(max(nx.connected_components(graph), key=len))
    return nx.convert_node_labels_to_integers(nx.from_scipy_sparse_array(
        nx.to_scipy_sparse_array(graph, nodelist=sorted(graph), dtype=float)))


def independent(graph):
    matrix = nx.laplacian_matrix(graph).astype(float)
    factor = splu((matrix + 0.01 * eye(len(graph))).tocsc(), permc_spec='MMD_AT_PLUS_A')
    inverse = LinearOperator(matrix.shape, dtype=float, matvec=factor.solve)
    values, vectors = eigsh(matrix, k=2, sigma=-0.01, OPinv=inverse, which='LM',
                            v0=np.random.default_rng(871).normal(size=len(graph)))
    assert abs(values[0]) < 1e-9 and np.linalg.norm(matrix @ vectors[:, 1] - values[1] * vectors[:, 1]) < 1e-8
    return values[1]


def run(graph, name, target, budget):
    start = perf_counter()
    initial = current = independent(graph)
    degrees = dict(graph.degree())
    with target.open('x', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['graph', 'step', 'n', 'm', 'score', 'gain_pct', 'independent', 'seconds', 'removed', 'added'])
        writer.writerow([name, 0, len(graph), graph.size(), initial, 0, initial, 0, [], []])
        stream.flush()
        for step in range(0, budget, 10):
            plan = optimize(graph, 'rewire_edge', min(10, budget - step), 'algebraic_connectivity', 'maximize',
                            mode='degree_preserving', method='edgerewire', connectivity='require',
                            budget_unit='swaps', seed=29)
            assert abs(current - plan['before']) < 1e-8
            for offset, move in enumerate(plan['actions'], 1):
                for edge in move['removed']:
                    graph.remove_edge(*edge)
                assert all(not graph.has_edge(*edge) for edge in move['added'])
                graph.add_edges_from(move['added'])
                assert nx.is_connected(graph) and dict(graph.degree()) == degrees
                gain = plan['metadata']['gains'][offset - 1]['verified']
                assert gain > 1e-10
                current += gain
                check = ''
                if step + offset in [40, 99, 100, 199, 200, budget] or (
                        plan['remaining'] and offset == plan['spent']):
                    check = independent(graph)
                    assert abs(current - check) < 1e-8
                writer.writerow([name, step + offset, len(graph), graph.size(), current,
                                 100 * (current / initial - 1), check, perf_counter() - start,
                                 move['removed'], move['added']])
            stream.flush()
            assert abs(plan['after'] - current) < 1e-8
            if plan['remaining']:
                print(name, step + plan['spent'], plan['stop_reason'])
                break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('graph', choices=list(ORDER) + list(FILES))
    for key in ['archive', 'snap', 'konect', 'output']:
        parser.add_argument(key, type=Path)
    parser.add_argument('--budget', type=int, default=200)
    args = parser.parse_args()
    graph = read_graph(args.graph, args.archive, args.snap, args.konect)
    run(graph, args.graph, args.output, args.budget)


if __name__ == '__main__':
    main()
