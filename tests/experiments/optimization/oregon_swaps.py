"""Optional fresh selection on supplied Oregon matrices. No archive code is executed."""

import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
from zipfile import ZipFile

import networkx as nx
import numpy as np
from scipy import sparse
from scipy.io import loadmat
from scipy.sparse.linalg import eigsh

from graph_tiger.optimization import optimize


def score(graph):
    laplacian = nx.laplacian_matrix(graph).astype(float)
    start = np.random.RandomState(29).normal(size=len(graph))
    values, vectors = eigsh(laplacian, k=2, sigma=-1e-5, which='LM', tol=1e-12, v0=start)
    assert np.linalg.norm(laplacian @ vectors[:, 1] - values[1] * vectors[:, 1]) < 1e-8
    return values[1]


def run(archive, output, swaps):
    with ZipFile(archive) as z:
        raw = z.read('MIOBI Codes/dt_oregon.mat')
    assert sha256(raw).hexdigest() == '43788e695e449639d55f68c2ddce99a524d5e1b5059236906804754ead847728'
    matrices = loadmat(io.BytesIO(raw), variable_names=['A0', 'A1'], spmatrix=True)
    with output.open('x', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['graph', 'step', 'removed', 'added', 'estimate', 'verified', 'score', 'gain_pct'])
        for i, label in enumerate(['A', 'B']):
            matrix = sparse.csr_matrix(matrices['A' + str(i)], dtype=float)
            matrix = matrix.maximum(matrix.T)
            matrix.data.fill(1)
            graph = nx.from_scipy_sparse_array(matrix)
            initial = previous = score(graph)
            degrees = dict(graph.degree())
            print(label, len(graph), graph.size(), initial, flush=True)
            plan = optimize(graph, 'rewire_edge', swaps, 'algebraic_connectivity', 'maximize',
                            mode='degree_preserving', method='edgerewire', connectivity='require',
                            budget_unit='swaps', seed=29)
            for step, action in enumerate(plan['actions'], 1):
                for edge in action['removed']:
                    graph.remove_edge(*edge)
                assert all(not graph.has_edge(*edge) for edge in action['added'])
                graph.add_edges_from(action['added'])
                assert nx.is_connected(graph) and dict(graph.degree()) == degrees
                value = score(graph)
                gains = plan['metadata']['gains'][step - 1]
                assert value > previous + 1e-10
                assert abs(value - previous - gains['verified']) < 1e-8
                writer.writerow([label, step, action['removed'], action['added'],
                                 gains['estimated'], gains['verified'], value, 100 * (value / initial - 1)])
                previous = value
            assert plan['spent'] == swaps and abs(previous - plan['after']) < 1e-8
            print(label, plan['spent'], previous, 100 * (previous / initial - 1), flush=True)


def export_scores(output, scores):
    """Save the public score trajectory without any input edge lists."""

    with output.open(newline='', encoding='utf8') as source, scores.open('x', newline='', encoding='utf8') as target:
        fields = ['graph', 'step', 'estimate', 'verified', 'score', 'gain_pct']
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(csv.DictReader(source))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--swaps', type=int, default=40)
    parser.add_argument('--scores', type=Path, help='optional new file for score trajectories')
    args = parser.parse_args()
    run(args.archive, args.output, args.swaps)
    if args.scores:
        export_scores(args.output, args.scores)


if __name__ == '__main__':
    main()
