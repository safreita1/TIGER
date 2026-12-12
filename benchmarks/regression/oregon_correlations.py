"""Run the NetMelt perturbation comparison on the nine matched MIOBI matrices."""

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import networkx as nx

from experiments.robustness.miobi.data import load_graph
from experiments.robustness.netgel_paper_reproduction import run_dataset


def compare(job):
    archive, letter, bidirected, trials = job
    matrix, info = load_graph('O-' + letter, archive, None)
    graph = nx.from_scipy_sparse_array(matrix)
    rows = run_dataset('Oregon-' + letter, graph, trials=trials, bidirected=bidirected)
    for row in rows:
        row['csr_sha256'] = info['csr_sha256']
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--trials', type=int, default=100)
    args = parser.parse_args()
    jobs = [(args.archive, letter, mode, args.trials)
            for letter in 'IHGFEDCBA' for mode in [True, False]]
    with Pool(args.workers) as pool:
        results = pool.map(compare, jobs, chunksize=1)
    rows = [row for group in results for row in group]
    assert len(rows) == 90 and all(row['exact_paper_fingerprint'] for row in rows)
    assert all(-1.0000001 <= row['observed_correlation'] <= 1.0000001 for row in rows)
    with args.output.open('x', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
