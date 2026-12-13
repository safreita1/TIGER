"""Reproduce the approximation-quality experiment from Tong et al. (2012).

The paper reports Pearson correlations between the actual leading eigenvalue
after deleting a random set of ``k`` edges and its first-order perturbation
estimate.  The number of random repetitions and random seed were not reported,
so both are explicit here.  Exact paper mode also verifies every input graph's
published node/edge fingerprint before doing any computation.

The original data URL cited by the paper is offline.  Its archived nine-week
Oregon collection does not match Table 2, so this runner never silently treats
those different snapshots as the paper inputs.  Supply the exact edge lists as
``Oregon-A`` through ``Oregon-I`` (an optional extension is allowed), or use
``--allow-other-data`` for a method reproduction on another graph.
"""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import networkx as nx
import numpy as np
import scipy
from scipy.sparse.linalg import eigs, eigsh

from graph_tiger.edge_manipulation import (
    get_edge_spectral_scores,
    leading_eigenpair,
)


PAPER_FINGERPRINTS = {
    'Oregon-A': (633, 1086),
    'Oregon-B': (1503, 2810),
    'Oregon-C': (2504, 4723),
    'Oregon-D': (2854, 4932),
    'Oregon-E': (3995, 7710),
    'Oregon-F': (5296, 10097),
    'Oregon-G': (7352, 15665),
    'Oregon-H': (10860, 23409),
    'Oregon-I': (13947, 30584),
}

PAPER_CORRELATIONS = {
    'Oregon-A': (0.999, 0.997, 0.995, 0.973, 0.924),
    'Oregon-B': (0.999, 0.999, 0.998, 0.993, 0.988),
    'Oregon-C': (1.000, 0.999, 0.999, 0.996, 0.991),
    'Oregon-D': (0.999, 0.999, 0.999, 0.994, 0.988),
    'Oregon-E': (1.000, 0.999, 0.999, 0.998, 0.995),
    'Oregon-F': (1.000, 0.999, 0.999, 0.998, 0.997),
    'Oregon-G': (1.000, 0.999, 0.999, 0.999, 0.998),
    'Oregon-H': (1.000, 1.000, 0.999, 0.999, 0.999),
    'Oregon-I': (1.000, 1.000, 0.999, 0.999, 0.999),
}

PAPER_BUDGETS = (10, 50, 100, 500, 1000)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_oregon_graph(path):
    """Read a whitespace- or colon-delimited undirected Oregon edge list."""

    path = Path(path)
    with path.open(encoding='utf-8') as stream:
        lines = (line.partition('#')[0].strip() for line in stream)
        first = next((line for line in lines if line), '')
    delimiter = ':' if ':' in first else None
    graph = nx.read_edgelist(path, comments='#', delimiter=delimiter, nodetype=str.strip)
    graph.remove_edges_from(nx.selfloop_edges(graph))
    if not graph or not nx.is_connected(graph):
        raise ValueError('{} is not connected'.format(path))
    return graph


def verify_paper_fingerprint(name, graph):
    """Require exact agreement with Table 2's undirected graph sizes."""

    if name not in PAPER_FINGERPRINTS:
        raise ValueError("dataset name must be one of Oregon-A through Oregon-I")
    expected = PAPER_FINGERPRINTS[name]
    observed = (graph.number_of_nodes(), graph.number_of_edges())
    if observed != expected:
        raise ValueError(
            '{} has {} nodes/{} edges; the paper reports {}/{}'.format(
                name, observed[0], observed[1], expected[0], expected[1]
            )
        )


def _spectral_radius(graph):
    """Compute the unweighted Perron eigenvalue, including after disconnection."""

    nodes = list(graph.nodes)
    if hasattr(nx, 'to_scipy_sparse_array'):
        matrix = nx.to_scipy_sparse_array(
            graph, nodelist=nodes, weight=None, dtype=float, format='csr'
        )
    else:
        matrix = nx.to_scipy_sparse_matrix(
            graph, nodelist=nodes, weight=None, dtype=float, format='csr'
        )
    if len(nodes) <= 3:
        values = (np.linalg.eigvals(matrix.toarray()) if graph.is_directed()
                  else np.linalg.eigvalsh(matrix.toarray()))
        return float(np.max(values.real))
    if graph.is_directed():
        return float(np.real(eigs(
            matrix, k=1, which='LR', v0=np.ones(len(nodes)),
            return_eigenvectors=False, tol=1e-9
        )[0]))
    return float(eigsh(
        matrix, k=1, which='LA', v0=np.ones(len(nodes)),
        return_eigenvectors=False, tol=1e-9
    )[0])


def approximation_correlation(graph, budget, trials=100, seed=0):
    """Measure Table 3's random-deletion perturbation correlation."""

    if budget <= 0 or budget > graph.number_of_edges():
        raise ValueError('budget must be between 1 and the number of edges')
    if budget == graph.number_of_edges():
        raise ValueError('deleting all edges leaves no variation for a correlation')
    if trials < 2:
        raise ValueError('trials must be at least 2 to compute a correlation')

    leading, _, _, _ = leading_eigenpair(graph)
    edges = list(graph.edges)
    scores = get_edge_spectral_scores(graph, edges)
    rng = np.random.RandomState(seed)
    actual = []
    approximate = []
    for _ in range(trials):
        positions = rng.choice(len(edges), budget, replace=False)
        removed = [edges[position] for position in positions]
        changed = graph.copy()
        changed.remove_edges_from(removed)
        actual.append(_spectral_radius(changed))
        approximate.append(leading - sum(scores[edge] for edge in removed))
    for values in (actual, approximate):
        if not np.isfinite(values).all() or np.allclose(values, values[0], atol=1e-12, rtol=1e-12):
            raise ValueError('correlation requires finite values with variation in both series')
    return float(np.corrcoef(actual, approximate)[0, 1])


def run_dataset(name, graph, budgets=PAPER_BUDGETS, trials=100, seed=0,
                require_paper_fingerprint=True, bidirected=True):
    """Run all requested budgets and return tidy result dictionaries."""

    if require_paper_fingerprint:
        verify_paper_fingerprint(name, graph)
    matches = (graph.number_of_nodes(), graph.number_of_edges()) == PAPER_FINGERPRINTS.get(name)
    study_graph = graph.to_directed() if bidirected else graph
    rows = []
    for budget in budgets:
        if budget > study_graph.number_of_edges():
            continue
        observed = approximation_correlation(
            study_graph, budget, trials=trials, seed=seed + budget
        )
        reported = None
        if matches and budget in PAPER_BUDGETS:
            reported = PAPER_CORRELATIONS[name][PAPER_BUDGETS.index(budget)]
        rows.append({
            'dataset': name,
            'nodes': graph.number_of_nodes(),
            'edges': graph.number_of_edges(),
            'adjacency_entries': study_graph.number_of_edges(),
            'edge_deletion_unit': ('directed adjacency entry' if bidirected
                                   else 'undirected physical edge'),
            'budget': budget,
            'trials': trials,
            'seed': seed + budget,
            'observed_correlation': observed,
            'paper_correlation': reported,
            'absolute_difference': (None if reported is None
                                    else abs(observed - reported)),
            'exact_paper_fingerprint': matches,
        })
    if not rows:
        raise ValueError('no requested budget fits the graph')
    return rows


def _find_dataset(directory, name):
    matches = [path for path in Path(directory).iterdir()
               if path.is_file() and path.stem.lower() == name.lower()]
    if len(matches) != 1:
        raise FileNotFoundError(
            'expected exactly one file named {} (with any extension) in {}'.format(
                name, directory
            )
        )
    return matches[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', help='edge-list file or directory with Oregon-A through Oregon-I')
    parser.add_argument('--name', help='dataset label when data is one file')
    parser.add_argument('--trials', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--budgets', type=int, nargs='+', default=list(PAPER_BUDGETS))
    parser.add_argument('--output', default='netgel-paper-table3.csv')
    parser.add_argument(
        '--allow-other-data', action='store_true',
        help='run the published method without claiming an exact dataset reproduction'
    )
    parser.add_argument(
        '--undirected-edges', action='store_true',
        help='delete physical undirected edges instead of the paper\'s bidirected adjacency entries'
    )
    args = parser.parse_args(argv)

    data = Path(args.data)
    if data.is_dir():
        named_paths = [(name, _find_dataset(data, name))
                       for name in PAPER_FINGERPRINTS]
    else:
        named_paths = [(args.name or data.stem, data)]

    rows = []
    for name, path in named_paths:
        graph = read_oregon_graph(path)
        rows.extend(run_dataset(
            name, graph, budgets=tuple(args.budgets), trials=args.trials,
            seed=args.seed, require_paper_fingerprint=not args.allow_other_data,
            bidirected=not args.undirected_edges
        ))

    fieldnames = list(rows[0])
    with Path(args.output).open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        'paper': 'https://doi.org/10.1145/2396761.2396795',
        'experiment': 'Table 3 first-order approximation correlation',
        'trials': args.trials,
        'base_seed': args.seed,
        'budgets': args.budgets,
        'bidirected': not args.undirected_edges,
        'exact_paper_fingerprint_required': not args.allow_other_data,
        'inputs': [
            {'dataset': name, 'path': str(path), 'sha256': _sha256(path)}
            for name, path in named_paths
        ],
        'versions': {
            'python': platform.python_version(),
            'networkx': nx.__version__,
            'numpy': np.__version__,
            'scipy': scipy.__version__,
        },
    }
    metadata_path = Path(args.output).with_suffix('.metadata.json')
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + '\n', encoding='utf-8'
    )
    for row in rows:
        print(
            '{dataset} k={budget}: observed={observed_correlation:.6f}, '
            'paper={paper_correlation}, exact_input={exact_paper_fingerprint}'.format(**row)
        )


if __name__ == '__main__':
    main()
