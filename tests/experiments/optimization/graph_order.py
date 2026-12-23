"""Compare vertex deletion, isolation and connected-component projection."""

import argparse
import csv
import math
from pathlib import Path

import networkx as nx
import numpy as np

from graph_tiger.evaluation import evaluate
from ...accuracy.test_graph_order import spectral_reference
from .spectral import OBJECTIVES


def states():
    for graph in nx.graph_atlas_g():
        n = len(graph)
        if n < 3 or not nx.is_connected(graph):
            continue
        initial = evaluate(graph, metrics=OBJECTIVES)['scores']
        for v in graph:
            remaining = graph.copy()
            remaining.remove_node(v)
            connected = nx.is_connected(remaining)
            case = {'remove_nodes': [v]}
            deleted = evaluate(graph, metrics=OBJECTIVES, scenarios=case)['scores']
            isolated = evaluate(graph, metrics=OBJECTIVES, scenarios={'remove_edges': list(graph.edges(v))})['scores']
            component = max(nx.connected_components(remaining), key=len)
            projected = deleted if connected else evaluate(graph, metrics=OBJECTIVES, scenarios=case,
                                                           disconnected='largest_component')['scores']
            expected = spectral_reference(remaining)
            np.testing.assert_allclose([deleted[k] for k in OBJECTIVES], [expected[k] for k in OBJECTIVES],
                                       atol=1e-10, rtol=1e-9)
            # Isolation adds one zero adjacency eigenvalue to the deletion spectrum.
            natural = math.log(((n - 1) * math.exp(deleted['natural_connectivity']) + 1) / n)
            assert math.isclose(isolated['natural_connectivity'], natural, abs_tol=1e-10)
            assert isolated['number_spanning_trees'] == isolated['algebraic_connectivity'] == 0
            assert math.isinf(isolated['effective_resistance'])
            row = dict(atlas=graph.name, vertex=v, n=n, connected=int(connected), largest=len(component))
            for prefix, scores, size in [('base', initial, n), ('delete', deleted, n - 1),
                                         ('isolate', isolated, n), ('largest', projected, len(component))]:
                row.update({prefix + '_' + key: scores[key] for key in OBJECTIVES})
                r, trees = scores['effective_resistance'], scores['number_spanning_trees']
                row[prefix + '_mean_resistance'] = r / math.comb(size, 2) if size > 1 else None
                row[prefix + '_log_trees_per_node'] = math.log(trees) / size if trees > 0 else None
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = list(states())
    with (args.output / 'graph-order.csv').open('x', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    valid = [r for r in rows if r['connected']]
    lower = [r for r in valid if r['delete_effective_resistance'] < r['base_effective_resistance'] - 1e-9]
    reversed_mean = [r for r in lower if r['delete_mean_resistance'] > r['base_mean_resistance'] + 1e-9]
    print(len({r['atlas'] for r in rows}), 'graphs,', len(rows), 'deletions,', len(valid), 'connected')
    print(len(lower), 'lower totals,', len(reversed_mean), 'lower totals but higher means')


if __name__ == '__main__':
    main()
