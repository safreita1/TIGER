"""Rebuild the Seattle road closure and flood experiments."""

import argparse
import ast
import csv
import json
from math import cos, hypot, radians
from pathlib import Path

import networkx as nx
import numpy as np

from graph_tiger._parallel import ordered, workers
from graph_tiger.evaluation import evaluate


def input_file(root, suffix):
    matches = [path for path in root.rglob('*' + suffix) if path.is_file()]
    if len(matches) != 1:
        raise ValueError('Expected one file ending in {} under {}'.format(suffix, root))
    return matches[0]


def check(args):
    roads, flood, step = args
    graph = nx.Graph()
    with roads.open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            dx = (float(row['u_lon']) - float(row['v_lon'])) * cos(radians(47.64))
            dy = float(row['u_lat']) - float(row['v_lat'])
            graph.add_edge(int(row['u']), int(row['v']), mapped=float(row['length_km']),
                           projected=max(111.2 * hypot(dx, dy), 0.005))
    assert (len(graph), graph.size()) == (2016, 3163)
    if step == 'flood':
        ids = json.loads(flood.read_text(encoding='utf8'))['junctions']
    else:
        ids = sorted(graph, key=lambda u: -graph.degree(u))[:step]
    case = {'remove_nodes': ids}
    metrics = ['reachable_pair_retention', 'detour_fraction', 'retained_efficiency', 'largest_connected_component']
    scores = evaluate(graph, metrics=metrics, scenarios=case,
                      edge_fields={'distance': 'mapped' if step == 'flood' else 'projected'})['scores']
    row = [step] + [scores[m] for m in metrics]
    if step == 'flood':
        pairs = len(graph) * (len(graph) - 1) // 2
        assert len(ids) == 11 and row[4] == 1901
        assert round(row[1] * pairs) == (2005 * 2004 // 2) - 197704
        assert round((row[1] - row[2]) * pairs) == 41
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('resources', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    roads = input_file(args.resources, 'seattle-arterial-road.csv')
    flood = input_file(args.resources, 'seattle-flood-junctions.json')
    source = input_file(args.resources, 'road_selection_example.py')
    jobs = [(roads, flood, i) for i in list(range(61)) + ['flood']]
    rows = [row for _, row in ordered(check, jobs, workers(args.workers))]
    expected = {e.targets[0].id: np.array(ast.literal_eval(e.value))
                for e in ast.parse(source.read_text(encoding='utf-8-sig')).body
                if isinstance(e, ast.Assign) and isinstance(e.targets[0], ast.Name)
                and e.targets[0].id in ['RETAINED', 'LARGEST_COMPONENT_SIZES']}
    result = np.asarray(rows[:-1])
    assert np.array_equal(result[:, 4], expected['LARGEST_COMPONENT_SIZES'])
    error = abs(result[:, 1:4] - expected['RETAINED'][:, :3]).max(axis=0)
    print('Maximum absolute errors', error)
    assert np.all(error < 1e-6)
    with args.output.open('x', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['closure', 'retention', 'within_1.5', 'efficiency', 'largest'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()
