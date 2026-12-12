"""Regenerate the plan comparison from TIGER results. Run from the repository root."""

import csv
from pathlib import Path

import networkx as nx

from graph_tiger.optimization import optimize


def main():
    folder = Path('docs/source/_extra/plan-results')
    folder.mkdir(parents=True, exist_ok=True)
    graph = nx.Graph([(0, 1), (1, 2), (2, 3), (1, 4), (1, 5)])
    positions = [(35, 134), (119, 134), (200, 134), (285, 134), (119, 66), (119, 202)]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1056" height="360" viewBox="0 0 1056 360">',
           '<title>Three additions on the same six-node tree</title>',
           '<desc>Ranked and greedy reach algebraic connectivity one. Joint search reaches two.</desc>',
           '<rect width="100%" height="100%" fill="#f4f7fb"/>',
           '<g font-family="Arial, sans-serif" font-size="16" text-anchor="middle" fill="#142c45">']
    with (folder / 'selection.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['method', 'added', 'evaluations', 'algebraic_connectivity'])
        for i, method in enumerate(['ranked', 'greedy', 'joint']):
            plan = optimize(graph, 'add_edge', 3, 'algebraic_connectivity', 'maximize',
                            method=method, spend='exact', seed=29)
            additions = [edge for action in plan['actions'] for edge in action['added']]
            calls = plan['metadata']['evaluations']
            writer.writerow([method, additions, calls, round(plan['after'], 10)])
            svg.append(f'<g transform="translate({16 + 352 * i},16)">')
            svg.append('<rect width="320" height="288" rx="12" fill="white"/>')
            svg.append(f'<text x="160" y="30" font-size="19" font-weight="bold">{method.title()}</text>')
            for u, v in graph.edges:
                x, y = positions[u]
                a, b = positions[v]
                svg.append(f'<path d="M{x} {y}L{a} {b}" stroke="#8394a6" stroke-width="3"/>')
            for u, v in additions:
                x, y = positions[u]
                a, b = positions[v]
                bend = {(0, 2): 'Q117 30 ', (0, 3): 'Q185 348 ', (1, 3): 'Q203 54 '}.get((u, v), 'L')
                svg.append(f'<path d="M{x} {y}{bend}{a} {b}" fill="none" stroke="#007971" '
                           'stroke-width="3.5" stroke-dasharray="7 4"/>')
            for label, (x, y) in enumerate(positions):
                svg.append(f'<circle cx="{x}" cy="{y}" r="13" fill="#142c45"/>')
                svg.append(f'<text x="{x}" y="{y + 5}" fill="white">{label}</text>')
            svg.append(f'<text x="160" y="269" font-weight="bold">Algebraic connectivity {plan["after"]:.0f}</text></g>')
    svg.append('<text x="528" y="340">Solid lines show the initial tree. Dashed lines show the three additions.</text>')
    svg.append('</g></svg>')
    (folder / 'selection.svg').write_bytes(('\n'.join(svg) + '\n').encode('utf8'))


if __name__ == '__main__':
    main()
