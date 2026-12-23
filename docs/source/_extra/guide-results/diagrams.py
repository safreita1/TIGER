"""Run the tutorials, save their diagrams and draw the three worked examples."""
import os
from pathlib import Path
import runpy

import matplotlib.pyplot as plt
import networkx as nx

from graph_tiger.measures import run_measure
from plan_figures import main as draw_selection


def save(fig, name):
    fig.savefig(name + '.svg', bbox_inches='tight')
    plt.close(fig)


def draw(graph, positions, ax, highlight=()):
    colors = ['#f7bd72' if node in highlight else '#b9e1d8' for node in graph]
    nx.draw_networkx(graph, positions, ax=ax, node_size=630, node_color=colors,
                     edge_color='#486560', width=1.8, font_size=12)
    ax.margins(.15)
    ax.set_axis_off()


def diagrams():
    line = nx.path_graph(7)
    trips = nx.betweenness_centrality(line, normalized=False)
    fig, axes = plt.subplots(2, 1, figsize=(6, 2.5), constrained_layout=True)
    for ax, node in zip(axes, [1, 3]):
        draw(line, {i: (i, 0) for i in line}, ax, [node])
        ax.set_title(f'{trips[node]:g} trips through station {node}')
    save(fig, 'through-trips')

    teams = nx.barbell_graph(4, 0)
    assert run_measure(teams, 'edge_connectivity') == 1
    pos = [(0, 0), (1, 1), (1, -1), (2, 0), (4, 0), (5, 1), (5, -1), (6, 0)]
    fig, ax = plt.subplots(figsize=(6, 2.3))
    draw(teams, dict(enumerate(pos)), ax, [3, 4])
    save(fig, 'team-links')

    ring = nx.cycle_graph(4)
    pos = {0: (0, 0), 1: (1, 1), 2: (2, 0), 3: (1, -1)}
    times = {(0, 1): 10, (1, 2): 2, (2, 3): 2, (0, 3): 2}
    fig, ax = plt.subplots(figsize=(5, 2.8))
    draw(ring, pos, ax)
    nx.draw_networkx_edges(ring, pos, ax=ax, edgelist=[(0, 3)], edge_color='white', width=4)
    nx.draw_networkx_edges(ring, pos, ax=ax, edgelist=[(0, 3)], edge_color='#a64725',
                           style='dashed', width=2)
    nx.draw_networkx_edge_labels(ring, pos, ax=ax, rotate=False,
                                 edge_labels={edge: f'{t} min' for edge, t in times.items()})
    save(fig, 'route-times')


if __name__ == '__main__':
    plt.rcParams['svg.hashsalt'] = 'tiger'
    draw_selection(Path('plan-results'))
    Path('lessons').mkdir()
    os.chdir('lessons')
    vector = {'explore': 'stations', 'importance': 'damage', 'removals': 'removals',
              'weighted_routes': 'trains', '06_process': 'infections', 'results-plots': 'retention'}
    for script in sorted(Path(__file__).resolve().with_name('examples').glob('*.py')):
        print(script.name, flush=True)
        runpy.run_path(str(script), run_name='__main__')
        if script.stem in vector:
            save(plt.gcf(), vector[script.stem])
        plt.close('all')
    diagrams()
