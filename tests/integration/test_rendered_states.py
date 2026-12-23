"""Check the state drawn in a frame as well as the file on disk."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import networkx as nx
import numpy as np
import pytest

from graph_tiger.attacks import Attack
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense
from graph_tiger.diffusion import Diffusion
from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize


def drawn_edges(sim, step):
    fig, axes = plt.subplots()
    try:
        sim.draw_graph(step)
        points = {tuple(xy): v for v, xy in sim.node_pos.items()}
        return {frozenset(points[tuple(p)] for p in line)
                for edges in axes.collections if isinstance(edges, LineCollection)
                for line in edges.get_segments()}
    finally:
        plt.close(fig)


def test_changed_links():
    graph = nx.cycle_graph(8)
    nx.set_node_attributes(graph, nx.circular_layout(graph), 'pos')
    for cls, options in [(Attack, dict(attack='id_edge')),
                         (Attack, dict(attack='id_node', defense='add_edge_random', k_d=1)),
                         (Defense, dict(attack='id_edge', k_a=1, defense='add_edge_random', k_d=2)),
                         (Defense, dict(attack=None, defense='rewire_edge_random', k_d=2))]:
        sim = cls(graph, steps=2, seed=17, plot_transition=True, _prepare_plots=False, **options)
        expected = set(map(frozenset, sim.graph_.edges))
        sim.run_single_sim()
        assert drawn_edges(sim, 0) == expected
        assert drawn_edges(sim, 2) == set(map(frozenset, sim.graph_.edges)) != expected


def test_load_color_and_failures():
    g = nx.path_graph(4)
    sim = Cascading(g, model='local_load_sharing', initial_load=dict(enumerate([0, 50, 100, 20])),
                    initial_failures=[3], capacities=dict.fromkeys(g, 100), plot_transition=True,
                    _prepare_plots=False)
    fig = plt.figure()
    try:
        nodes = sim.draw_graph(0)
        fig.canvas.draw()
        assert nodes.get_clim() == (0, 1)
        assert len(set(map(tuple, nodes.get_facecolors()))) >= 3
        assert fig.axes[0].get_legend() is not None
        assert len(drawn_edges(sim, 0)) == 2
    finally:
        plt.close(fig)


def test_unusable_routes():
    graph = nx.cycle_graph(4)
    nx.set_edge_attributes(graph, 1., 'speed')
    graph[0][3]['speed'] = .5
    with patch('graph_tiger.cascading.run_attack_method', return_value=[1]):
        sim = Cascading(graph, model='crucitti', trips=[(0, 2, 6)], edge_fields={'efficiency': 'speed'},
                        attack='id_node', k_a=1, steps=1, plot_transition=True, _prepare_plots=False)
        sim.run_single_sim()
    assert len(drawn_edges(sim, 0)) == 2
    assert len(drawn_edges(sim, 1)) == 0


def test_infection_frame_states():
    graph = nx.path_graph(['a', 'b', 'c'])
    nx.set_node_attributes(graph, {v: (i, 0) for i, v in enumerate(graph)}, 'pos')
    sim = Diffusion(graph, model='SIR', c=0, b=1, d=1, steps=3, _prepare_plots=False)
    sim.infected = {'a'}
    assert sim.run_single_sim() == [0, 1, 2, 3]
    for step, states in enumerate([[1, 0, 0], [.5, 1, 0], [.5, .5, 1], [.5, .5, .5]]):
        fig, ax = plt.subplots()
        try:
            nodes = sim.draw_graph(step)
            fig.canvas.draw()
            assert np.array_equal(nodes.get_offsets(), [[0, 0], [1, 0], [2, 0]])
            assert np.allclose(nodes.get_facecolors(), nodes.to_rgba(np.array(states)))
            labels = [text.get_text() for text in ax.get_legend().get_texts()]
            assert labels == ['Susceptible', 'Immune', 'Infected']
        finally:
            plt.close(fig)


def test_summary_units():
    for model in ['SIS', 'SIR']:
        sim = Diffusion(nx.path_graph(4), model=model, _prepare_plots=False)
        with patch.object(plt, 'savefig') as save:
            axes = []
            save.side_effect = lambda *args: axes.append(plt.gca())
            sim.plot_results([0, 2, 0])
        assert 'fraction' in axes[0].get_ylabel().lower()
        assert axes[0].get_yscale() == 'linear' and axes[0].get_ylim() == (0, 1)
        assert list(axes[0].lines[0].get_ydata()) == [0, .5, 0]


def test_small_layouts():
    for g in [nx.empty_graph(0), nx.empty_graph(1), nx.path_graph(2), nx.empty_graph(8),
              nx.disjoint_union(nx.cycle_graph(5), nx.path_graph(4))]:
        sim = Diffusion(g, _prepare_plots=False)
        coords, _ = sim.get_graph_coordinates()
        assert len(set(tuple(np.round(p, 7)) for p in coords.values())) == len(g)
        if not g.size():
            sim.prm['edge_style'] = 'bundled'
            assert sim.get_graph_coordinates()[1] is None


def test_video_frames():
    sim = Attack(nx.cycle_graph(6), attack='id_edge', steps=2, gif_animation=True, _prepare_plots=False)
    sim.run_single_sim()
    observed = []
    def capture(writer):
        observed.append(sum(len(c.get_segments()) for c in plt.gca().collections
                            if isinstance(c, LineCollection)))
    with patch('platform.system', return_value='Windows'), \
            patch('matplotlib.animation.writers.is_available', return_value=True), \
            patch('matplotlib.animation.FFMpegWriter.saving'), \
            patch('matplotlib.animation.FFMpegWriter.grab_frame', capture):
        sim.create_simulation_gif()
    assert observed == [6, 5, 4]


def test_encoder_fallback():
    pytest.importorskip('imageio_ffmpeg')
    sim = Attack(nx.cycle_graph(4), attack='id_edge', steps=2, runs=1, gif_animation=True, seed=5)
    with tempfile.TemporaryDirectory() as folder:
        sim.save_dir = folder
        with patch('matplotlib.animation.writers.is_available', return_value=False):
            sim.run_simulation()
        movie, = Path(folder).glob('*.mp4')
        assert movie.stat().st_size > 1000 and movie.read_bytes()[4:8] == b'ftyp'


def test_timeline_plot():
    from graph_tiger.simulations import plot_timeline

    graph = nx.path_graph(4)
    nx.set_node_attributes(graph, nx.circular_layout(graph), 'pos')
    plan = optimize(graph, 'add_edge', 1, 'diameter', 'minimize')
    cases = {'timeline': [{'decision': 'initial'}, {'remove_nodes': [1]}]}
    report = evaluate(graph, plan, scenarios=cases, trace='graph')
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / 'plan.pdf'
        with pytest.raises(ValueError, match='trace'):
            plot_timeline(evaluate(graph), output)
        with pytest.raises(ValueError, match='event'):
            plot_timeline(report, output, steps=[])
        plot_timeline(report, output)
        assert output.stat().st_size > 1000
    assert [len(r['graph'].edges) for r in report['cases'][0]['trace']] == [4, 2]


def main():
    test_infection_frame_states()
    test_changed_links()
    test_load_color_and_failures()
    test_unusable_routes()
    test_summary_units()
    test_small_layouts()
    test_video_frames()
    test_encoder_fallback()
    test_timeline_plot()


if __name__ == '__main__':
    main()
