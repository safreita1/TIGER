"""Verify the space occupied by each rendered layer in physical coordinates."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import networkx as nx
import numpy as np
import pytest
from scipy.spatial import cKDTree

from graph_tiger.attacks import Attack
from graph_tiger.cascading import Cascading
from graph_tiger.diffusion import Diffusion
from graph_tiger.evaluation import evaluate
from graph_tiger.influence import Influence
from graph_tiger.simulations import plot_timeline


def check_bounds(fig, artist):
    box = artist.get_window_extent(FigureCanvasAgg(fig).get_renderer())
    assert min(box.x0, box.y0) >= -1
    assert box.x1 <= fig.bbox.width + 1
    assert box.y1 <= fig.bbox.height + 1


def test_stable_coordinates():
    graph = nx.path_graph(8)
    nx.set_node_attributes(graph, {v: (v, v % 2) for v in graph}, 'pos')
    sim = Attack(graph, attack='id_node', steps=5, plot_transition=True, _prepare_plots=False)
    sim.run_single_sim()
    fig = plt.figure(figsize=(6.4, 4.8))
    try:
        positions = [graph.nodes[v]['pos'] for v in graph]
        for step in range(6):
            fig.clear()
            sim.draw_graph(step)
            fig.canvas.draw()
            ax = fig.axes[0]
            xy = ax.transData.transform(positions)
            if step == 0:
                initial = xy
            np.testing.assert_allclose(xy, initial, atol=.01)
            check_bounds(fig, ax.get_legend())
    finally:
        plt.close(fig)


def test_crowded_layouts():
    graphs = [nx.empty_graph(1000), nx.star_graph(46), nx.complete_graph(43),
              nx.disjoint_union(nx.path_graph(33), nx.empty_graph(28)),
              nx.barabasi_albert_graph(520, 2, seed=19)]
    for graph in graphs:
        sim = Diffusion(graph, plot_transition=True, _prepare_plots=False)
        fig = plt.figure(figsize=(9, 9))
        try:
            sim.draw_graph(0)
            fig.canvas.draw()
            coords = fig.axes[0].transData.transform(list(sim.node_pos.values()))
            separation = cKDTree(coords).query(coords, k=2)[0][:, 1]
            assert np.min(separation) > 1
            assert np.median(separation) > 4
        finally:
            plt.close(fig)


def test_legend_bounds():
    graph = nx.path_graph(34)
    for count in [7, 34]:
        states = {v: 'Service district with identifier ' + str(v % count) for v in graph}
        sim = Influence(graph, model='voter', tracked_state=states[0], initial_state=states,
                        plot_transition=True, _prepare_plots=False)
        for size in [(3.7, 3.3), (6.4, 4.8), (9, 9), (11, 4)]:
            fig = plt.figure(figsize=size)
            try:
                nodes = sim.draw_graph(0)
                fig.canvas.draw()
                ax = fig.axes[0]
                check_bounds(fig, ax.title)
                check_bounds(fig, ax.get_legend())
                if size[0] >= 9:
                    assert states[0] in ax.get_legend().get_texts()[1].get_text()
                assert len(set(map(tuple, nodes.get_facecolors()))) == len(ax.get_legend().get_texts())
            finally:
                plt.close(fig)


def test_small_frame_markers():
    graph = nx.karate_club_graph()
    sim = Cascading(graph, model='crucitti', k_a=2, attack='id_node', r=.25,
                    seed=19, plot_transition=True, _prepare_plots=False)
    fig, ax = plt.subplots(figsize=(3.7, 3.3))
    try:
        nodes = sim.draw_graph(0)
        fig.canvas.draw()
        points = ax.transData.transform(list(sim.node_pos.values()))
        minimum = cKDTree(points).query(points, k=2)[0][:, 1].min() * 72 / fig.dpi
        failed = ax.collections[-1]
        assert len(failed.get_offsets()) == 2
        for markers in [nodes, failed]:
            diameter = np.sqrt(markers.get_sizes().max()) + max(markers.get_linewidths())
            assert diameter <= minimum
    finally:
        plt.close(fig)


@pytest.mark.parametrize('count', [1, 3, 8])
def test_timeline_panels(count):
    graph = nx.cycle_graph(8)
    events = [dict(remove_edges=[e]) for e in graph.edges]
    report = evaluate(graph, scenarios={'timeline': events}, trace='graph', trials=2, seed=13)
    figures = plt.get_fignums()
    with patch('matplotlib.figure.Figure.savefig', autospec=True) as save:
        plot_timeline(report, 'timeline.pdf', trial=1, steps=range(count))
        fig = save.call_args[0][0]
    assert plt.get_fignums() == figures
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert len(axes) == count and fig.get_figwidth() <= 16
    key = fig.texts[0]
    check_bounds(fig, key)
    renderer = canvas.get_renderer()
    for ax in axes:
        check_bounds(fig, ax.title)
        assert not key.get_window_extent(renderer).overlaps(ax.title.get_window_extent(renderer))
        assert ax.get_aspect() == 1
        np.testing.assert_allclose(ax.get_xlim(), axes[0].get_xlim())
        np.testing.assert_allclose(ax.get_ylim(), axes[0].get_ylim())


def test_summary_cleanup():
    graph = nx.path_graph(12)
    figures = plt.get_fignums()
    for cls in [Diffusion, Influence, Cascading]:
        sim = cls(graph, runs=1, steps=0, _prepare_plots=False)
        with tempfile.TemporaryDirectory() as folder:
            sim.save_dir = folder
            with patch.object(plt, 'savefig') as save:
                sim.plot_results([1])
                assert save.called
            with pytest.raises(OSError):
                sim.save_dir = str(Path(folder) / 'absent')
                sim.plot_results([1])
            assert plt.get_fignums() == figures


def test_save_directory_created_on_first_write():
    with tempfile.TemporaryDirectory() as folder:
        sim = Diffusion(nx.path_graph(3), runs=1, steps=1)
        output = Path(folder) / 'plots'
        sim.save_dir = str(output)
        curve = sim.run_simulation()
        assert not output.exists()
        sim.plot_results(curve)
        assert len(list(output.glob('*.pdf'))) == 1


def test_single_observation():
    sim = Diffusion(nx.path_graph(3), steps=0, _prepare_plots=False)
    axes = []
    with patch.object(plt, 'savefig', side_effect=lambda *args, **kwargs: axes.append(plt.gca())):
        sim.plot_results([1])
    ax = axes[0]
    assert ax.lines[0].get_marker() not in [None, 'None', '']
    assert 'SIS' in ax.get_title()


def test_experiment_axes():
    from ..experiments.simulations.cascading import sim_cascading
    from ..experiments.simulations.diffusion import sim_diffusion

    graph = nx.path_graph(4)
    axes = []
    with patch.object(plt, 'show'), patch.object(plt, 'savefig', side_effect=lambda path: axes.append(plt.gca())):
        sim_diffusion.plot_results(graph, dict(model='SIS', diffusion=None, method=None, k=0), {1: [2, 0]})
        params = dict(model='motter_lai', steps=1, attack='id_node', k_a=1, defense=None,
                      k_d=0, r=.2, robust_measure='diameter')
        sim_cascading.plot_results(graph, params, {1: [3, 2]}, experiment='long_experiment_name')
    assert axes[0].get_yscale() == 'linear' and axes[0].get_ylim()[0] == 0
    assert list(axes[1].lines[0].get_ydata()) == [3, 2]
    assert axes[1].get_ylim()[1] >= 3
    for ax in axes:
        ax.figure.canvas.draw()
        check_bounds(ax.figure, ax.title)


def test_approximation_plot():
    from ..experiments.robustness import approximation_experiments as study

    with pytest.raises(ValueError, match='pair'):
        study.plot_results([], np.empty((0, 1)), 'graph', ['diameter'], 4, 2, 2)
    names = ['average_vertex_betweenness', 'average_vertex_betweenness_approx']
    graph = nx.path_graph(7)
    assert study.run(graph, names, 2, seed=37) == study.run(graph, names, 2, seed=37)
    axes = []
    with patch.object(plt, 'show'), patch.object(plt, 'savefig', side_effect=lambda path: axes.append(plt.gca())):
        data = np.array([[3., 3.001], [4., 4.]])
        names = ['number_spanning_trees', 'number_spanning_trees_approx']
        study.plot_results([2, 4], data, 'graph', names, 4, 2, 2)
    np.testing.assert_allclose(axes[0].lines[0].get_ydata(), [.001, 0])
    assert axes[0].get_ylim()[0] <= 0
    assert axes[0].get_yscale() != 'log'


def main():
    test_stable_coordinates()
    test_crowded_layouts()
    test_legend_bounds()
    test_small_frame_markers()
    test_timeline_panels()
    test_summary_cleanup()
    test_save_directory_created_on_first_write()
    test_single_observation()
    test_experiment_axes()
    test_approximation_plot()


if __name__ == '__main__':
    main()
