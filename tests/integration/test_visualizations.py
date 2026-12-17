import os
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pytest
from matplotlib import animation

from graph_tiger.graphs import karate
from graph_tiger.diffusion import Diffusion


requires_ffmpeg = pytest.mark.skipif(
    not animation.writers.is_available('ffmpeg') and find_spec('imageio_ffmpeg') is None,
    reason='FFmpeg unavailable')
requires_fa2 = pytest.mark.skipif(find_spec('fa2') is None, reason='ForceAtlas2 unavailable')
requires_bundling = pytest.mark.skipif(
    any(find_spec(name) is None for name in ('datashader', 'dask', 'skimage')),
    reason='Edge bundling dependencies unavailable')


def run_test(params):
    cwd = os.getcwd()

    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        try:
            graph = karate()
            figures = plt.get_fignums()
            ds = Diffusion(graph, **params)
            results = ds.run_simulation()

            assert len(results) == params['steps'] + 1

            if params['plot_transition']:
                assert len(list(Path(directory).rglob('*.pdf'))) > 0

            if params['gif_animation']:
                assert len(list(Path(directory).rglob('*.mp4'))) == 1

            if params.get('gif_snaps'):
                assert {p.stem for p in Path(directory).rglob('gif_snaps/*.pdf')} == {'step_0', 'step_2'}

            assert plt.get_fignums() == figures
        finally:
            os.chdir(cwd)


@requires_ffmpeg
def test_animation():
    params = {
        'model': 'SIS',
        'b': 0.00208,
        'd': 0.01,
        'c': 1,
        'runs': 1,
        'steps': 2,
        'seed': 1,

        'diffusion': 'max',
        'method': 'add_edge_random',
        'k': 15,

        'plot_transition': False,
        'gif_animation': True
    }

    run_test(params)


def test_transition():
    params = {
        'model': 'SIS',
        'b': 0.00208,
        'd': 0.01,
        'c': 1,
        'runs': 1,
        'steps': 2,
        'seed': 1,

        'diffusion': 'max',
        'method': 'add_edge_random',
        'k': 15,

        'plot_transition': True,
        'gif_animation': False
    }

    run_test(params)


@requires_ffmpeg
def test_gif_snaps():
    params = {
        'model': 'SIS',
        'b': 0.00208,
        'd': 0.01,
        'c': 1,
        'runs': 1,
        'steps': 2,
        'seed': 1,

        'diffusion': 'max',
        'method': 'add_edge_random',
        'k': 15,

        'plot_transition': False,
        'gif_animation': True,
        'gif_snaps': True
    }

    run_test(params)


@requires_fa2
def test_force_atlas():
    params = {
        'model': 'SIR',
        'b': 0.00208,
        'd': 0.01,
        'c': 1,
        'runs': 1,
        'steps': 2,
        'seed': 1,

        'diffusion': 'max',
        'method': 'add_edge_random',
        'k': 15,

        'edge_style': None,
        'node_style': 'force_atlas',
        'fa_iter': 20,
        'plot_transition': True,
        'gif_animation': False
    }

    run_test(params)


@requires_fa2
@requires_bundling
def test_edge_bundling():
    params = {
        'model': 'SIS',
        'b': 0.00208,
        'd': 0.01,
        'c': 1,
        'runs': 1,
        'steps': 2,
        'seed': 1,

        'diffusion': 'max',
        'method': 'add_edge_random',
        'k': 15,

        'edge_style': 'bundled',
        'node_style': 'force_atlas',
        'fa_iter': 20,
        'plot_transition': True,
        'gif_animation': False
    }

    run_test(params)


@requires_bundling
def test_bundled_layout_preserves_node_labels():
    graph = nx.path_graph([('start', 1), 'middle', 70])
    nx.set_node_attributes(graph, {node: (i, i % 2) for i, node in enumerate(graph)}, 'pos')
    simulation = Diffusion(graph, edge_style='bundled', _prepare_plots=False)
    positions, edges = simulation.get_graph_coordinates()
    assert list(positions) == list(graph)
    assert np.isfinite(edges.x).any()
    assert edges.x.min() == 0 and edges.x.max() == 2


def test_directed_arrows():
    from matplotlib.quiver import Quiver
    from graph_tiger.simulations import _draw_arrows

    fig, ax = plt.subplots()
    try:
        # A path and its reverse need distinguishable arrowheads on the same curve.
        path = np.array([[0., 0.], [.5, .4], [1., 1.], [np.nan, np.nan]])
        _draw_arrows(ax, np.vstack((path, path[-2::-1], path[-1])), 'gray', .8)
        arrows, = [artist for artist in ax.collections if isinstance(artist, Quiver)]
        assert arrows.U[0] > 0 > arrows.U[1] and arrows.V[0] > 0 > arrows.V[1]
        assert arrows.X[0] > arrows.X[1]
    finally:
        plt.close(fig)


def test_influence_plot_preserves_results():
    from graph_tiger.influence import Influence

    simulation = Influence(karate(), seeds=[0], steps=2)
    figures = plt.get_fignums()
    results = np.array([1., 2., 3.])
    with tempfile.TemporaryDirectory() as directory:
        simulation.save_dir = directory
        simulation.plot_results(results)
        assert len(list(Path(directory).glob('*results.pdf'))) == 1
    assert figures == plt.get_fignums()
    assert list(results) == [1., 2., 3.]


def test_experiment_plots_include_initial_state():
    from unittest.mock import patch
    from ..experiments.attacks import attack_experiments
    from ..experiments.defenses import defense_experiments
    from ..experiments.simulations.cascading import sim_cascading
    from ..experiments.simulations.diffusion import sim_diffusion

    graph = karate()
    figures = plt.get_fignums()
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as directory, patch.object(plt, 'show'):
        os.chdir(directory)
        try:
            curves = {'policy': [34, 33, 32]}
            for module in [attack_experiments, defense_experiments]:
                module.plot_results(graph, 2, curves, module.__name__ + ':trial')
            params = dict(steps=2, model='motter_lai', r=.2, k_a=1, attack='id_node',
                          k_d=0, defense=None, robust_measure='largest_connected_component')
            sim_cascading.plot_results(graph, params, curves, experiment='cascade')
            params = dict(model='SIS', diffusion=None, method=None, k=0)
            sim_diffusion.plot_results(graph, params, curves)
            files = list(Path('plots').rglob('*.pdf'))
            assert len(files) == 4 and all(':' not in str(path) for path in files)
            assert plt.get_fignums() == figures
        finally:
            os.chdir(cwd)


def test_simulation_examples_run_the_requested_interventions():
    import runpy
    from unittest.mock import patch
    from graph_tiger import attacks, cascading, defenses, diffusion, graphs
    from graph_tiger.simulations import Simulation

    graph = nx.cycle_graph(50)
    for module in [attacks, defenses, cascading, diffusion]:
        # Exercise graph_loader's parameter checks while keeping the examples offline.
        with patch.dict(graphs.datasets, ky2=lambda: graph), \
                patch.object(graphs, 'download_dataset'), \
                patch.object(graphs, 'electrical', return_value=graph), \
                patch.object(graphs, 'as_733', return_value=graph), \
                patch.object(Simulation, 'get_graph_coordinates', return_value=({}, None)), \
                patch.object(Simulation, 'plot_graph_transition'), \
                patch.object(Simulation, 'create_simulation_gif'), \
                patch.object(Simulation, 'plot_results', autospec=True) as plot:
            runpy.run_path(module.__file__, run_name='__main__')
        model, results = plot.call_args[0]
        assert len(results) == model.prm['steps'] + 1
        if module is defenses:
            assert model.prm['k_d'] == model.prm['steps']
            assert len(model.protected['added']) == model.prm['steps']
    assert nx.utils.graphs_equal(graph, nx.cycle_graph(50))


def test_small_process_plots_and_no_video_path():
    from unittest.mock import patch
    from graph_tiger.cascading import Cascading
    from graph_tiger.influence import Influence

    figures = plt.get_fignums()
    cascade = Cascading(nx.complete_graph(4), attack=None, steps=1)
    assert list(cascade.get_visual_settings(0)[1]) == [20] * 4
    voter = Influence(nx.path_graph(7), model='voter', initial_state={i: i for i in range(7)})
    colors, _, _, _, palette = voter.get_visual_settings(0)
    assert len(set(colors)) == palette.N == 7
    with patch.object(voter, 'plot_network') as draw:
        voter.plot_graph_transition({})
        draw.assert_not_called()
    with tempfile.TemporaryDirectory() as folder:
        empty = Influence(nx.Graph(), seeds=[], steps=0)
        empty.save_dir = folder
        empty.plot_results([0])
        assert len(list(Path(folder).glob('*.pdf'))) == 1
        with patch('matplotlib.animation.writers.is_available', return_value=False), \
                patch.dict(sys.modules, {'imageio_ffmpeg': None}):
            model = Diffusion(nx.path_graph(5), steps=10, seed=13, gif_animation=True, gif_snaps=False)
            model.run_single_sim()
            model.create_simulation_gif()
    assert plt.get_fignums() == figures


def test_plot_preserves_absolute_measure_units():
    from unittest.mock import patch
    from graph_tiger.attacks import Attack

    model = Attack(karate(), steps=2, robust_measure='diameter')
    with tempfile.TemporaryDirectory() as directory, patch.object(plt, 'plot', wraps=plt.plot) as draw:
        model.save_dir = directory
        model.plot_results([5, 4, 3])
        draw.assert_called_once_with([5, 4, 3])
        assert len(list(Path(directory).glob('*results.pdf'))) == 1


def test_plot_preserves_normalized_series():
    from unittest.mock import patch
    from graph_tiger.attacks import Attack

    model = Attack(karate(), steps=2, normalized=True)
    with tempfile.TemporaryDirectory() as directory, patch.object(plt, 'plot', wraps=plt.plot) as draw:
        model.save_dir = directory
        model.plot_results([1., .75, .5])
        draw.assert_called_once_with([1., .75, .5])


def main():
    test_plot_preserves_normalized_series()
    test_plot_preserves_absolute_measure_units()
    test_small_process_plots_and_no_video_path()
    test_simulation_examples_run_the_requested_interventions()
    test_experiment_plots_include_initial_state()
    test_bundled_layout_preserves_node_labels()
    test_directed_arrows()
    test_influence_plot_preserves_results()
    test_animation()
    test_transition()
    test_gif_snaps()
    test_force_atlas()
    test_edge_bundling()


if __name__ == '__main__':
    main()


def test_model_summary_and_snapshot_exports(tmp_path, monkeypatch):
    from graph_tiger.attacks import Attack
    from graph_tiger.cascading import Cascading
    from graph_tiger.defenses import Defense

    monkeypatch.chdir(tmp_path)
    figures = plt.get_fignums()
    # Exercise the PDF-only path even on the Linux visualization runner.
    monkeypatch.setattr('matplotlib.animation.writers.is_available', lambda name: False)
    monkeypatch.setitem(sys.modules, 'imageio_ffmpeg', None)
    params = dict(runs=1, steps=2, seed=3, gif_animation=True, gif_snaps=True, fa_iter=2)
    graph = nx.cycle_graph(6)
    for model, options in [(Cascading, dict(attack='id_node', k_a=1)),
                           (Attack, {}), (Defense, dict(defense='add_edge_random')),
                           (Diffusion, dict(model='SIS', c=.5)),
                           (Diffusion, dict(model='SIR', c=.5, d=1))]:
        simulation = model(graph.copy(), **options, **params)
        result = simulation.run_simulation()
        simulation.plot_results(result)
        target = Path(simulation.save_dir)
        assert any(target.glob('*results*.pdf'))
        assert (target / 'gif_snaps/step_2.pdf').stat().st_size > 1000
        assert figures == plt.get_fignums()
