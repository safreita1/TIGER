import os
import platform
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt

from graph_tiger.graphs import karate
from graph_tiger.diffusion import Diffusion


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

            if params['gif_animation'] and platform.system() != 'Windows':
                assert len(list(Path(directory).rglob('*.mp4'))) == 1

            if params.get('gif_snaps'):
                assert {p.stem for p in Path(directory).rglob('gif_snaps/*.pdf')} == {'step_0', 'step_2'}

            assert plt.get_fignums() == figures
        finally:
            os.chdir(cwd)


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


def main():
    test_animation()
    test_transition()
    test_gif_snaps()
    test_force_atlas()
    test_edge_bundling()


if __name__ == '__main__':
    main()


def test_model_summary_and_snapshot_exports(tmp_path, monkeypatch):
    import networkx as nx

    from graph_tiger.attacks import Attack
    from graph_tiger.cascading import Cascading
    from graph_tiger.defenses import Defense

    monkeypatch.chdir(tmp_path)
    figures = plt.get_fignums()
    # Exercise the PDF-only path even on the Linux visualization runner.
    monkeypatch.setattr(platform, 'system', lambda: 'Windows')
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
