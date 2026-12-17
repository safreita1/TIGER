import runpy
import tempfile
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import pytest

from graph_tiger import graphs
from graph_tiger.defenses import run_defense_method
from graph_tiger.evaluation import evaluate


def test_netgel_exclusions_follow_operating_sites():
    graph = nx.cycle_graph(4)
    case = {'timeline': [{'remove_edges': [(0, 1)]}, {'remove_nodes': [0]},
                         {'defense': 'add_edge_netgel', 'budget': 1}]}
    result = evaluate(graph, scenarios=case, metrics='diameter', trace=True)
    assert result['scores']['diameter'] == 1
    assert result['cases'][0]['trace'][-1]['edges'] == 3
    assert graph.size() == 4

    links = run_defense_method(graph, 'add_edge_netgel', k=1, excluded=[(2, 0), (4, 1)])
    assert set(links['added'][0]) == {1, 3}


def test_unrelated_datasets_package():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / 'datasets').mkdir()
        (root / 'datasets' / '__init__.py').touch()
        package = root / 'graph_tiger'
        package.mkdir()
        module = package / 'graphs.py'
        module.write_bytes(Path(graphs.__file__).read_bytes())
        installed = runpy.run_path(str(module))
        assert installed['graph_dir'] == installed['cache_graph_dir']


def test_custom_cache_paths():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder) / 'data files'
        root.mkdir()
        (root / 'ky2.txt').write_text('P-0\tJ-1\tJ-2\t1\t2\t3\t0\tOpen\t;\n')
        (root / 'as19971108.txt').write_text('0 1\n1 2\n')
        (root / 'p2p-Gnutella08.txt').write_text('0 1\n1 2\n')
        nx.write_gml(nx.path_graph(4), root / 'power.gml')
        for directory in [str(root), root, str(root) + '/']:
            with patch.object(graphs, 'graph_dir', directory), \
                    patch.object(graphs.tempfile, 'TemporaryDirectory', side_effect=PermissionError), \
                    patch('urllib.request.urlretrieve', side_effect=AssertionError('unexpected download')):
                for name, n in [('ky2', 2), ('as_733', 3), ('electrical', 4)]:
                    graph = graphs.graph_loader(name)
                    assert (len(graph), graph.size()) == (n, n - 1)
                arcs = graphs.graph_loader('p2p_gnuetella08', directed=True)
                assert arcs.is_directed() and arcs.size() == 2


def test_incomplete_cache():
    with tempfile.TemporaryDirectory() as folder, patch.object(graphs, 'graph_dir', Path(folder)):
        target = Path(folder, 'ky2.txt')
        with patch('urllib.request.urlretrieve', side_effect=lambda url, path: Path(path).touch()):
            with pytest.raises(ValueError, match='empty'):
                graphs.graph_loader('ky2')
        assert not target.exists()
        target.touch()
        with pytest.raises(ValueError, match='empty'):
            graphs.graph_loader('ky2')
        target.write_text('incomplete row')
        with pytest.raises(ValueError):
            graphs.graph_loader('ky2')
        assert target.read_text() == 'incomplete row'


def test_interrupted_download_is_retryable():
    def interrupted(url, path):
        Path(path).write_bytes(b'incomplete')
        raise OSError('connection interrupted')

    def completed(url, path):
        Path(path).write_bytes(b'complete')

    with tempfile.TemporaryDirectory() as folder, patch.object(graphs, 'graph_dir', folder + '/'):
        with patch('urllib.request.urlretrieve', side_effect=interrupted):
            try:
                graphs.download_dataset('ky2')
            except OSError as error:
                assert 'interrupted' in str(error)
            else:
                raise AssertionError('expected interruption')
        assert not list(Path(folder).iterdir())
        with patch('urllib.request.urlretrieve', side_effect=completed) as request:
            graphs.download_dataset('ky2')
            graphs.download_dataset('ky2')
            assert request.call_count == 1
        assert (Path(folder) / 'ky2.txt').read_bytes() == b'complete'


def test_water_studies_from_file_to_curves():
    from graph_tiger.defenses import Defense
    from graph_tiger.simulations import Simulation
    from ..experiments.attacks import attack_experiments
    from ..experiments.defenses import defense_experiments

    def run_once(sim):
        if isinstance(sim, Defense):
            assert sim.prm['k_d'] == sim.prm['steps']
        return sim.run_single_sim()

    with tempfile.TemporaryDirectory() as folder, patch.object(graphs, 'graph_dir', folder + '/'), \
            patch.object(Simulation, 'get_graph_coordinates', return_value=({}, None)), \
            patch.object(Simulation, 'run_simulation', run_once):
        graph = nx.watts_strogatz_graph(64, 6, .25, seed=7)
        Path(folder, 'ky2.txt').write_text(''.join(
            f'P-{i}\tJ-{u}\tJ-{v}\t1\t2\t3\t0\tOpen\t;\n' for i, (u, v) in enumerate(graph.edges)))
        for study, count in [(defense_experiments, 1), (attack_experiments, 2)]:
            with patch.object(study, 'plot_results') as plot:
                study.main()
            assert plot.call_count == count
            for call in plot.call_args_list:
                loaded, steps, curves = call.args
                assert len(loaded) == len(graph) and len(curves) == 5
                assert all(len(values) == steps + 1 for values in curves.values())


def test_grid_study_loads_a_missing_file():
    from ..experiments.simulations.cascading import sim_cascading

    def download(url, path):
        nx.write_gml(nx.cycle_graph(12), path)

    with tempfile.TemporaryDirectory() as folder, patch.object(graphs, 'graph_dir', folder + '/'), \
            patch('urllib.request.urlretrieve', side_effect=download), \
            patch.object(sim_cascading, 'experiment_redundancy') as study:
        sim_cascading.main()
        assert len(study.call_args.args[0]) == 12


def main():
    test_incomplete_cache()
    test_custom_cache_paths()
    test_water_studies_from_file_to_curves()
    test_grid_study_loads_a_missing_file()
    test_netgel_exclusions_follow_operating_sites()
    test_unrelated_datasets_package()
    test_interrupted_download_is_retryable()


if __name__ == '__main__':
    main()
