import runpy
import tempfile
from pathlib import Path
from unittest.mock import patch

import networkx as nx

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


def test_defense_study_uses_one_edit_per_step():
    from tests.experiments.defenses import defense_experiments as study

    with patch.object(study, 'graph_loader', return_value=nx.path_graph(60)), \
            patch.object(study, 'plot_results'), patch.object(study, 'Defense') as model:
        study.main()
        assert model.call_count == 5
        for call in model.call_args_list:
            assert call.kwargs.get('k_d') == call.kwargs['steps']


def main():
    test_defense_study_uses_one_edit_per_step()
    test_netgel_exclusions_follow_operating_sites()
    test_unrelated_datasets_package()
    test_interrupted_download_is_retryable()


if __name__ == '__main__':
    main()
