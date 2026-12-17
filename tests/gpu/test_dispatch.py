"""Check missing hardware, selection limits and independent eigenpair residuals."""

import subprocess

import networkx as nx
import numpy as np
import pytest

from graph_tiger import utils


def test_system_probe_failures(monkeypatch):
    monkeypatch.setattr(utils.shutil, 'which', lambda _: None)
    assert not utils.system_gpu_status()['available']
    monkeypatch.setattr(utils.shutil, 'which', lambda _: 'nvidia-smi')
    for code, text in [(1, ''), (0, 'missing fields'), (0, 'GPU, 100, invalid')]:
        reply = subprocess.CompletedProcess([], code, stdout=text, stderr='')
        monkeypatch.setattr(utils.subprocess, 'run', lambda *args, reply=reply, **kwargs: reply)
        result = utils.system_gpu_status()
        assert not result['available'] and result['reason']


def test_backend_availability_and_limits(monkeypatch):
    graph = nx.path_graph(12)
    status = dict(available=False, reason='offline', free_memory=1, device_name=None)
    monkeypatch.setattr(utils, 'gpu_status', lambda: status)
    assert not utils.networkx_gpu_status.__wrapped__()['available']
    monkeypatch.setattr(utils, 'networkx_gpu_status', lambda: status)
    for select in [utils.select_backend, utils.select_networkx_backend]:
        with pytest.raises(ValueError, match='backend'):
            select(graph, backend='device')
        with pytest.raises(ValueError, match='nonnegative'):
            select(graph, min_gpu_nodes=-1)
        with pytest.raises(RuntimeError, match='offline'):
            select(graph, backend='gpu')
        assert select(graph, backend='auto')['selected'] == 'cpu'
    status['available'] = True
    with pytest.raises(MemoryError):
        utils.select_backend(graph, backend='gpu')
    assert 'memory' in utils.select_backend(graph, min_gpu_nodes=0)['reason']


def test_zero_modes_and_empty_spectra():
    for solve in (utils.get_adjacency_spectrum, utils.get_laplacian_spectrum):
        assert solve(nx.Graph(), eigvals_only=True).size == 0
        assert solve(nx.Graph(), eigvals_only=False)[1].shape == (0, 0)
        with pytest.raises(ValueError, match='backend'):
            solve(nx.path_graph(4), backend='auto', use_gpu=True)
        assert len(solve(nx.path_graph(4), use_gpu=False, eigvals_only=True)) == 4
    graph = nx.disjoint_union(nx.complete_graph(55), nx.complete_graph(50))
    values, vectors = utils.get_laplacian_spectrum(graph, k=4, eigvals_only=False)
    assert np.allclose(values, [0, 0, 50, 50])
    assert np.linalg.norm(nx.laplacian_matrix(graph) @ vectors - vectors * values) < 1e-6
    assert np.allclose(vectors.T @ vectors, np.eye(4))
    assert utils.get_adjacency_spectrum(graph, k=0, eigvals_only=False)[1].shape == (len(graph), 0)
    assert not utils.get_adjacency_spectrum(graph, k=0, eigvals_only=True).size
    with pytest.raises(ValueError, match='block_size'):
        utils.get_shortest_path_statistics(graph, block_size=0)
    assert utils.get_shortest_path_statistics(nx.Graph())['distance_sum'] == 0


@pytest.mark.skipif(not utils.gpu_available(), reason='requires CUDA')
def test_dense_device_eigenvectors():
    graph = nx.path_graph(11)
    for solve, matrix in [(utils.get_adjacency_spectrum, nx.to_numpy_array(graph)),
                          (utils.get_laplacian_spectrum, nx.laplacian_matrix(graph).toarray())]:
        values, vectors = solve(graph, backend='gpu', eigvals_only=False)
        assert np.allclose(values, np.linalg.eigvalsh(matrix))
        assert np.allclose(values, solve(graph, backend='gpu', eigvals_only=True))
        assert np.linalg.norm(matrix @ vectors - vectors * values) < 1e-8


def test_readiness_command_formats(capsys, monkeypatch):
    import json
    from types import SimpleNamespace
    from graph_tiger import gpu

    report = gpu.gpu_report()
    assert set(report) == {'system', 'cupy', 'networkx'}
    assert gpu.main(['--json']) == int(not report['cupy']['available'])
    assert json.loads(capsys.readouterr().out)['cupy']['available'] == report['cupy']['available']

    missing = dict(available=False, reason='CuPy is not installed')
    device = dict(name='Test', driver_version='610.88', memory_mib=2048, compute_capability=12.0)
    monkeypatch.setattr(gpu, 'system_gpu_status', lambda: dict(available=True, devices=[device],
                                                              cuda_version='13.3', reason='found'))
    monkeypatch.setattr(gpu, 'gpu_status', lambda: missing)
    monkeypatch.setattr(gpu, 'networkx_gpu_status', lambda: missing)
    monkeypatch.setattr(gpu, 'platform', SimpleNamespace(system=lambda: 'Windows', machine=lambda: 'AMD64'))
    monkeypatch.setattr(gpu, 'find_spec', lambda name: None)
    monkeypatch.setattr(gpu, 'sys', SimpleNamespace(version_info=(3, 12)))
    assert gpu.main([]) == 1
    output = capsys.readouterr().out
    command = 'pip install "graph-tiger[gpu-cu13]"'
    assert '2048 MiB' in output and command in output and 'gpu-cu12' not in output
    assert gpu.main(['--json']) == 1
    assert json.loads(capsys.readouterr().out)['system']['install_command'] == command
    monkeypatch.setattr(gpu, 'find_spec', lambda name: True)
    for ready in [False, True]:
        monkeypatch.setattr(gpu, 'gpu_status', lambda: dict(available=ready, reason='runtime check'))
        assert gpu.main([]) == int(not ready)
        output = capsys.readouterr().out
        assert 'pip install' not in output
        assert ('GPU acceleration is ready' in output) == ready


def test_gpu_installation_choices():
    from graph_tiger.gpu import _installation

    def recommend(cuda, capabilities, system='Linux', machine='x86_64', python=(3, 12)):
        devices = [dict(compute_capability=cap) for cap in capabilities]
        status = dict(cuda_version=cuda, devices=devices)
        return _installation(status, system, machine, python)[0]

    index = ' --extra-index-url https://pypi.nvidia.com'
    cu12 = 'pip install "graph-tiger[gpu-cu12]"'
    cu13 = 'pip install "graph-tiger[gpu-cu13]"'
    assert recommend('13.3', [12.0], 'Windows', 'AMD64') == cu13
    assert recommend('12.9', [8.6], 'Windows', 'AMD64') == cu12
    assert recommend('13.0', [7.5]) == cu13 + index
    assert recommend('12.2', [8.6], machine='aarch64') == cu12 + index
    assert recommend('13.1', [7.0, 8.6]) == cu12 + index
    assert recommend('12.0', [6.1], python=(3, 10)) == cu12
    for cuda, devices in [(None, [8.0]), ('11.8', [7.5]), ('13.0', []), ('13.0', [None]),
                          ('13.0', [3.5]), ('12.1', [8.0]), ('12.9', [6.1])]:
        assert recommend(cuda, devices) is None
    assert recommend('13.0', [7.5], python=(3, 9)) is None
    assert recommend('13.0', [7.5], system='Darwin') is None
    assert recommend('13.0', [7.5], machine='i686') is None
    assert recommend('12.9', [8.6], 'Windows', 'ARM64') is None


def test_driver_cuda_and_compute_capability():
    from unittest.mock import patch

    device = subprocess.CompletedProcess([], 0, stdout='Test, 610.88, 24576, 12.0\n', stderr='')
    for text, version in [('CUDA Version  : 12.8', '12.8'),
                          ('CUDA version : Deprecated\nCUDA UMD version : 13.3', '13.3'),
                          ('CUDA version : N/A', None)]:
        info = subprocess.CompletedProcess([], 0, stdout=text, stderr='')
        with patch.object(utils.shutil, 'which', return_value='nvidia-smi'), \
                patch.object(utils.subprocess, 'run', side_effect=[device, info]):
            status = utils.system_gpu_status()
        assert status['available'] and status['cuda_version'] == version
        assert status['devices'][0]['compute_capability'] == 12.0


def test_cpu_work_does_not_probe_gpu():
    from unittest.mock import patch
    from graph_tiger.measures import run_measure

    with patch.object(utils, 'gpu_status', side_effect=AssertionError('CUDA probe')), \
            patch.object(utils, 'networkx_gpu_status', side_effect=AssertionError('backend probe')):
        for metric in ['spectral_radius', 'largest_connected_component', 'average_distance',
                       'average_vertex_betweenness', 'algebraic_connectivity']:
            assert run_measure(nx.path_graph(4), metric, backend='cpu') > 0


def test_cuda_runtime_failures_and_device_names():
    from unittest.mock import Mock, patch

    cp = Mock()
    runtime = cp.cuda.runtime
    with patch.dict('sys.modules', cupy=cp), patch.object(utils.importlib.util, 'find_spec', return_value=True):
        runtime.getDeviceCount.return_value = 0
        assert 'no CUDA devices' in utils.gpu_status.__wrapped__()['reason']
        runtime.getDeviceCount.return_value = 1
        runtime.getDeviceProperties.return_value = {'name': 'Test device'}
        runtime.memGetInfo.return_value = (100, 200)
        status = utils.gpu_status.__wrapped__()
        assert status['available'] and status['device_name'] == 'Test device'
        cp.add.side_effect = RuntimeError('kernel failed')
        status = utils.gpu_status.__wrapped__()
        assert not status['available'] and 'kernel failed' in status['reason']
        cp.asarray.side_effect = RuntimeError('device allocation failed')
        status = utils.gpu_status.__wrapped__()
        assert not status['available'] and 'allocation failed' in status['reason']


def test_windows_cuda_wheel_warning():
    import sys
    import warnings
    from importlib.metadata import PackageNotFoundError
    from unittest.mock import Mock, patch

    message = 'CUDA path could not be detected. Set CUDA_PATH environment variable if CuPy fails to load.'
    cp = Mock()
    cp.cuda.runtime.getDeviceCount.return_value = 1
    cp.cuda.runtime.getDeviceProperties.return_value = {'name': 'Test device'}
    cp.cuda.runtime.memGetInfo.return_value = (100, 200)
    original = __import__

    def load(name, *args, **kwargs):
        if name == 'cupy':
            warnings.warn_explicit(message, UserWarning, '_environment.py', 1, module='cupy._environment')
            warnings.warn('Other CuPy warning')
            return cp
        return original(name, *args, **kwargs)

    with patch.object(sys, 'platform', 'win32'), patch('builtins.__import__', load), \
            patch.object(utils.importlib.util, 'find_spec', return_value=True), \
            patch('importlib.metadata.distribution') as package, warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        warnings.filterwarnings('error', 'CUDA path')
        assert utils.gpu_status.__wrapped__()['available']
        package.assert_called_once_with('nvidia-cuda-nvrtc-cu12')
        assert [str(item.message) for item in seen] == ['Other CuPy warning']
        with pytest.raises(UserWarning, match='CUDA path'):
            load('cupy')
        cp.add.side_effect = RuntimeError('kernel failed')
        assert 'kernel failed' in utils.gpu_status.__wrapped__()['reason']
        package.side_effect = PackageNotFoundError
        assert message in utils.gpu_status.__wrapped__()['reason']


def test_optional_dispatch_missing_and_disabled():
    from types import SimpleNamespace
    from unittest.mock import patch

    graph = nx.path_graph(8)
    device = dict(available=True, device_name='Test device')
    with patch.object(utils, 'gpu_status', return_value=device):
        for config, reason in [(SimpleNamespace(), 'dispatch'),
                               (SimpleNamespace(config=SimpleNamespace(backends={})), 'not installed')]:
            with patch.object(utils, 'nx', config):
                status = utils.networkx_gpu_status.__wrapped__()
                assert not status['available'] and reason in status['reason']
    with patch.object(utils, 'networkx_gpu_status', return_value=device):
        auto = utils.select_networkx_backend(graph, operation='netshield')
        assert auto['selected'] == 'cpu' and 'policy' in auto['reason']


def test_gpu_diagnostic_module_exit_status():
    import runpy
    from pathlib import Path
    from unittest.mock import patch

    with patch.object(utils, 'system_gpu_status', return_value=dict(available=False, devices=[], reason='offline')), \
            patch.object(utils, 'networkx_gpu_status', return_value=dict(reason='offline')), \
            patch.object(utils, 'gpu_status', return_value=dict(available=False, reason='offline')), \
            patch('sys.argv', ['tiger-gpu-status']):
        with pytest.raises(SystemExit) as error:
            runpy.run_path(str(Path(utils.__file__).with_name('gpu.py')), run_name='__main__')
        assert error.value.code == 1


def test_laplacian_partial_spectrum_and_empty_sparse_graph():
    assert utils.get_sparse_graph(nx.Graph()).shape == (0, 0)
    graph = nx.disjoint_union_all([nx.path_graph(n) for n in [31, 42, 47]])
    values, vectors = utils.get_laplacian_spectrum(graph, k=2, which='SM', eigvals_only=False)
    assert np.array_equal(values, [0, 0])
    assert np.allclose(vectors.T @ vectors, np.eye(2))
    assert np.allclose(nx.laplacian_matrix(graph) @ vectors, 0)
    values = utils.get_laplacian_spectrum(graph, k=3, which='LA', eigvals_only=True)
    expected = np.linalg.eigvalsh(nx.laplacian_matrix(graph).toarray())[-3:]
    assert np.allclose(values, expected)
