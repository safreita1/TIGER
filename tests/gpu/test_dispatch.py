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
        monkeypatch.setattr(utils.subprocess, 'run', lambda *args, **kwargs: reply)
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
    from graph_tiger import gpu

    report = gpu.gpu_report()
    assert set(report) == {'system', 'cupy', 'networkx'}
    assert gpu.main(['--json']) == int(not report['cupy']['available'])
    assert json.loads(capsys.readouterr().out)['cupy']['available'] == report['cupy']['available']
    missing = dict(available=False, reason='unavailable')
    device = dict(name='Test', driver_version='1', memory_mib=2048)
    monkeypatch.setattr(gpu, 'gpu_report', lambda: dict(system=dict(available=True, devices=[device],
                                                                   reason='found'),
                                                       cupy=missing, networkx=missing))
    assert gpu.main([]) == 1
    output = capsys.readouterr().out
    assert '2048 MiB' in output and 'gpu-cu12' in output
