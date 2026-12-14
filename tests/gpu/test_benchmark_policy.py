"""Exercise automatic selection and benchmark gates without a CUDA device."""

from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd

from graph_tiger import utils
from graph_tiger.attacks import get_node_ib
from graph_tiger.measures import run_measure
from tests.experiments import gpu_application_benchmarks as applications
from tests.experiments.robustness import gpu_benchmarks as benchmarks
from tests.experiments.robustness import plot_gpu_benchmarks


DEVICE = dict(available=True, device_name='Test GPU', free_memory=2 ** 30)


def test_full_spectrum_crossover_preserves_partial_and_explicit_choices():
    with patch.object(utils, 'gpu_status', return_value=DEVICE):
        for name in ('natural_connectivity', 'number_spanning_trees', 'effective_resistance'):
            small = nx.path_graph(499)
            graph = nx.path_graph(500)
            assert utils.select_backend(small, operation=name)['selected'] == 'cpu'
            assert utils.select_backend(graph, operation=name)['selected'] == 'gpu'
            assert utils.select_backend(graph, operation=name, k=30)['selected'] == 'cpu'
            assert utils.select_backend(small, operation=name, min_gpu_nodes=0)['selected'] == 'gpu'
            assert utils.select_backend(small, backend='gpu', operation=name)['selected'] == 'gpu'
    assert utils.automatic_gpu_threshold('natural_connectivity') is None
    assert utils.automatic_gpu_threshold('effective_resistance') == 20000


def test_centrality_crossover_uses_actual_sample_count():
    with patch.object(utils, 'networkx_gpu_status', return_value=DEVICE):
        for size, exact, expected in [(249, True, 'cpu'), (250, True, 'gpu'),
                                      (250, False, 'cpu'), (500, False, 'gpu')]:
            result = utils.select_networkx_backend(
                nx.path_graph(size), operation='average_vertex_betweenness', exact=exact
            )
            assert result['selected'] == expected
        for size, expected in [(999, 'cpu'), (1000, 'gpu')]:
            result = utils.select_networkx_backend(
                nx.path_graph(size), operation='average_clustering_coefficient'
            )
            assert result['selected'] == expected

        graph = nx.path_graph(250)
        with patch.object(nx, 'betweenness_centrality', return_value=dict.fromkeys(graph, 1)) as call:
            for k, expected in [(30, 'networkx'), (250, 'cugraph'), (np.inf, 'cugraph')]:
                run_measure(graph, 'average_vertex_betweenness', k=k, backend='auto')
                assert call.call_args[1].get('backend', 'networkx') == expected
                get_node_ib(graph, approx=k, backend='auto')
                assert call.call_args[1].get('backend', 'networkx') == expected


def test_missing_and_nonfinite_results_cannot_pass():
    for value in (None, np.inf, -np.inf, np.nan):
        for pair in ((value, value), (value, 1), (1, value)):
            assert not benchmarks.result_error(*pair, atol=0.01, rtol=0.001)[2]
    assert benchmarks.result_error(0, 0, atol=0, rtol=0) == (0, 0, True)


def test_benchmark_checks_every_result_and_duration():
    valid = [(3., 2.), (3., 1.)] * 3
    for index, value in [(0, (None, 2.)), (2, (np.inf, 2.)), (3, (4., 1.)),
                         (4, (3., 0.)), (5, (3., np.nan)), (None, None)]:
        samples = valid.copy()
        if index is not None:
            samples[index] = value
        with patch.object(benchmarks, 'timed_measure', side_effect=samples):
            row = benchmarks.benchmark_case(nx.path_graph(4), 'diameter', 1, 1, 1, 0, 0, 4, 1)
        assert bool(row['parity_passed']) == (index is None)
        assert row['speedup'] == (2 if index is None else None)


def test_invalid_raw_spectra_cannot_pass():
    with patch.object(benchmarks, 'timed_measure', return_value=(3., 1.)):
        for values in ([np.nan], [np.inf], [], [1., 2.]):
            with patch.object(benchmarks, 'get_adjacency_spectrum', side_effect=([1.], values)):
                row = benchmarks.benchmark_case(nx.path_graph(4), 'spectral_radius', 1, 1, 0, 1, 1, 4, 1)
            assert not row['parity_passed'] and row['speedup'] is None


def test_plot_rechecks_historical_values_and_parity():
    data = pd.DataFrame({
        'cpu_value': [1, np.nan, np.inf, 1, 1, 1, 1],
        'gpu_value': [1, np.nan, np.inf, 1, 1, 1, 1],
        'cpu_median_seconds': [2, 2, 2, 2, 2, 0, 2],
        'gpu_median_seconds': [1] * 7,
        'speedup': [2, 2, 2, 2, np.inf, 2, 2],
        'parity_passed': ['True', 'True', 'True', 'False', 'True', 'True', True]
    })
    assert list(plot_gpu_benchmarks.valid_results(data).index) == [0, 6]


def test_application_benchmark_checks_earlier_repetitions_and_finite_loads():
    samples = iter([[1], [2], [1], [1]])
    _, _, passed = applications.time_workload(lambda _: next(samples), 0, 2, applications.exact_parity)
    assert not passed
    state = dict(trajectory=[1], failed=[], load=[np.inf])
    assert not applications.cascade_parity(state, state)


def test_benchmark_plot_includes_exact_agreement():
    data = pd.DataFrame({'family': ['geometric'] * 2, 'nodes': [100, 200],
                         'cpu_median_seconds': [.2, .3], 'gpu_median_seconds': [.1, .2],
                         'speedup': [2., 1.5], 'relative_error': [0., 1e-9]})
    with patch.object(plot_gpu_benchmarks, 'PdfPages') as pdf:
        plot_gpu_benchmarks.add_measure_page(pdf, 'spectral_radius', data)
    runtime, speedup, errors = pdf.savefig.call_args[0][0].axes
    assert errors.get_ylim()[0] <= 0
    assert runtime.lines[0].get_color() == runtime.lines[1].get_color() == speedup.lines[0].get_color()
    assert runtime.lines[0].get_linestyle() != runtime.lines[1].get_linestyle()
    assert 'CPU' in runtime.get_title() and 'GPU' in runtime.get_title()
