import networkx as nx
import numpy as np
import pytest

from graph_tiger.graphs import o4_graph, p4_graph, c4_graph, k4_1_graph, k4_2_graph
from graph_tiger.graphs import two_c4_0_bridge, two_c4_1_bridge, two_c4_2_bridge, two_c4_3_bridge
from graph_tiger.measures import get_measures, measures, run_measure


@pytest.mark.quick
def test_measures():
    ground_truth = {  # graph order: o4, p4, c4, k4_1, K4_2, c4_0, c4_1, c4_2, c4_3
        'node_connectivity': [0, 1, 2, 2, 3, 0, 1, 1, 1],
        'edge_connectivity': [0, 1, 2, 2, 3, 0, 1, 1, 1],
        'diameter': [None, 3, 2, 2, 1, None, 5, 5, 5],
        'average_distance': [None, 1.67, 1.33, 1.17, 1, None, 2.29, 2.29, 2.29],
        'average_inverse_distance': [0, 0.72, 0.83, 0.92, 1.0, 0.36, 0.58, 0.58, 0.58],
        'average_vertex_betweenness': [0, 1, 0.5, 0.25, 0, 0.5, 4.5, 4.5, 4.5],
        'average_edge_betweenness': [0, 3.33, 2.0, 1.4, 1, 2, 7.11, 6.4, 5.82],
        'average_clustering_coefficient': [0, 0, 0, 0.83, 1, 0, 0, None, None],
        'largest_connected_component': [1, 4, 4, 4, 4, 4, 8, 8, 8],

        'spectral_radius': [0, 1.62, 2, 2.56, 3, 2, 2.34, 2.9, 3.65],
        'spectral_gap': [0, 1, 2, 2.56, 4, 0, 0.53, 1.19, 2],
        'natural_connectivity': [0, 0.65, 0.87, 1.29, 1.67, 0.87, 0.97, 1.28, 1.81],
        # The odd-walk logarithm is undefined on the bipartite fixtures.
        'spectral_scaling': [None, None, None, 0.17, 0.09, None, None, None, None],
        'generalized_robustness_index': [None, None, None, 0.17, 0.09, None, None, None, None],

        'algebraic_connectivity': [0, 0.59, 2, 2, 4, 0, 0.29, 0.4, 0.45],
        'number_spanning_trees': [0, 1, 4, 8, 16, 0, 16, 32, 48],
        'effective_resistance': [np.inf, 10, 5, 4, 3, np.inf, 46, 38, 35.33]
    }

    graphs = [o4_graph(), p4_graph(), c4_graph(), k4_1_graph(), k4_2_graph(),
              two_c4_0_bridge(), two_c4_1_bridge(), two_c4_2_bridge(), two_c4_3_bridge()]

    for measure, gt in ground_truth.items():
        for idx, graph in enumerate(graphs):

            value = run_measure(graph, measure)
            if gt[idx] is None:
                assert value is None
            else:
                assert value is not None and np.isclose(value, gt[idx], atol=0.01), (measure, idx, value)


def test_normalized_measures():
    graph = nx.path_graph(4)
    largest = (1 + np.sqrt(5)) / 2
    natural = np.log((np.cosh(largest) + np.cosh(largest - 1)) / 2)
    expected = dict(node_connectivity=1 / 3, edge_connectivity=1 / 3, diameter=1.,
                    average_distance=1., average_vertex_betweenness=1 / 3,
                    average_edge_betweenness=5 / 9, largest_connected_component=1.,
                    spectral_radius=largest / 3, spectral_gap=3 / (4 * largest),
                    effective_resistance=5 / 3,
                    algebraic_connectivity=(2 - np.sqrt(2)) / 4,
                    natural_connectivity=natural / np.log((np.exp(3) + 3 / np.e) / 4))
    for name in get_measures():
        assert run_measure(graph, name, normalized=False) == run_measure(graph, name)
        if name in expected:
            value = run_measure(graph, name, normalized=True, raw=True)
            assert np.isclose(value, expected[name]), name
            assert np.isclose(measures[name](graph, normalized=True, raw=True), value), name
            assert run_measure(graph, name, normalized=True, timeout=10) == round(value, 2)
        else:
            with np.testing.assert_raises_regex(ValueError, 'normalized'):
                run_measure(graph, name, normalized=True)

    # A complete graph's log-sum-exp exceeds the floating-point exponential range.
    graph = nx.complete_graph(720)
    assert np.isclose(run_measure(graph, 'natural_connectivity', normalized=True, raw=True), 1)
    with np.testing.assert_raises_regex(TypeError, 'normalized'):
        run_measure(graph, 'diameter', normalized='False')
    for invalid in [nx.DiGraph(), nx.empty_graph(1, create_using=nx.DiGraph)]:
        with np.testing.assert_raises_regex(ValueError, 'at least two vertices'):
            run_measure(invalid, 'spectral_radius', normalized=True)
    for invalid in [nx.MultiGraph(), nx.Graph([(0, 0)])]:
        with np.testing.assert_raises_regex(ValueError, 'simple undirected'):
            run_measure(invalid, 'spectral_radius', normalized=True)


def main():
    test_measures()
    test_normalized_measures()


if __name__ == '__main__':
    main()
