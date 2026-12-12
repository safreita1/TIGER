import networkx as nx
import numpy as np

from tests.performance.quality import compare


def test_full_spectrum_quality_and_screening():
    graph = nx.barabasi_albert_graph(20, 2, seed=13)
    edges = sorted(nx.non_edges(graph))[:24]
    for metric in ('natural_connectivity', 'effective_resistance'):
        row = compare('ba', graph, edges, metric, 'truncated', len(graph), 42)
        assert row['max_absolute'] < 1e-9
        assert row['relative_l1'] < 1e-9
        assert row['regret'] < 1e-9 and row['verified_regret'] < 1e-9
    row = compare('ba', graph, edges, 'effective_resistance', 'probes', 128, 42)
    assert row['spearman'] > .75 and row['overlap5'] >= .4
    assert 0 <= row['verified_regret'] <= row['regret']
    assert np.isfinite(row['relative_l1']) and row['seconds'] > 0 and row['python_peak_bytes'] > 0
