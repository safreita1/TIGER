from unittest.mock import patch

import networkx as nx
import numpy as np

from graph_tiger.optimization import optimize
from tests.experiments.scalability import probe_study
from tests.performance.quality import compare, exact, pools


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


def test_approximate_rankings_on_fixed_pools():
    # Compare the gains from each of 32 edits with full recomputation.
    # These tolerances describe the fixed fixtures, not general error bounds.
    for name, graph, edges in pools():
        for metric, limit in [('natural_connectivity', .10), ('effective_resistance', .50)]:
            row = compare(name, graph, edges, metric, 'truncated', 16, 42)
            assert row['relative_l1'] < limit
            assert row['verified_regret'] < 1e-8
        for seed in [7, 19, 42]:
            row = compare(name, graph, edges, 'effective_resistance', 'probes', 128, seed)
            assert row['relative_l1'] < .20 and row['spearman'] > .85
            assert row['verified_regret'] < 1e-8


def test_probe_shortlists_against_every_candidate():
    metric = 'effective_resistance'
    for name, graph, edges in pools():
        seeds = {'small_world': [19, 42], 'karate': [7, 19, 42]}.get(name, [])
        if not seeds:
            continue
        reference = optimize(graph, 'add_edge', 1, metric, 'minimize', candidates=edges, method='joint')
        assert reference['metadata']['optimal']
        for seed in seeds:
            row = compare(name, graph, edges, metric, 'probes', 8, seed)
            for keep, regret in [(1, row['regret']), (5, row['verified_regret']), (len(edges), 0)]:
                screen = dict(method='probes', probes=8, keep=keep)
                plan = optimize(graph, 'add_edge', 1, metric, 'minimize', candidates=edges,
                                numerics={'screen': screen}, seed=seed)
                edited = graph.copy()
                edited.add_edges_from(plan['actions'][0]['added'])
                assert np.isclose(plan['after'], exact(edited, metric), rtol=1e-10)
                assert not plan['metadata']['optimal']
                assert np.isclose(plan['after'] - reference['after'], regret, atol=1e-8)


def test_probe_study_rejects_insufficient_nonedges():
    graph = nx.path_graph(10)
    with patch.object(np.random, 'default_rng', side_effect=AssertionError('unexpected sampling')):
        with np.testing.assert_raises_regex(ValueError, '200 nonedges'):
            probe_study.run(graph, 'path', len(graph))


def test_wider_probe_shortlists_do_not_worsen_verified_score():
    graph = nx.connected_watts_strogatz_graph(20, 4, .3, seed=9)
    pool = sorted(nx.non_edges(graph))[:18]
    metric = 'effective_resistance'
    optimum = optimize(graph, 'add_edge', 1, metric, 'minimize', method='joint', candidates=pool)
    for edges in [pool, pool[::-1]]:
        for count in [4, 32]:
            best = optimum['before']
            for keep in [1, 5, len(pool)]:
                screen = dict(method='probes', probes=count, keep=keep)
                plan = optimize(graph, 'add_edge', 1, metric, 'minimize', candidates=edges,
                                numerics={'screen': screen}, seed=14)
                assert optimum['after'] - 1e-9 <= plan['after'] <= best + 1e-9
                assert not plan['metadata']['optimal']
                best = plan['after']
            assert np.isclose(best, optimum['after'])
