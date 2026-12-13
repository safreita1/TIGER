"""Small, offline checks for the SDM 2014 reproduction."""

from itertools import combinations

import networkx as nx
import numpy as np
import pytest
from scipy import sparse

from tests.reproduction.miobi import baselines, core, data
from tests.reproduction.miobi.run import jobs


@pytest.fixture
def adj():
    g = nx.barabasi_albert_graph(90, 3, seed=17)
    return sparse.csr_matrix(nx.to_numpy_array(g, dtype=float))


def test_input_mapping_and_printed_budgets():
    assert data.GRAPHS['O-D'] == ('A8', 2854, 4932)
    assert data.GRAPHS['G-E'] == ('04', 10876, 39994)
    assert data.budgets('O-A', 2) == [543]
    assert data.budgets('O-G', 2) == [313, 1567, 3133, 4700, 7833]
    assert data.budgets('G-D', 3) == [9, 44, 88, 133, 221]
    assert data.budgets('O-G', 4) == [74, 368, 735, 1103, 1838]
    assert sum(len(x) - 1 for x in data.TARGETS.values()) * 14 == 378
    for phase, count in [('miobi', 132), ('timing', 270), ('baselines', 1056)]:
        keys = [(g, t, m, trial, k) for g, t, m, trial, pts in jobs(phase) for k in pts]
        assert len(keys) == len(set(keys)) == count


def test_metric_matches_dense_largest_magnitudes(adj):
    values = np.linalg.eigvalsh(adj.toarray())
    leading = values[np.argsort(abs(values))[-25:]]
    assert core.robustness(adj) == pytest.approx(np.log(np.mean(np.exp(leading))), abs=1e-10)


def test_matlab_order_and_noop(adj):
    p, r = core.endpoints(adj)
    assert list(zip(r, p)) == sorted(zip(r, p))
    rebuilt = core.graph(adj.shape[0], p, r)
    assert (rebuilt != adj).nnz == 0
    before = core.robustness(adj)
    assert core.measure(adj, rebuilt, 2, 0, before, 0)['change_pct'] == 0


@pytest.mark.parametrize('table', [2, 3, 4])
def test_archive_choices_match_direct_scores(adj, table):
    e, vec = core.eigenpairs(adj)
    n = len(e)
    # Recreate MATLAB's Cartesian assignment, including its diagonal.
    gap = e[None, :] - e[:, None]
    with np.errstate(divide='ignore'):
        inverse = 1 / gap
    a, b = np.where(np.isfinite(inverse))
    inverse[np.ix_(a, b)] = 0
    assert not inverse.any() and n == 50
    dense = adj.toarray()
    stream = {2: core.break_edge, 3: core.break_node, 4: core.make_edge}[table](adj, 3, False)
    for snapshot in stream:
        if table == 3:
            delta = -2 * vec * (dense @ vec)
            scores = np.exp(e + delta).sum(axis=1)
            scores[dense.sum(axis=1) == 0] = np.inf
            i = scores.argmin()
            dense[i, :] = dense[:, i] = 0
            perturbation = np.zeros_like(dense)
            perturbation[i, :] = perturbation[:, i] = -1
            e += np.diag(vec.T @ perturbation @ vec)
        else:
            if table == 2:
                v, u = np.where(np.tril(dense, -1))
            else:
                order = np.argsort(-vec[:, 0])[:int(dense.sum(axis=1).max()) + 3]
                u, v = np.array([(a, b) for a, b in combinations(order, 2) if dense[a, b] == 0]).T
            delta = (2 if table == 4 else -2) * vec[u] * vec[v]
            scores = np.exp(e + delta).sum(axis=1)
            i = scores.argmax() if table == 4 else scores.argmin()
            dense[u[i], v[i]] = dense[v[i], u[i]] = int(table == 4)
            e += delta[i]
        np.testing.assert_array_equal(snapshot().toarray(), dense)


def test_nonedge_bound_matches_exhaustive_search(adj):
    e, vec = core.eigenpairs(adj)
    present = adj.toarray().astype(bool)
    weights = np.exp(e - e.max())
    order = np.argsort(-vec[:, 0])
    for size in (66, 90):
        i, j = np.triu_indices(size, 1)
        p, r = order[i], order[j]
        scores = np.exp(2 * vec[p] * vec[r]) @ weights
        scores[present[p, r]] = -np.inf
        best = scores.argmax()
        assert core.best_addition(vec, order, weights, present, size) == (p[best], r[best])


def test_recompute_interval_for_edge_and_node(adj, monkeypatch):
    calls = []
    original = core.eigenpairs

    def record(a):
        calls.append(a.nnz)
        return original(a)

    monkeypatch.setattr(core, 'eigenpairs', record)
    list(core.break_edge(adj, 51, True))
    assert calls == [adj.nnz, adj.nnz - 100]
    calls.clear()
    list(core.break_node(adj, 10, True))
    assert len(calls) > 1
    assert adj.nnz - calls[1] >= 50


def test_baselines_on_disconnected_triangle_with_leaf():
    a = core.graph(6, [0, 0, 1, 2, 4], [1, 2, 2, 3, 5])
    p, r = core.endpoints(a)
    np.testing.assert_allclose(baselines.resistance(a, p, r), [2/3, 2/3, 2/3, 1, 1])
    np.testing.assert_array_equal(baselines.common_neighbors(a, p, r), [1, 1, 1, 0, 0])


def test_ranked_pairs_realize_distinct_full_budget(adj):
    p, r = baselines.ranked_pairs(adj, 'NetGel', 35)
    assert len(set(zip(p, r))) == 35
    assert np.all(p < r) and not adj[p, r].any()
    v = baselines.perron(adj)
    u, w = np.where(np.triu(adj.toarray() == 0, 1))
    np.testing.assert_allclose(v[p] * v[r], np.sort(v[u] * v[w])[::-1][:35])


def test_saved_snapshots_retain_their_own_budget(adj):
    for method in [core.break_edge, core.break_node, core.make_edge]:
        snapshots = list(method(adj, 3, False))
        sizes = [snapshot().nnz for snapshot in snapshots]
        if method == core.make_edge:
            assert sizes == [adj.nnz + 2 * k for k in [1, 2, 3]]
        else:
            assert adj.nnz > sizes[0] > sizes[1] > sizes[2]


def test_random_pairs_reject_unavailable_budget():
    from unittest.mock import Mock

    graph = core.graph(3, [0, 1], [1, 2])
    rng = Mock()
    rng.integers.side_effect = AssertionError('infeasible sampling should not start')
    with pytest.raises(ValueError, match='nonedges'):
        baselines.random_pairs(graph, 2, rng)


def test_validate_cached_results():
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from tests.reproduction.miobi.run import execute

    job = ('O-A', 2, 'MIOBI-Naive', 0, (1,))
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / 'O-A-2-MIOBI-Naive-0-1.json'
        row = dict(graph=job[0], table=2, method=job[2], trial=0, k=1, seconds=.2)
        path.write_text(json.dumps([row]))
        assert execute('timing', job, root, root, 2.) == [row]
        for fields in [{}, dict(change_pct=True), dict(change_pct=1., seconds=np.inf),
                       dict(change_pct=1., seconds=-1.), dict(change_pct=np.nan)]:
            path.write_text(json.dumps([dict(row, **fields)]))
            with pytest.raises(ValueError, match='Bad cache'):
                execute('miobi', job, root, root, 2.)


def test_netgel_report_requires_one_valid_comparison_per_graph():
    import pandas as pd
    from tests.reproduction.miobi.report import check_netgel

    table = data.TARGETS[4]
    rows = [dict(graph=g, k=k, unique_edges=(k + 1) // 2, paper_pct=table['NetGel'][g],
                 change_pct=table['NetGel'][g], gap_pp=0.) for g, k in table['budget'].items()]
    check_netgel(pd.DataFrame(rows))
    for change in [rows[1], dict(unique_edges=6), dict(k=7), dict(gap_pp=np.nan),
                   dict(change_pct=np.inf), dict(change_pct=0.), dict(paper_pct=0.)]:
        invalid = [dict(rows[0], **change)] + rows[1:]
        with pytest.raises(ValueError, match='NetGel'):
            check_netgel(pd.DataFrame(invalid))
