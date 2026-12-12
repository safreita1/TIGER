import networkx as nx
import pytest

from experiments.robustness.netgel_paper_reproduction import (
    approximation_correlation,
    run_dataset,
    verify_paper_fingerprint,
)


def test_paper_reproduction_rejects_wrong_dataset_fingerprint():
    with pytest.raises(ValueError, match='paper reports 633/1086'):
        verify_paper_fingerprint('Oregon-A', nx.cycle_graph(12))


def test_approximation_quality_is_high_on_deterministic_scale_free_graph():
    graph = nx.barabasi_albert_graph(120, 3, seed=7)
    correlation = approximation_correlation(
        graph, budget=5, trials=30, seed=11
    )

    assert correlation > 0.98


def test_nonpaper_run_is_labeled_and_compared_without_claiming_exact_input():
    graph = nx.barabasi_albert_graph(80, 2, seed=9)
    rows = run_dataset(
        'Oregon-A', graph, budgets=(3,), trials=10, seed=5,
        require_paper_fingerprint=False
    )

    assert rows[0]['paper_correlation'] is None
    assert rows[0]['exact_paper_fingerprint'] is False
    assert rows[0]['adjacency_entries'] == 2 * graph.number_of_edges()
