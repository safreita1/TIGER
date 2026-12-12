import networkx as nx
import pytest

from graph_tiger.evaluation import evaluate
from tests.reproduction.motter_lai.reference import reference


@pytest.mark.parametrize('margin', [0., .25, 1.])
def test_hard_failures_round_by_round(margin):
    for graph in [nx.cycle_graph(6), nx.ladder_graph(3), nx.wheel_graph(6)]:
        for trigger in graph:
            events = [{'start': 'motter_lai', 'r': margin}, {'remove_nodes': [trigger]}, {'advance': 3}]
            result = evaluate(graph, metrics='component_count', scenarios={'timeline': events}, trace=True)
            actual = result['cases'][0]['trace'][2:]
            expected = list(reference(graph, trigger, margin, 3))
            assert [set(row['failed']) for row in actual] == [failed for failed, _ in expected]
