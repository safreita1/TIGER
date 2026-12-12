import networkx as nx
import pytest

from graph_tiger.evaluation import evaluate
from tests.reproduction.motter_lai.reference import reference


@pytest.mark.parametrize('margin', [.125, .25, 1.])
def test_soft_overload_and_pair_denominators(margin):
    for graph in [nx.cycle_graph(6), nx.ladder_graph(3), nx.wheel_graph(6)]:
        for trigger in graph:
            events = [{'start': 'crucitti', 'r': margin}, {'remove_nodes': [trigger]}, {'advance': 3}]
            result = evaluate(graph, metrics=['network_efficiency', 'original_pair_efficiency'],
                              scenarios={'timeline': events}, trace=True)
            history = result['cases'][0]['trace'][2:]
            expected = list(reference(graph, trigger, margin, 3, soft=True))
            n = len(graph)
            assert len(history) == 3
            for step, (_, service) in zip(history, expected):
                assert step['nodes'] == n - 1
                assert step['outcomes']['network_efficiency'] == pytest.approx(2 * service / ((n - 1) * (n - 2)))
            assert result['scores']['original_pair_efficiency'] == pytest.approx(2 * service / (n * (n - 1)))
