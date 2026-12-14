import networkx as nx
import pytest

from graph_tiger.evaluation import evaluate


@pytest.mark.parametrize('model,options,expected', [
    ('independent_cascade', {'probability': 1.}, [1, 3, 4]),
    ('independent_cascade', {'probability': 0.}, [1, 1, 1]),
    ('linear_threshold', {'threshold': .5}, [1, 3, 4]),
    ('linear_threshold', {'threshold': .6}, [1, 1, 1])])
def test_diamond_frontiers(model, options, expected):
    graph = nx.cycle_graph(4)
    nx.set_edge_attributes(graph, .5, 'share')
    events = [{'start': model, 'seeds': [0], **options}, {'advance': 2}]
    result = evaluate(graph, metrics='active_count', scenarios={'timeline': events}, trace=True,
                      edge_fields={'strength': 'share'})
    assert [x['outcomes']['active_count'] for x in result['cases'][0]['trace']] == expected


def test_independent_cascade_expected_spread():
    # Two independent paths with two edges each reach the opposite vertex.
    events = [{'start': 'independent_cascade', 'seeds': [0], 'probability': .5}, {'advance': 2}]
    result = evaluate(nx.cycle_graph(4), metrics='active_count', scenarios={'timeline': events},
                      trials=512, seed=1234, aggregate='mean')
    assert result['scores']['active_count'] == pytest.approx(2 + 1 - .75 ** 2, abs=.17)
