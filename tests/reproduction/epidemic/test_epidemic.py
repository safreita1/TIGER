import networkx as nx
import pytest

from graph_tiger.evaluation import evaluate


@pytest.mark.parametrize('model,expected', [
    ('SIS', [(1, 0), (2, 0), (3, 0), (2, 0), (3, 0)]),
    ('SIR', [(1, 0), (2, 1), (2, 3), (0, 5), (0, 5)])])
def test_two_fronts_reinfection_and_immunity(model, expected):
    events = [{'start': model, 'infected': [2], 'b': 1., 'd': 1.}, {'advance': 4}]
    result = evaluate(nx.path_graph(5), metrics='peak_infected', scenarios={'timeline': events}, trace=True)
    steps = [x['outcomes'] for x in result['cases'][0]['trace']]
    assert [(x['infected_count'], x['recovered_count']) for x in steps] == expected
    assert result['scores']['peak_infected'] == max(x[0] for x in expected)


def test_one_round_two_independent_exposures():
    events = [{'start': 'SIR', 'infected': [0, 2], 'b': .4, 'd': .3}, {'advance': 1}]
    scores = evaluate(nx.path_graph(3), scenarios={'timeline': events}, seed=10, trials=512,
                      aggregate='mean', metrics=['infected_count', 'recovered_count'])['scores']
    assert scores['infected_count'] == pytest.approx(2 * .7 + 1 - .6 ** 2, abs=.15)
    assert scores['recovered_count'] == pytest.approx(.6, abs=.13)
