"""Deterministic pair coverage and hand-computed traffic/attack regressions."""

from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import networkx as nx
import numpy as np

from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize
from tests.experiments.scenarios import road_service


def graphs():
    return [nx.barabasi_albert_graph(12, 2, seed=2),
            nx.connected_watts_strogatz_graph(12, 4, .15, seed=13),
            nx.gnp_random_graph(12, .4, seed=6), nx.powerlaw_cluster_graph(12, 2, .5, seed=11),
            nx.stochastic_block_model([6, 6], [[.7, .15], [.15, .7]], seed=3)]


def pairs(row):
    return set(combinations(enumerate(row), 2))


def test_intervention_pairs():
    fixtures = graphs()
    starts = [dict(start='SIS', infected=[0], b=.4, d=.2), dict(start='SIR', infected=[0], b=.4, d=.2),
              dict(start='independent_cascade', seeds=[0], probability=.5),
              dict(start='linear_threshold', seeds=[0], weight=None, threshold=1),
              dict(start='voter', initial_state={v: v % 2 for v in range(12)}),
              dict(start='competitive_cascade', message_seeds={1: [0], 2: [3]}, tracked_state=1, probability=.5),
              dict(start='motter_lai', r=.3), dict(start='crucitti', r=.3),
              dict(start='local_load_sharing', r=.3)]
    outcomes = ['infected_count', 'infected_count', 'active_count', 'active_count', 'active_count',
                'active_count', 'operating_fraction', 'network_efficiency', 'lost_load']
    rows = product(range(len(fixtures)), ['id_edge', 'rb_edge', 'rnd_edge'],
                   ['protect', 'add', 'untreated'], ['reachable_pairs', 'component_count'],
                   range(len(starts)), [0, 1, 2], ['cpu', 'auto'], [7, 29])
    legal = list(rows)
    required = set().union(*(pairs(row) for row in legal))
    covered = set()
    for row in legal:
        if not pairs(row) - covered:
            continue
        family, attack, defense, metric, model, delay, backend, seed = row
        graph = fixtures[family]
        before = list(graph.edges)
        timeline = [starts[model], {'advance': delay}, {'decision': 'act'},
                    {'attack': attack, 'budget': 2}, {'advance': 3 - delay}]
        if defense == 'protect':
            moves = [{'protected_edges': [before[0]]}]
        elif defense == 'add':
            moves = [{'added': [next(nx.non_edges(graph))]}]
        else:
            moves = []
        case = {'timeline': timeline}
        report = evaluate(graph, {'actions': moves}, metrics=[metric, outcomes[model]], scenarios=case,
                          trace=True, backend=backend, seed=seed)
        result = report['cases'][0]
        assert list(graph.edges) == before
        assert result['trace'][-1]['time'] == 3
        attempts = [e for e in result['trace'] if 'attack' in e['event']][0]
        assert len(attempts['failed']) + len(attempts['blocked']) == 2
        assert not attempts['blocked'] or defense == 'protect'
        assert all(status == 'ok' for status in result['status'].values())
        covered.update(pairs(row))
    assert not required - covered, sorted(required - covered)
    print('Covered pairs', len(covered))


def test_costed_traffic():
    graph = nx.star_graph(3)
    trips = [(0, 1, 30), (0, 2, 10), (0, 3, 2)]
    scenarios = [{'weight': w, 'remove_edges': links} for w, links in [
        (80, []), (10, [(0, 1)]), (5, [(0, 2)]), (5, [(0, 3)])]]
    options = {'lost_demand': {'trips': trips}}
    expected = evaluate(graph, metrics='lost_demand', scenarios=scenarios, aggregate='mean',
                        measure_options=options)
    assert abs(expected['scores']['lost_demand'] - 3.6) < 1e-12
    worst = evaluate(graph, metrics='lost_demand', scenarios=scenarios, aggregate='max',
                     measure_options=options)
    assert worst['scores']['lost_demand'] == 30
    plan = optimize(graph, 'protect_edge', 1, 'lost_demand', 'minimize', method='joint',
                    scenarios=scenarios, aggregate='mean', measure_options=options, seed=29)
    assert plan['actions'][0]['protected_edges'] == [(0, 1)]


def test_attempt_budgets():
    graph = nx.star_graph(5)
    for rule in ['attempts', 'successes']:
        events = [{'decision': 'protect'}, {'attack': 'id_node', 'budget': 1, 'budget_rule': rule}]
        result = evaluate(graph, {'actions': [{'protected_nodes': [0]}]}, metrics='reachable_pairs',
                          scenarios={'timeline': events}, trace=True)
        assert result['cases'][0]['trace'][-1]['blocked'] == [0]
        assert result['scores']['reachable_pairs'] == (15 if rule == 'attempts' else 10)


def test_road_comparison_rejects_nonfinite_scores():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        (root / 'seattle-arterial-road.csv').touch()
        (root / 'seattle-flood-junctions.json').touch()
        (root / 'road_selection_example.py').write_text('RETAINED = [[1, 1, 1]]\nLARGEST_COMPONENT_SIZES = [2]')
        rows = [(0, [0, 1, np.nan, 1, 2]), (1, ['flood', 1, 1, 1, 2])]
        with patch('sys.argv', ['road_service', folder, str(root / 'scores.csv')]), \
                patch.object(road_service, 'ordered', return_value=rows):
            with np.testing.assert_raises(AssertionError):
                road_service.main()
        assert not (root / 'scores.csv').exists()


def main():
    test_road_comparison_rejects_nonfinite_scores()
    test_intervention_pairs()
    test_costed_traffic()
    test_attempt_budgets()


if __name__ == '__main__':
    main()
