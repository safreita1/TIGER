"""Check published observations and replay small studies without downloading data."""

import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import runpy
from statistics import mean

import pytest


folder = Path(__file__).resolve().parents[2] / 'docs/source/_extra/study-results'


def observations(study):
    with (folder / (study + '.csv')).open() as stream:
        return list(csv.DictReader(stream))


def test_study_inputs():
    settings = json.loads((folder / 'settings.json').read_text(encoding='utf8'))
    assert settings['full'] and settings['study'] is None
    for name in ['studies.py', 'seattle.csv', 'contacts.csv']:
        content = (folder / name).read_bytes().replace(b'\r\n', b'\n')
        assert sha256(content).hexdigest() == settings['inputs'][name]


@pytest.mark.parametrize('name,count,means', [
    ('roads', 12, [10.82, 1.21, 1.36]),
    ('water', 60, [97.31, 97.54, 97.31]),
    ('power', 9, [4894.33, 5.33, 1]),
    ('internet', 20, [68.83, 69.23]),
    ('social', 40, [140.2, 23.85]),
    ('households', 120, [4.31, 3.64, 3.71]),
    ('supply', 4, [0, 0, 1, 2]),
    ('monitoring', 240, [5.39, 5.45, 5.38])
])
def test_published_results(name, count, means):
    rows = observations(name)
    assert len(rows) == count
    groups = {}
    for row in rows:
        group = groups.setdefault(row.pop('comparison'), [])
        assert all(isfinite(float(v)) for v in row.values())
        assert int(row['observation']) == len(group) + 1
        group.append(float(row['value']))
    assert [round(mean(values), 2) for values in groups.values()] == means


def test_case_interpretations():
    roads = observations('roads')[0]
    pairs = 2016 * 2015 // 2
    assert round(pairs * (float(roads['value']) + float(roads['connected_pct']) - 100) / 100) == 41
    water = observations('water')
    for seed in range(31, 51):
        retained = {r['comparison']: float(r['value']) for r in water if int(r['attack_seed']) == seed}
        assert retained['No action'] == retained['Bypass'] <= retained['Protect']
    monitors = observations('monitoring')
    for site, expected in [('Site 0', 22), ('Site 2', 5), ('Site 4', 0)]:
        rows = [row for row in monitors if row['comparison'] == site]
        assert sum(int(row['missed']) for row in rows) == expected
        assert all((float(row['value']) == 12) == bool(int(row['missed'])) for row in rows)


def test_followup_results():
    detours = observations('detours')
    assert len(detours) == 40
    for before, after in zip(detours[::2], detours[1::2]):
        assert before['extra_closure'] == after['extra_closure']
        assert float(before['ratio']) > 1.5 and float(after['ratio']) == 1
        assert float(after['value']) >= float(before['value'])
    assert [round(float(r['value']), 2) for r in observations('reconnect')] == [
        97.79, 97.79, 98.03, 98.03, 97.79, 98.03]
    grid = observations('routing')
    assert [int(r['round_12']) for r in grid] == [45, 0, 45, 41, 45, 45]
    assert all(r['termination'] == 'stable' for r in grid)
    designs = observations('design')
    assert len(designs) == 40
    for chosen, random in zip(designs[::2], designs[1::2]):
        assert chosen['seed'] == random['seed']
        assert float(chosen['gain']) > 0
        if chosen['estimate']:
            assert float(chosen['estimate']) > float(chosen['gain'])
    for name, retained, gain in [('Add / Selected', 87.70, .1451), ('Add / Random', 88.74, .0017),
                                 ('Swap / Selected', 87.70, .0187), ('Swap / Random', 87.16, -.0151)]:
        group = [row for row in designs if row['comparison'] == name]
        assert round(mean(float(r['value']) for r in group), 2) == retained
        assert round(mean(float(r['gain']) for r in group), 4) == gain


def test_internet_design_replay():
    # The same seeds must select the same outages and controls on a fresh run.
    study = runpy.run_path(str(folder / 'studies.py'))
    recorded = observations('design')
    replay = list(study['design'](True))
    assert len(replay) == len(recorded)
    for (name, value, details), row in zip(replay, recorded):
        assert name == row['comparison']
        assert details['second_site'] == row['second_site']
        assert value == pytest.approx(float(row['value']))
        assert details['gain'] == pytest.approx(float(row['gain']), abs=1e-9)


def test_social_replay():
    study = runpy.run_path(str(folder / 'studies.py'))
    recorded = observations('social')
    replay = list(study['social'](True))
    assert len(replay) == len(recorded)
    for (name, value, details), row in zip(replay, recorded):
        assert name == row['comparison']
        assert details['seed'] == int(row['seed'])
        assert details['round_1'] == int(row['round_1'])
        assert value == int(row['value'])


def test_process_comparisons():
    communities = observations('communities')
    study = runpy.run_path(str(folder / 'studies.py'))
    replay = list(study['communities'](True))
    assert len(replay) == len(communities) == 84
    for (label, value, details), row in zip(replay, communities):
        assert label == row['comparison'] and value == int(row['value'])
        assert details == {key: int(row[key]) for key in ('seed', 'left', 'right')}
    assert all(int(r['left']) + int(r['right']) == int(r['value']) for r in communities)
    assert [int(r['value']) for r in communities if 'threshold' in r['comparison']] == [6, 2]
    assert [int(r['value']) for r in communities[-2:]] == [7, 6]
    timing = observations('timing')
    assert len(timing) == 240
    for row in timing:
        assert 0 <= int(row['final']) <= int(row['value']) <= 340
        if row['comparison'].startswith('SIR'):
            assert int(row['value']) <= int(row['ever_infected']) <= 340
        else:
            assert row['ever_infected'] == ''
    response = observations('response')
    assert len(response) == 320
    for before, after in zip(response[::2], response[1::2]):
        assert all(before[k] == after[k] for k in ['seed', 'source', 'b', 'detected'])
        if before['detected']:
            assert int(after['value']) == 5
        else:
            assert after['value'] == before['value']


def test_repair_priority():
    study = runpy.run_path(str(folder / 'studies.py'))
    replay = list(study['priority'](False))
    # With one round of autonomy the supply must come first. With two,
    # restoring the town first brings service back a round earlier.
    expected = [4, 4, 2, 3, 2, 1] + [2, 1] * 3
    assert [lost for _, lost, _ in replay] == expected
    assert [int(r['value']) for r in observations('priority')] == expected


def test_support_and_detection_replay():
    study = runpy.run_path(str(folder / 'studies.py'))
    for label, lost, details in study['supply'](False):
        assert lost == max(0, details['arrival'] - 2), label
        assert details['final_operating_fraction'] == 1
    for label, delay, details in study['monitoring'](False):
        monitor = int(label.split()[-1])
        assert delay >= abs(monitor - details['source'])
        if details['missed']:
            assert delay == 12
        else:
            assert delay <= 10


def test_road_map():
    import networkx as nx

    study = runpy.run_path(str(folder / 'studies.py'))
    graph, closed = study['road_network']()
    assert nx.is_connected(graph)
    # Some crossing roads have endpoints outside the original query box.
    positions = nx.get_node_attributes(graph, 'pos')
    assert len(positions) == len(graph)
    inside = sum(-122.4 <= x <= -122.25 and 47.56 <= y <= 47.72 for x, y in positions.values())
    assert len(graph) - inside == 61
    graph.remove_nodes_from(closed)
    assert len(graph) - max(map(len, nx.connected_components(graph))) == 104
