"""Check the results readers can see against the downloadable observations."""

import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import runpy
from statistics import mean, median

import pytest

import graph_tiger as tiger


source = Path(__file__).resolve().parents[2] / 'docs/source'
extra = source / '_extra'
guide = extra / 'guide-results'


def rows(path):
    with path.open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def page(name):
    return (source / (name + '.rst')).read_text(encoding='utf8')


def test_node_defense_curves():
    settings = json.loads((guide / 'defenses-node.json').read_text(encoding='utf8'))
    graph = tiger.load_graph(settings['graph'])
    data = rows(guide / 'defenses-node.csv')
    for policy in ('none', 'rnd_node', 'ns_node'):
        for seed in settings['seeds']:
            result = tiger.simulate(graph, 'attack', attack=settings['attack'], steps=settings['steps'],
                                    defense=None if policy == 'none' else policy,
                                    defense_budget=0 if policy == 'none' else settings['k_d'], trials=1, seed=seed)
            expected = [float(row['value']) for row in data if row['policy'] == policy and int(row['seed']) == seed]
            assert [count / len(graph) for count in result.history()] == expected, (policy, seed)


def test_figure_provenance():
    manifest = json.loads((guide / 'manifest.json').read_text(encoding='utf8'))
    assert manifest['versions']['graph-tiger'] == '0.9.0'
    for name, digest in manifest['outputs'].items():
        path = (source / '_static' if name.startswith('lessons/') else extra) / name
        content = path.read_bytes()
        if path.suffix in {'.svg', '.csv', '.json'}:
            content = content.replace(b'\r\n', b'\n')
        assert sha256(content).hexdigest() == digest, name

    for folder in [guide, extra / 'approximation-results', extra / 'study-results', source / '_static/lessons']:
        for path in folder.iterdir():
            if path.suffix in {'.svg', '.png', '.gif', '.pdf'}:
                assert folder.name + '/' + path.name in manifest['outputs']


@pytest.mark.parametrize('lesson,study,step,policies,digits', [
    ('study-households', 'epidemics', 150, ['none', 'rnd_node'], 2),
    ('study-households', 'epidemics-spread', 150, ['none', 'add_edge_random'], 1),
    ('study-water', 'attacks', 30, ['rb_node', 'rb_edge'], 1),
    ('study-water', 'defenses-edge', 30, ['none', 'add_edge_preferential', 'rewire_edge_random_neighbor'], 1),
    ('defenses', 'defenses-node', 8, ['none', 'rnd_node', 'ns_node'], 1),
    ('rewiring', 'preventive-defense', 8, ['none', 'add_edge_random', 'add_edge_preferential',
                                         'rewire_edge_random'], 1),
])
def test_reported_means(lesson, study, step, policies, digits):
    data = rows(guide / (study + '.csv'))
    settings = json.loads((guide / (study + '.json')).read_text(encoding='utf8'))
    assert settings['environment']['graph-tiger'] == '0.9.0'
    text = page(lesson)
    for policy in policies:
        sample = [float(r['value']) for r in data if int(r['step']) == step
                  and r['policy'] == policy and r.get('b', '0.04') == '0.04']
        assert sample and all(0 <= v <= 1 for v in sample)
        assert f'{mean(sample):.{digits}%}' in text, (study, policy)


def test_outbreaks():
    data = rows(guide / 'sir-ensemble.csv')
    sizes = [float(r['final_recovered_fraction']) for r in data]
    assert len(sizes) == 100 and all(float(r['final_infected_fraction']) == 0 for r in data)
    text = page('study-households')
    assert f'{mean(sizes):.1%}' in text
    assert f'{sizes.count(3 / 34)} of 100 outbreaks' in text
    single = rows(guide / 'epidemics-sir.csv')
    recovered = next(float(r['value']) for r in single if r['policy'] == 'Recovered' and r['step'] == '150')
    assert f'{round(34 * recovered)} of 34 people had recovered ({recovered:.1%})' in text
    counts = rows(guide / 'sir-snapshots.csv')
    for field in ['infected', 'recovered']:
        values = [row[field] for row in counts]
        counts_text = ', '.join(values[:-1]) + ' and ' + values[-1]
        assert counts_text + (' people infected' if field == 'infected' else ' recovered') in text


def test_cascade_horizons():
    short = rows(guide / 'cascades-local.csv')
    full = rows(guide / 'local-complete.csv')
    assert short == [row for row in full if int(row['step']) <= 20]
    for row in full:
        if row['outcome'] == 'failed' and row['step'] in {'20', '200'}:
            assert f"{int(float(row['value'])):,}" in page('study-power')


def test_approximation_errors():
    data = rows(extra / 'approximation-results/measurements.csv')
    assert len({(r['seed'], r['measure'], r['k']) for r in data}) == len(data) == 150
    for row in data:
        expected = abs(float(row['estimate']) - float(row['exact']))
        assert isfinite(expected) and expected == float(row['absolute_error'])
        if row['k'] == '300':
            assert expected == 0


def test_timing_tables():
    folder = extra / 'timing-results'
    cpu = rows(folder / 'cpu.csv')
    for case in ['SIR', 'SIR-1000']:
        trials = [r for r in cpu if r['case'] == case]
        assert {int(r['jobs']) for r in trials} == {1, 4, 8, 16}
        assert len({(r['sha256'], r['next_seed']) for r in trials}) == 1
        for r in trials:
            assert median(json.loads(r['times_s'])) == float(r['median_s']) > 0

    speeds = {}
    for name, count in [('exact', 28), ('measures', 30), ('applications', 20)]:
        data = rows(folder / (name + '.csv'))
        assert len(data) == count
        for r in data:
            assert r.get('parity', r.get('parity_passed')) == 'True'
            ratio = float(r['cpu_median_seconds']) / float(r['gpu_median_seconds'])
            assert isfinite(ratio) and ratio > 0 and isclose(float(r['speedup']), ratio)
            key = r['measure'] if 'measure' in r else (r['area'], r['workload'])
            speeds.setdefault(key, []).append(f'"{ratio:.2f}×"')
    for values in speeds.values():
        assert ', '.join(values) in page('gpu')


def test_shortlist_results():
    data = rows(extra / 'plan-results/probe-quality.csv')
    text = page('research')
    for count, expected in [(30, 7), (100, 11)]:
        group = [r for r in data if int(r['probes']) == count]
        assert len({(r['model'], r['requested']) for r in group}) == len(group) == 19
        assert sum(r['hit'] == 'True' for r in group) == expected
        assert f"{mean(float(r['regret']) for r in group):.2%}" in text


def test_paper_comparisons():
    data = rows(extra / 'miobi-results/comparison.csv')
    assert len({(r['table'], r['graph'], r['method']) for r in data}) == len(data) == 378
    for miobi, counts in [(True, (84, 67, 80)), (False, (294, 157, 185))]:
        pairs = [(float(r['measured_pct']), float(r['paper_pct'])) for r in data
                 if r['method'].startswith('MIOBI') == miobi]
        assert (len(pairs), sum(round(x, 2) == y for x, y in pairs),
                sum(abs(x - y) <= .1 for x, y in pairs)) == counts
    campaign = rows(extra / 'plan-results/campaign.csv')
    assert len(campaign) == 14
    for field in ['gain40_pct', 'paper_gain40_pct']:
        assert f"{median(float(r[field]) for r in campaign):.2f}%" in page('research-edgerewire')
    for r in campaign:
        scores = [float(r[name]) for name in ['baseline', 'mu40', 'mu99', 'mu100', 'mu199', 'mu200']]
        assert all(x < y for x, y in zip(scores, scores[1:]))
        assert isclose(100 * (scores[1] / scores[0] - 1), float(r['gain40_pct']), abs_tol=1e-6)

    comparisons = rows(extra / 'netgel-results/miobi-oregon-correlations.csv')
    assert len(comparisons) == 90
    for unit in ['directed adjacency entry', 'undirected physical edge']:
        errors = [abs(float(r['observed_correlation']) - float(r['paper_correlation']))
                  for r in comparisons if r['edge_deletion_unit'] == unit]
        assert len(errors) == 45 and f'{mean(errors):.5f}' in page('research-netmelt')
    additions = rows(extra / 'netgel-results/additions.csv')
    assert len(additions) == 9 and all(float(r['gain']) > float(r['random_max']) for r in additions)


def test_replay_checks_data_and_allows_timing_variation(tmp_path):
    compare = runpy.run_path(str(source.parent / 'check_results.py'))['compare_csv']
    reference, fresh = tmp_path / 'reference.csv', tmp_path / 'fresh.csv'
    header = 'policy,seed,value,seconds\n'
    reference.write_text(header + 'none,2,0.7,1\n')
    fresh.write_text(header + 'none,2,0.7000000001,2\n')
    assert compare(reference, fresh) == 1
    for invalid in ['', 'none,2,0.6,1', 'none,2,,1', 'none,2,nan,1', 'none,2,0.7,inf',
                    'none,3,0.7,1', 'none,2,0.7,0', 'none,2,0.7,1\nnone,2,0.7,1']:
        fresh.write_text(header + invalid)
        with pytest.raises(AssertionError):
            compare(reference, fresh)
