import csv
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import numpy as np

from graph_tiger.edge_manipulation import spectral_candidates
from graph_tiger.evaluation import evaluate
from graph_tiger.graphs import graph_loader
from graph_tiger.measures import run_measure
from graph_tiger.optimization import optimize
from ..experiments.simulations.process_cohort import club_split


def test_observed_club_split():
    result = club_split()
    assert result['members'] == 32
    # The propagation rule has an exact reference. Agreement with the
    # observed membership is an empirical result, not a required accuracy.
    correct = list(result['correct_by_priority'].values())
    assert len(correct) == 2 and 0 < result['tied'] < result['members']
    assert abs(correct[0] - correct[1]) <= result['tied']


def offline_graph(name, **kwargs):
    folder = Path(__file__).resolve().parents[2] / 'datasets'
    with patch('graph_tiger.graphs.graph_dir', str(folder) + '/'), \
            patch('urllib.request.urlretrieve', side_effect=AssertionError('offline fixture is missing')):
        return graph_loader(name, **kwargs)


def test_full_gnutella():
    graph = offline_graph('p2p_gnuetella08')
    assert (len(graph), graph.size()) == (6301, 20777)
    assert sorted(map(len, nx.connected_components(graph))) == [2, 6299]


def test_offline_graphs():
    here = Path(__file__).resolve().parent
    with (here.parent / 'fixtures' / 'dataset-baselines.csv').open(encoding='utf8') as stream:
        rows = list(csv.DictReader(stream))
    assert [r['fixture'] for r in rows] == ['karate_unweighted', 'oregon_1', 'p2p_gnuetella08']
    for row in rows:
        name = row['fixture']
        if name == 'karate_unweighted':
            graph = nx.karate_club_graph()
            for _, _, data in graph.edges(data=True):
                data.clear()
        else:
            raw = (here.parents[1] / 'datasets' / row['source']).read_bytes()
            assert sha256(raw.replace(b'\r\n', b'\n')).hexdigest() == row['source_sha256_lf_or_mat']
            graph = offline_graph(name, largest_component=True)
        assert nx.is_connected(graph)
        assert (len(graph), graph.size()) == (int(row['nodes']), int(row['edges']))
        edges = sorted(tuple(sorted((int(a), int(b)))) for a, b in graph.edges)
        text = ''.join('{} {}\n'.format(a, b) for a, b in edges)
        assert sha256(text.encode('ascii')).hexdigest() == row['numeric_edge_list_sha256']
        assert sum(nx.triangles(graph).values()) // 3 == int(row['triangles'])
        for metric in ['spectral_radius', 'spectral_gap', 'algebraic_connectivity']:
            value = run_measure(graph, metric, raw=True)
            assert np.isclose(value, float(row[metric]), atol=1e-8, rtol=1e-7), (name, metric, value)


def test_low_mode_candidates():
    # Independent five-finalist companion run, checked on the same input hashes.
    expected = {'p2p_gnuetella08': (40921.03838995603, .035322089327075354),
                'oregon_1': (60057.80291521008, .0013570453566675161)}
    for name, additions, replacements in [('p2p_gnuetella08', 498, 2466), ('oregon_1', 419, 2095)]:
        graph = offline_graph(name, largest_component=True)
        pool = spectral_candidates(graph)
        assert len(pool['additions']) == additions
        assert len(pool['replacements']) == len(pool['estimates']) == replacements
        for edit in pool['replacements']:
            assert graph.has_edge(*edit['removed'][0])
            assert not graph.has_edge(*edit['added'][0])
        for metric in ['algebraic_connectivity', 'effective_resistance']:
            sign = -1 if metric == 'algebraic_connectivity' else 1
            ranks = sorted(range(replacements), key=lambda i: sign * pool['estimates'][i][metric])
            for i in ranks[:5]:
                current = graph.copy()
                current.add_edges_from(pool['replacements'][i]['added'])
                current.remove_edges_from(pool['replacements'][i]['removed'])
                assert current.size() == graph.size() and nx.is_connected(current)
            objective = 'resistance_decrease' if sign == 1 else metric
            plan = optimize(graph, 'rewire_edge', 1, objective, 'maximize', mode='replacement',
                            candidates=[pool['replacements'][i] for i in ranks[:5]],
                            seed=29, connectivity='require')
            gain = plan['after'] - plan['before']
            assert np.isclose(gain, expected[name][0 if sign == 1 else 1], atol=1e-8, rtol=1e-7)
            if sign == 1:
                move = plan['actions'][0]
                current = graph.copy()
                current.remove_edges_from(move['removed'])
                current.add_edges_from(move['added'])
                undo = {'removed': move['added'], 'added': move['removed']}
                reverse = evaluate(current, {'actions': [undo]}, metrics=objective)
                assert abs(reverse['scores'][objective] + gain) < 1e-7


def test_empirical_outages():
    # Compare a bounded decision with direct component counts after each outage.
    for name in ['ky2', 'oregon_1', 'p2p_gnuetella08']:
        graph = offline_graph(name)
        nodes = sorted(graph, key=graph.degree, reverse=True)[:3]
        expected = {}
        for node in nodes:
            remaining = graph.copy()
            remaining.remove_node(node)
            expected[node] = sum(len(c) * (len(c) - 1) // 2 for c in nx.connected_components(remaining))
        plan = optimize(graph, 'remove_node', 1, 'reachable_pairs', 'minimize',
                        candidates=nodes, method='joint', seed=17)
        chosen = plan['actions'][0]['removed_nodes'][0]
        replay = evaluate(graph, plan, metrics='reachable_pairs')
        assert plan['after'] == replay['scores']['reachable_pairs'] == min(expected.values()) == expected[chosen]
        scenario = {'remove_nodes': [chosen]}
        defense = optimize(graph, 'protect_node', 1, 'reachable_pairs', 'maximize',
                           candidates=nodes, scenarios=scenario, seed=17)
        protected = evaluate(graph, defense, metrics='reachable_pairs', scenarios=scenario)
        assert defense['before'] == plan['after']
        assert protected['scores']['reachable_pairs'] == sum(
            len(c) * (len(c) - 1) // 2 for c in nx.connected_components(graph))
        assert all(v in graph for v in nodes)


def test_empirical_processes():
    graph = offline_graph('as_733')
    raw = offline_graph('as_733', remove_self_loops=False)
    assert len(graph) == len(raw) == 3015
    assert (graph.size(), raw.size(), nx.number_of_selfloops(raw)) == (5156, 5539, 383)
    assert set(graph.edges) == {(u, v) for u, v in raw.edges if u != v}
    source = max(graph, key=graph.degree)
    case = {'timeline': [dict(start='SIR', infected=[source], b=1, d=1), {'advance': 1}]}
    result = evaluate(graph, metrics=['infected_count', 'recovered_count'], scenarios=case, seed=17)
    assert result['scores'] == {'infected_count': graph.degree(source), 'recovered_count': 1}

    graph = offline_graph('electrical')
    source = max(graph, key=graph.degree)
    links = list(graph.edges(source))
    start = dict(start='local_load_sharing', initial_load=dict.fromkeys(graph, 1),
                 capacities=dict.fromkeys(graph, 2))
    metrics = ['served_load', 'pending_load', 'lost_load']
    for removed, lost in [(links, 1), (links[:-1], 0)]:
        case = {'timeline': [start, {'remove_edges': removed}, {'remove_nodes': [source]}, {'advance': 2}]}
        result = evaluate(graph, metrics=metrics, scenarios=case, seed=17)
        assert result['scores'] == dict(served_load=len(graph) - lost, pending_load=0, lost_load=lost)
    assert graph.degree(source) == len(links)


def main():
    test_observed_club_split()
    test_full_gnutella()
    test_offline_graphs()
    test_low_mode_candidates()
    test_empirical_outages()
    test_empirical_processes()


if __name__ == '__main__':
    main()
