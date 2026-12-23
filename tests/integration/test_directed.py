"""Independent checks for ordered links, directed scores and plan replay."""

from itertools import combinations, permutations

import networkx as nx
import numpy as np
import pytest

from graph_tiger.attacks import Attack, run_attack_method, get_attack_methods
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense, run_defense_method, get_defense_methods
from graph_tiger.diffusion import Diffusion
from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures
from graph_tiger.graphs import rewired_graph
from graph_tiger.measures import get_measures, run_measure
from graph_tiger.optimization import optimize


def test_directed_pagerank():
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([('a', 'b', 3), ('a', 'c', 1), ('b', 'a', 1)])
    graph.add_node('d')
    fields = {'strength': 'weight'}
    # Solve the stationary equations independently, including two dangling vertices.
    transitions = np.array([[0, .75, .25, 0], [1, 0, 0, 0], [.25] * 4, [.25] * 4])
    scores = np.linalg.solve(np.eye(4) - .85 * transitions.T, np.full(4, .15 / 4))
    options = dict(kind='pagerank', edge_fields=fields, tol=1e-12, raw=True)
    actual = [run_measure(graph, 'vertex_score', node=v, **options) for v in graph]
    assert np.allclose(actual, scores, atol=1e-10, rtol=0)
    ranking = [list(graph)[i] for i in np.argsort(-scores)]
    for select in [run_attack_method, run_defense_method]:
        assert select(graph, 'pr_node', 4, edge_fields=fields) == ranking
    assert run_attack_method(nx.DiGraph([(0, 1)]), 'pr_node', 1) == [1]
    assert run_attack_method(nx.DiGraph([(1, 0)]), 'pr_node', 1) == [0]
    assert run_attack_method(nx.DiGraph([(0, 1), (1, 2)]), 'pr_line_edge', 1) == [(1, 2)]


def test_directed_scores():
    graph = nx.path_graph(4, create_using=nx.DiGraph)
    for key, raw, scaled in [('reachable_pairs', 6, .5), ('component_count', 1, 0),
                             ('largest_connected_component', 4, 1), ('average_vertex_betweenness', 1, 1/6),
                             ('average_edge_betweenness', 10/3, 10/36)]:
        assert np.isclose(run_measure(graph, key, raw=True), raw)
        assert np.isclose(run_measure(graph, key, normalized=True, raw=True), scaled)
    assert evaluate(graph)['scores'] == {'largest_connected_component': 4}
    assert run_measure(graph, 'edge_connectivity') == run_measure(graph, 'node_connectivity') == 0
    with pytest.raises(ValueError, match='same direction'):
        run_measure(graph, 'reachable_pair_retention', reference=graph.to_undirected())
    reverse = graph.reverse()
    for key in ['reachable_pair_retention', 'operating_edge_fraction']:
        assert run_measure(reverse, key, reference=graph) == 0
    assert run_measure(reverse, 'reference_pair_fraction', reference=graph) == .5
    assert run_measure(graph, 'vertex_score', kind='strength', node=1, normalized=True) == 1/3
    assert run_measure(graph, 'edge_score', kind='degree', edge=(1, 2)) == 2
    assert run_measure(graph, 'edge_score', kind='degree', edge=(2, 1)) is None
    assert run_measure(graph, 'vertex_score', kind='harmonic', node=0) == 0
    assert run_measure(graph, 'vertex_score', kind='harmonic', node=3) > 1
    assert run_measure(graph, 'diameter') is None
    assert evaluate(graph, metrics='diameter')['scores']['diameter'] is None
    cycle = nx.cycle_graph(4, create_using=nx.DiGraph)
    for metric in ['node_connectivity', 'edge_connectivity']:
        assert run_measure(cycle, metric, raw=True) == 1
        assert np.isclose(run_measure(cycle, metric, normalized=True, raw=True), 1/3)


def test_directed_cuts():
    # Two complete groups share just one vertex despite minimum in- and out-degree two.
    joined = nx.DiGraph()
    for group in [(0, 1, 2), (2, 3, 4)]:
        joined.add_edges_from(permutations(group, 2))
    assert run_measure(joined, 'node_connectivity', raw=True) == 1
    joined.add_edges_from([(0, 3), (3, 0)])
    assert run_measure(joined, 'node_connectivity', raw=True) == 2

    # Exhaust all three-vertex digraphs and check each possible one-asset cut.
    edges = list(permutations(range(3), 2))
    for k in range(7):
        for arcs in combinations(edges, k):
            graph = nx.DiGraph()
            graph.add_nodes_from(range(3))
            graph.add_edges_from(arcs)
            for name, assets in [('node_connectivity', graph.nodes), ('edge_connectivity', graph.edges)]:
                expected = 0
                if nx.is_strongly_connected(graph):
                    expected = 2
                    for asset in assets:
                        after = graph.copy()
                        if name == 'node_connectivity':
                            after.remove_node(asset)
                        else:
                            after.remove_edge(*asset)
                        if not nx.is_strongly_connected(after):
                            expected = 1
                            break
                assert run_measure(graph, name, raw=True) == expected


def test_opposite_arcs():
    graph = nx.DiGraph([(0, 1), (1, 0), (2, 0)])
    failed = sample_failures(graph, asset='edge', count=3, seed=3)[0]
    assert set(failed['remove_edges']) == set(graph.edges)
    for method in ['add_edge_random', 'add_edge_pr', 'add_edge_deg', 'add_edge_preferential']:
        choices = run_defense_method(graph, method, k=2, excluded=[(1, 2)], seed=17)
        assert set(choices['added']) == {(2, 1), (0, 2)}
    assert Attack(graph, steps=1, runs=1, attack='pr_node').run_simulation() == [3, 1]
    assert len(Defense(graph, steps=1, runs=1, defense='add_edge_random', k_d=1).run_simulation()) == 2


def test_directed_search():
    graph = nx.DiGraph([(0, 1), (2, 3)])
    before = graph.copy()
    for mode in ['fixed_endpoint', 'degree_preserving', 'replacement']:
        for method, solver in [('ranked', None), ('greedy', None), ('joint', 'enumerate'), ('joint', 'beam')]:
            unit = 'swaps' if mode == 'degree_preserving' else 'replacements'
            plan = optimize(graph, 'rewire_edge', 1, 'reachable_pairs', 'maximize', mode=mode, method=method,
                            solver=solver, spend='exact', budget_unit=unit)
            report = evaluate(graph, plan, metrics='reachable_pairs', trace='graph')
            final = report['cases'][0]['trace'][-1]['graph']
            assert final.is_directed() and final.size() == 2
            assert plan['after'] == sum(len(nx.descendants(final, v)) for v in final)
            if mode == 'degree_preserving':
                assert set(final.edges) == {(0, 3), (2, 1)}
            if mode == 'fixed_endpoint':
                (u, v), = plan['actions'][0]['removed']
                (a, b), = plan['actions'][0]['added']
                assert (u == a) != (v == b)
    assert set(rewired_graph(graph, seed=2).edges) == {(0, 3), (2, 1)}
    assert nx.utils.graphs_equal(rewired_graph(graph, swaps=2, seed=2), before)
    with pytest.raises(ValueError, match='swaps'):
        rewired_graph(nx.DiGraph([(0, 1), (0, 2)]), max_tries=5, seed=2)
    assert nx.utils.graphs_equal(graph, before)
    bad = [{'removed': [(0, 1), (2, 3)], 'added': [(0, 2), (1, 3)]}]
    with pytest.raises(ValueError, match='degree'):
        optimize(graph, 'rewire_edge', 2, 'reachable_pairs', 'maximize', mode='degree_preserving', candidates=bad)


def test_directed_processes():
    graph = nx.path_graph(3, create_using=nx.DiGraph)
    models = [('SIR', dict(infected=[0], b=1, d=0), 'infected_count'),
              ('SIS', dict(infected=[0], b=1, d=0), 'infected_count'),
              ('independent_cascade', dict(seeds=[0], probability=1), 'active_count'),
              ('linear_threshold', dict(seeds=[0], threshold=.5), 'active_count')]
    for network, count in [(graph, 3), (graph.reverse(), 1)]:
        for name, params, metric in models:
            case = {'timeline': [dict(start=name, **params), {'advance': 2}]}
            assert evaluate(network, metrics=metric, scenarios=case)['scores'][metric] == count
        load = Cascading(network, attack=None, k_a=0, trips=[(0, 2, 7)], runs=1)
        assert load.capacity_og[1] == (7 if count == 3 else 0)
        for rule in ['degree', 'greedy', 'proportional', 'max_flow']:
            options = dict(start='local_load_sharing', initial_load={0: 3, 1: 0, 2: 0},
                           capacities={0: 3, 1: 4, 2: 4}, allocation=rule)
            events = [options, {'remove_nodes': [0]}, {'advance': 1}]
            scores = evaluate(network, scenarios={'timeline': events}, metrics=['served_load', 'lost_load'])['scores']
            assert scores['served_load'] == (3 if count == 3 else 0)
            assert scores['served_load'] + scores['lost_load'] == 3
    case = {'timeline': [{'start': 'crucitti'}, {'advance': 1}]}
    assert np.isclose(evaluate(graph, scenarios=case, metrics='network_efficiency')['scores']['network_efficiency'], 2.5/6)


def test_policy_connectivity_after_edits():
    graph = nx.cycle_graph(4, create_using=nx.DiGraph)
    nx.set_edge_attributes(graph, 1, 'flow')
    fields = {'strength': 'flow'}
    for action in [{'attack': 'eig_node'}, {'defense': 'add_edge_eig'},
                   {'attack': 'netmelt_edge'}, {'defense': 'add_edge_netgel'}]:
        for split in [{'remove_edges': [(0, 1)]}, {'set_edges': [(0, 1, {'flow': 0})]}]:
            with pytest.raises(ValueError, match='strongly connected'):
                evaluate(graph, scenarios={'timeline': [split, action]}, edge_fields=fields,
                         edge_attributes={'flow': 1})
        assert graph[0][1]['flow'] == 1
    result = evaluate(graph, scenarios={'timeline': [{'remove_edges': [(0, 1)]}, {'attack': 'pr_node'}]})
    assert result['scores']['largest_connected_component'] == 3


def test_directed_registry():
    with pytest.raises(TypeError, match='boolean'):
        get_attack_methods(directed='no')
    assert set(get_attack_methods(directed=True)) == set(get_attack_methods()) - {'ns_node', 'ns_line_edge'}
    assert set(get_defense_methods(directed=True)) == set(get_defense_methods()) - {'ns_node'}
    graph = nx.DiGraph([(0, 1), (1, 2)])
    with pytest.raises(ValueError, match='simple'):
        get_attack_methods(graph=nx.MultiDiGraph(graph))
    with pytest.raises(ValueError, match='edge_fields'):
        get_defense_methods(edge_fields={'strength': 'traffic'})
    with pytest.raises(ValueError, match='directed'):
        get_attack_methods(graph=nx.Graph(), directed=True)
    assert 'pr_node' in get_attack_methods(graph=graph)
    assert 'add_edge_pr' in get_defense_methods(graph=graph)
    assert not {'ns_node', 'netmelt_edge', 'eig_node', 'eig_line_edge'}.intersection(get_attack_methods(graph=graph))
    assert not {'ns_node', 'add_edge_netgel', 'add_edge_eig'}.intersection(get_defense_methods(graph=graph))
    graph.add_edge(2, 0)
    nx.set_edge_attributes(graph, 1, 's')
    graph[2][0]['s'] = 0
    assert 'netmelt_edge' in get_attack_methods(graph=graph)
    weighted = get_attack_methods(graph=graph, edge_fields={'strength': 's'})
    assert 'netmelt_edge' not in weighted and 'eig_line_edge' in weighted
    assert 'add_edge_netgel' not in get_defense_methods(graph=graph, edge_fields={'strength': 's'})
    scores = get_measures(include_options=True, directed=True)
    assert {'vertex_score', 'edge_score', 'reachable_pairs'} <= set(scores)
    assert {'number_spanning_trees', 'edge_expansion', 'conductance'} <= set(scores)
    assert not {'natural_connectivity', 'spectral_gap'}.intersection(scores)


def test_directional_scores_and_policies():
    g = nx.DiGraph()
    g.add_weighted_edges_from([('A', 'B', 4), ('C', 'B', 2), ('B', 'D', 3), ('A', 'C', 1)])
    before = g.copy()
    for direction, degree, strength, top in [('in', 2/3, 6, 'B'), ('out', 1/3, 3, 'A'), ('total', .5, 9, 'B')]:
        options = dict(node='B', kind='degree', direction=direction)
        assert run_measure(g, 'vertex_score', **options) == degree
        assert evaluate(g, metrics='vertex_score', measure_options={'vertex_score': options})['scores']['vertex_score'] == degree
        weighted = dict(node='B', kind='strength', direction=direction, edge_fields={'strength': 'weight'})
        assert run_measure(g, 'vertex_score', **weighted) == strength
        assert run_measure(g, 'vertex_score', normalized=True, weight_bound=4, **weighted) == strength / (24 if direction == 'total' else 12)
        for select in [run_attack_method, run_defense_method]:
            for method in ['id_node', 'rd_node']:
                assert select(g, method, 1, direction=direction) == [top]
    assert run_measure(g, 'vertex_score', node='A', kind='harmonic', direction='out') == 2.5
    assert run_measure(g, 'vertex_score', node='A', kind='harmonic') == 0
    for graph, direction in [(g, 'none'), (g.to_undirected(), 'in')]:
        with pytest.raises(ValueError, match='direction'):
            run_attack_method(graph, 'id_node', 1, direction=direction)
        with pytest.raises(ValueError, match='direction'):
            run_measure(graph, 'vertex_score', node='A', kind='degree', direction=direction)
    with pytest.raises(ValueError, match='direction'):
        run_defense_method(g, 'rnd_node', 1, direction='out')
    assert nx.utils.graphs_equal(g, before)


def test_directional_replay():
    g = nx.DiGraph([(0, 1), (0, 2), (2, 1), (1, 3)])
    events = [dict(defense='id_node', direction='in'), dict(attack='id_node', direction='out')]
    report = evaluate(g, scenarios=dict(timeline=events), trace='graph')
    assert set(report['cases'][0]['trace'][-1]['graph']) == {1, 2, 3}
    options = {'vertex_score': dict(kind='degree', node=3, direction='in')}
    plan = optimize(g, 'add_edge', 1, 'vertex_score', 'maximize', measure_options=options)
    assert plan['after'] == evaluate(g, plan, metrics='vertex_score')['scores']['vertex_score'] == 2/3
    assert Attack(g, attack='id_node', direction='out', runs=1, steps=1).attacked == [0]
    assert Defense(g, defense='id_node', direction='in', k_d=1, runs=1, steps=1).protected == [1]
    with pytest.raises(ValueError, match='direction'):
        evaluate(g, scenarios={'timeline': [dict(remove_nodes=[1], direction='in')]})


def test_directed_components_and_distances():
    g = nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 3)])
    strong = dict(connectivity_kind='strong')
    for name, expected in [('component_count', 3), ('largest_connected_component', 2),
                           ('binary_connectivity', 0)]:
        assert run_measure(g, name, **strong) == expected
        assert evaluate(g, metrics=name, **strong)['scores'][name] == expected
    name = 'largest_connected_component'
    assert run_measure(g, name, normalized=True, **strong) == .5
    assert evaluate(g, metrics={name: dict(normalized=True)}, **strong)['scores'][name] == .5
    assert evaluate(g, metrics='diameter', disconnected='largest_component', **strong)['scores']['diameter'] == 1
    with pytest.raises(ValueError, match='connected'):
        evaluate(g, disconnected='raise', **strong)
    plan = optimize(g, 'add_edge', 1, 'largest_connected_component', 'maximize', connectivity='require', **strong)
    assert plan['before'] == 2 and plan['after'] == evaluate(g, plan)['scores']['largest_connected_component'] == 4
    with pytest.raises(ValueError, match='separates'):
        evaluate(g, dict(actions=[dict(removed=[(1, 0)])]), connectivity='preserve', **strong)
    assert run_measure(g, 'eccentricity', node=0) == 3
    assert run_measure(g, 'eccentricity', node=3) is None
    assert run_measure(g, 'eccentricity', node=3, direction='in') == 3
    assert run_measure(g, 'radius') == 2
    assert run_measure(g, 'radius', direction='in') == 3
    assert run_measure(g, 'diameter') is None


def test_directed_endpoints():
    g = nx.path_graph(3, create_using=nx.DiGraph)
    assert Attack(g, steps=2, runs=1, normalized=True).run_simulation() == [1., .5, 1.]
    name = 'largest_connected_component'
    assert evaluate(g, metrics={name: dict(normalized=True)}, scenarios={'remove_nodes': [0, 1]})['scores'][name] == 1
    for name in ['node_connectivity', 'edge_connectivity']:
        empty = nx.DiGraph()
        assert run_measure(empty, name) == evaluate(empty, metrics=name)['scores'][name] is None
    g.add_edges_from([(2, 0), (0, 2)])
    expected = run_attack_method(g, 'eig_line_edge', 1)
    g.add_node(3)
    assert 'eig_line_edge' in get_attack_methods(graph=g)
    assert run_attack_method(g, 'eig_line_edge', 1) == expected
    assert 'eig_node' not in get_attack_methods(graph=g)


def test_directed_trees_and_cuts():
    g = nx.DiGraph()
    g.add_weighted_edges_from([(0, 1, 2), (0, 2, 3), (1, 2, 5), (2, 1, 7)])
    fields = dict(conductance='weight', strength='weight')
    # The three trees rooted at 0 have weights 6, 10 and 21.
    assert run_measure(g, 'number_spanning_trees', root=0) == 3
    assert run_measure(g, 'number_spanning_trees', root=1) == 0
    for graph, direction in [(g, 'out'), (g.reverse(), 'in')]:
        opts = dict(root=0, direction=direction)
        assert np.isclose(run_measure(graph, 'number_spanning_trees', edge_fields=fields, raw=True, **opts), 37)
        result = evaluate(graph, metrics='number_spanning_trees', edge_fields=fields,
                          measure_options={'number_spanning_trees': dict(log=True, **opts)})
        assert np.isclose(result['scores']['number_spanning_trees'], np.log(37))
    assert run_measure(g, 'edge_expansion') == 2
    assert run_measure(g, 'edge_expansion', direction='in') == 0
    assert run_measure(g, 'conductance', group=[0]) == 1
    assert run_measure(g, 'conductance', group=[1], direction='in', edge_fields=fields) == 1
    assert run_measure(g, 'boundary_size', group=[1], direction='out', edge_fields=fields) == 5
    with pytest.raises(ValueError, match='root'):
        run_measure(g, 'number_spanning_trees')
    with pytest.raises(ValueError, match='directed'):
        run_measure(g.to_undirected(), 'number_spanning_trees', root=0)


def test_dataset_direction():
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    from graph_tiger import graphs

    with tempfile.TemporaryDirectory() as temp, patch.object(graphs, 'graph_dir', temp + '/'), patch.object(graphs, 'download_dataset'):
        for key, filename in [('p2p_gnuetella08', 'p2p-Gnutella08'), ('cit_hep_th', 'cit-HepTh'),
                              ('wiki_vote', 'wiki-Vote'), ('email_eu_all', 'email-EuAll')]:
            Path(temp, filename + '.txt').write_text('a b\nb a\nb c\nc c\nd d\n')
            for directed in (False, True):
                graph = graphs.graph_loader(key, directed=directed)
                assert graph.is_directed() == directed
                assert graph.has_edge('c', 'b') == (not directed)
                assert graph.degree('d') == 0
                assert evaluate(graph)['scores']['largest_connected_component'] == 3
                plan = optimize(graph, 'add_edge', 1, 'largest_connected_component', 'maximize')
                assert evaluate(graph, plan)['scores']['largest_connected_component'] == 4
                raw = graphs.graph_loader(key, directed=directed, remove_self_loops=False)
                assert set(nx.selfloop_edges(raw)) == {('c', 'c'), ('d', 'd')}
                assert raw.size() == graph.size() + 2
            largest = graphs.graph_loader(key, directed=True, largest_component=True, connectivity_kind='strong')
            assert set(largest) == {'a', 'b'}
    with pytest.raises(ValueError, match='directed'):
        graphs.graph_loader('karate', directed=True)
    with pytest.raises(TypeError, match='remove_self_loops'):
        graphs.graph_loader('karate', remove_self_loops='False')


def test_directional_rankings():
    # Outgoing scores can be checked independently by following the transpose.
    g = nx.DiGraph([(0, 1), (0, 2), (0, 3), (1, 2), (2, 3), (3, 0)])
    for direction, h in [('in', g), ('out', g.reverse())]:
        for kind, score in [('pagerank', nx.pagerank), ('eigenvector', nx.eigenvector_centrality),
                            ('katz', nx.katz_centrality), ('harmonic', nx.harmonic_centrality)]:
            expected = score(h)
            for v in g:
                actual = run_measure(g, 'vertex_score', node=v, kind=kind, direction=direction)
                assert actual == pytest.approx(expected[v], abs=1e-5)
            if kind in ('pagerank', 'eigenvector'):
                method = 'pr_node' if kind == 'pagerank' else 'eig_node'
                for select in (run_attack_method, run_defense_method):
                    top, = select(g, method, 1, direction=direction)
                    assert expected[top] == max(expected.values())
        for kind, fn in [('deg', nx.in_degree_centrality), ('pr', nx.pagerank), ('eig', nx.eigenvector_centrality)]:
            expected = fn(nx.line_graph(h))
            edge, = run_attack_method(g, kind + '_line_edge', 1, direction=direction)
            assert expected[edge if direction == 'in' else edge[::-1]] == pytest.approx(max(expected.values()))
        for method in ('id_edge', 'rd_edge'):
            edge, = run_attack_method(g, method, 1, direction=direction)
            scores = {(a, b): h.in_degree(a) * h.in_degree(b) for a, b in g.edges}
            assert scores[edge] == max(scores.values())
    assert run_attack_method(g, 'pr_node', 1) == run_attack_method(g, 'pr_node', 1, direction='in')
    with pytest.raises(ValueError, match='direction'):
        run_attack_method(g, 'pr_node', 1, direction='total')


def test_directional_defense_edges():
    g = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (0, 3), (3, 1)])
    choices = list(nx.non_edges(g))
    for direction, h in [('in', g), ('out', g.reverse())]:
        degree = dict(h.in_degree)
        for method, scores in [('deg', degree), ('pr', nx.pagerank(h)), ('eig', nx.eigenvector_centrality(h))]:
            changes = run_defense_method(g, 'add_edge_' + method, 1, direction=direction)
            edge, = changes['added']
            products = {(u, v): scores[u] * scores[v] for u, v in choices}
            assert products[edge] == pytest.approx(max(products.values()), abs=1e-5)
        edge, = run_defense_method(g, 'add_edge_preferential', 1, direction=direction)['added']
        assert edge == min(choices, key=lambda e: (sum(map(degree.get, e)), max(map(degree.get, e)), e))
        for method in ('rewire_edge_preferential', 'rewire_edge_preferential_random'):
            changes = run_defense_method(g, method, 1, seed=6, direction=direction)
            u, v = changes['removed'][0]
            a, b = changes['added'][0]
            assert g.has_edge(u, v) and (a, b) in choices
            if method == 'rewire_edge_preferential':
                assert degree[u] == max(degree.values()) and v == b
            else:
                assert (u == a and degree[u] <= degree[v]) or (v == b and degree[v] <= degree[u])


def test_rooted_tree_plans():
    g = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
    for direction in ('in', 'out'):
        options = {'number_spanning_trees': dict(root=1, direction=direction)}
        plan = optimize(g, 'add_edge', 1, 'number_spanning_trees', 'maximize', measure_options=options)
        expected = 0
        for edge in nx.non_edges(g):
            h = g.copy()
            h.add_edge(*edge)
            count = 0
            for edges in combinations(h.edges, len(g) - 1):
                tree = h.edge_subgraph(edges)
                if direction == 'in':
                    tree = tree.reverse()
                count += nx.is_arborescence(tree) and tree.in_degree(1) == 0
            expected = max(expected, count)
        assert plan['after'] == evaluate(g, plan, metrics='number_spanning_trees')['scores']['number_spanning_trees']
        assert plan['after'] == expected
    with pytest.raises(ValueError, match='exact'):
        run_measure(g, 'number_spanning_trees', root=0, k=2)


def test_directional_processes():
    g = nx.DiGraph([(0, 1), (0, 2), (2, 1), (1, 3)])
    for direction, top, degree in [('out', 0, g.out_degree), ('in', 1, g.in_degree)]:
        settings = dict(steps=1, runs=1, direction=direction)
        model = Diffusion(g, diffusion='min', method='id_node', k=1, **settings)
        assert model.vaccinated == {top}
        cascade = Cascading(g, model='local_load_sharing', attack=None, k_a=0, **settings)
        assert cascade.capacity_og == dict(degree)
        timeline = [dict(start='local_load_sharing', direction=direction)]
        result = evaluate(g, scenarios=dict(timeline=timeline), metrics='served_load')
        assert result['scores']['served_load'] == g.size()
    assert Attack(g, attack='id_node', steps=1, runs=1, connectivity_kind='strong').run_simulation() == [1, 1]
    with pytest.raises(ValueError, match='component'):
        Attack(g, robust_measure='diameter', connectivity_kind='strong')
    with pytest.raises(ValueError, match='direction'):
        Diffusion(g, diffusion='min', method='rnd_node', k=1, direction='in')


def test_weighted_timeline_plan_replay():
    g = nx.DiGraph()
    g.add_edge('A', 'B', traffic=2, minutes=3)
    fields = dict(strength='traffic', distance='minutes')
    events = [dict(decision='initial'), dict(defense='add_edge_deg', direction='out')]
    scenario = dict(timeline=events)
    options = {'vertex_score': dict(node='A', kind='strength', direction='in')}

    def link(u, v):
        assert (u, v) == ('B', 'A')
        return dict(traffic=5, minutes=7)

    for data in [link('B', 'A'), link]:
        plan = optimize(g, 'protect_node', 1, 'vertex_score', 'maximize', spend='exact',
                        edge_fields=fields, edge_attributes=data, connectivity_kind='strong',
                        measure_options=options, scenarios=scenario)
        if isinstance(data, dict):
            data['traffic'] = 99
        scores = evaluate(g, plan, metrics=['vertex_score', 'component_count', 'diameter'],
                          scenarios=scenario)['scores']
        assert scores == dict(vertex_score=5, component_count=1, diameter=7)
        assert scores['vertex_score'] == plan['after']
        assert g.size() == 1 and g['A']['B'] == dict(traffic=2, minutes=3)


def test_connectivity_validation_before_spectral_search():
    for kind in ('strong', 'unknown'):
        with pytest.raises(ValueError, match='connectivity'):
            optimize(nx.path_graph(5), 'rewire_edge', 1, 'algebraic_connectivity', 'maximize',
                     method='edgerewire', mode='degree_preserving', budget_unit='swaps',
                     connectivity_kind=kind)


def test_active_policy_direction():
    # An inactive degree policy must not make an unrelated policy directional.
    g = nx.DiGraph([(0, 1), (1, 2), (2, 1)])
    for model, options in [(Attack, dict(attack='rnd_node', defense='id_node', k_d=0)),
                           (Defense, dict(defense='rnd_node', k_d=1)),
                           (Diffusion, dict(method='id_node')),
                           (Cascading, dict(k_a=0))]:
        with pytest.raises(ValueError, match='direction'):
            model(g, steps=1, runs=1, direction='in', **options)


def test_directed_cut_after_removal():
    g = nx.DiGraph([(0, 1), (1, 0), (1, 2)])
    for direction in ['in', 'out', 'total']:
        options = {'conductance': dict(group=[0, 1], direction=direction)}
        result = evaluate(g, scenarios={'remove_nodes': [2]}, metrics='conductance', measure_options=options)
        assert result['scores']['conductance'] is None


def test_directional_load_after_interventions():
    g = nx.DiGraph()
    g.add_weighted_edges_from([(0, 1, 1), (0, 2, 3), (2, 0, 2), (2, 1, 1)])
    nx.set_edge_attributes(g, 10, 'limit')
    g[0][2]['limit'] = 2
    fields = dict(strength='weight', capacity='limit')
    # Incoming, outgoing and total load at 0 are 2, 4 and 6. The share sent
    # to 2 is respectively 1.2, 4 and 4.5, of which the link carries at most 2.
    for direction, initial, lost in [('in', 7, 0), ('out', 7, 2), ('total', 14, 2.5)]:
        for kind, groups in [('weak', 1), ('strong', 2)]:
            start = dict(start='local_load_sharing', direction=direction, beta=1, capacities=dict.fromkeys(g, 20))
            events = [start, dict(defense='id_node', direction='in'),
                      dict(attack='id_node', direction='out'), dict(advance=1)]
            scores = evaluate(g, scenarios=dict(timeline=events), edge_fields=fields, connectivity_kind=kind,
                              metrics=['lost_load', 'served_load', 'component_count', 'binary_connectivity'],
                              measure_options={'binary_connectivity': {'connectivity_kind': 'strong'}})['scores']
            assert scores == pytest.approx(dict(lost_load=lost, served_load=initial - lost,
                                                component_count=groups, binary_connectivity=0))
    assert g.size() == 4 and g[0][2]['limit'] == 2


def main():
    test_directional_load_after_interventions()
    test_weighted_timeline_plan_replay()
    test_connectivity_validation_before_spectral_search()
    test_active_policy_direction()
    test_directed_cut_after_removal()
    test_directional_rankings()
    test_directional_processes()
    test_rooted_tree_plans()
    test_directional_defense_edges()
    test_directional_scores_and_policies()
    test_directional_replay()
    test_directed_components_and_distances()
    test_directed_endpoints()
    test_directed_trees_and_cuts()
    test_dataset_direction()
    test_directed_pagerank()
    test_directed_scores()
    test_directed_cuts()
    test_opposite_arcs()
    test_directed_search()
    test_directed_processes()
    test_policy_connectivity_after_edits()
    test_directed_registry()


if __name__ == '__main__':
    main()
