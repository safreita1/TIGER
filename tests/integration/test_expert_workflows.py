import math
from random import Random

import networkx as nx

from graph_tiger.attacks import run_attack_method
from graph_tiger.diffusion import Diffusion
from graph_tiger.evaluation import evaluate
from graph_tiger.influence import Influence
from graph_tiger.measures import get_measures, run_measure
from graph_tiger.optimization import optimize


def rejected(call, *args, error=ValueError, **kwargs):
    try:
        call(*args, **kwargs)
    except error:
        return
    raise AssertionError('expected invalid input to be rejected')


def test_exact_and_sampled_study_objectives():
    from ..experiments.scenarios.expert_review import check_objective

    for name, k in [('node_connectivity', math.inf), ('average_edge_betweenness', 3)]:
        check_objective(nx.cycle_graph(6), 'add_edge', name, 'maximize', k, 'joint')


def test_scaling_domain():
    for graph in [nx.Graph(), nx.path_graph(5), nx.cycle_graph(4),
                  nx.disjoint_union(nx.complete_graph(3), nx.complete_graph(3))]:
        for metric in ['spectral_scaling', 'generalized_robustness_index']:
            assert run_measure(graph, metric) is None
            assert run_measure(graph, metric, raw=True, k=2) is None
            assert evaluate(graph, metrics=metric)['scores'][metric] is None


def test_complete_loss():
    graph = nx.path_graph(4)
    result = evaluate(graph, scenarios={'remove_nodes': list(graph)}, metrics=get_measures())
    scores = result['scores']
    assert set(scores) == set(get_measures())
    for metric in ['node_connectivity', 'edge_connectivity', 'average_distance', 'diameter']:
        assert scores[metric] is None
        assert result['cases'][0]['status'][metric] == 'undefined'
    assert scores['largest_connected_component'] == scores['spectral_radius'] == 0


def test_betweenness_samples():
    graph = nx.path_graph(5)
    for k in [0, -1, 1.5, -math.inf, math.nan, True]:
        for metric in ['average_vertex_betweenness', 'average_edge_betweenness']:
            rejected(run_measure, graph, metric, k=k, error=ValueError if type(k) is int else TypeError)
        for attack in ['ib_node', 'rb_node', 'ib_edge', 'rb_edge']:
            rejected(run_attack_method, graph, attack, k=1, approx=k)
    rejected(run_measure, graph, 'average_vertex_betweenness', k=1)
    rejected(optimize, graph, 'add_edge', 1, 'average_vertex_betweenness', 'minimize',
             measure_options={'average_vertex_betweenness': {'k': 1}})
    for attack in ['ib_node', 'rb_node']:
        rejected(run_attack_method, graph, attack, k=1, approx=1)
    for metric in ['average_vertex_betweenness', 'average_edge_betweenness']:
        assert math.isfinite(run_measure(graph, metric, k=2, seed=42))
        assert run_measure(graph, metric, k=5) == run_measure(graph, metric)
    assert math.isfinite(run_measure(graph, 'average_edge_betweenness', k=1, seed=42))


def test_invalid_simulation_options():
    graph = nx.path_graph(4)
    for name in ['b', 'c', 'd']:
        for value in [math.nan, math.inf, '0.1', None]:
            rejected(Diffusion, graph, **{name: value})
            case = {'timeline': [{'start': 'SIS', name: value}]}
            rejected(evaluate, graph, scenarios=case)
    for name in ['steps', 'runs']:
        for value in [1.5, True, math.nan]:
            rejected(Diffusion, graph, **{name: value})
    assert len(Diffusion(graph, runs=1, steps=0, _prepare_plots=False).run_simulation()) == 1


def test_live_influence_link_validation():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 0., 'chance')
    nx.set_edge_attributes(graph, 1., 'share')
    independent = dict(start='independent_cascade', seeds=[0])
    competitive = dict(start='competitive_cascade', message_seeds={1: [0], 2: [2]},
                       probability={1: 'chance', 2: 0})
    threshold = dict(start='linear_threshold', seeds=[0], threshold=1)
    for start in [independent, competitive, threshold]:
        fields = {'strength': 'share'} if start == threshold else (
            {'probability': 'chance'} if start == independent else {})
        invalid = [{'share': -1}, {'share': math.nan}] if start == threshold else [{}, {'chance': 1.2}]
        for data in invalid:
            edit = {'actions': [{'added': [(0, 3)], 'attributes': [data]}]}
            rejected(evaluate, graph, edge_fields=fields, scenarios={'timeline': [start, edit, {'advance': 1}]})
        edit = {'actions': [{'added': [(0, 3)], 'attributes': [{'chance': 1, 'share': 1}]}]}
        result = evaluate(graph, metrics='active_count', edge_fields=fields, scenarios={'timeline': [start, edit, {'advance': 1}]})
        assert result['scores']['active_count'] == (3 if start == threshold else 2)
    assert not graph.has_edge(0, 3)


def test_protected_score_names():
    graph = nx.path_graph(4)
    for metric in ['reachable_pairs', 'operating_fraction', 'bridges', 'delivery_fraction', 'diameter']:
        rejected(evaluate, graph, metrics=metric, reducers={metric: lambda history: 999})
    for option in ['raw', 'seed', 'backend', 'use_gpu']:
        rejected(evaluate, graph, metrics='spectral_radius', measure_options={'spectral_radius': {option: True}})
    result = evaluate(graph, metrics='smallest', reducers={'smallest': lambda h: min(e['nodes'] for e in h)})
    assert result['scores']['smallest'] == 4


def test_zero_budget_policy():
    graph = nx.path_graph(3)
    for kind in ['attack', 'defense']:
        rejected(evaluate, graph, scenarios={'timeline': [{kind: 'unknown', 'budget': 0}]})
        result = evaluate(graph, scenarios={'timeline': [{kind: 'id_node', 'budget': 0}]})
        assert result['scores']['largest_connected_component'] == 3


def test_priority_permutation():
    rejected(Influence, nx.path_graph(3), model='competitive_cascade', message_seeds={1: [0], 2: [2]},
             tie_break='priority', priority=[1, 2, 1])


def test_sampled_centralities_follow_trial_seeds():
    for k in [1, 2, 6]:
        value = run_measure(nx.complete_graph(6), 'average_edge_betweenness', k=k, seed=1, raw=True)
        assert math.isclose(value, 1)

    graph = nx.path_graph(12)
    options = dict(betweenness=dict(node=3, k=3), edge_betweenness=dict(edge=(4, 5), k=3),
                   vertex_score=dict(kind='betweenness', node=3, k=3),
                   edge_score=dict(kind='betweenness', edge=(4, 5), k=3))
    result = evaluate(graph, metrics=list(options), measure_options=options, trials=4, seed=17)
    for trial in result['cases'][0]['trials']:
        seed = trial['seed']
        assert trial['scores']['vertex_score'] == nx.betweenness_centrality(graph, k=3, seed=seed)[3]
        # Each sampled source sends one path to each node on the opposite side.
        pivots = Random(seed).sample(list(graph), 3)
        crossings = sum(7 if v < 5 else 5 for v in pivots)
        assert math.isclose(trial['scores']['edge_score'], crossings / (3 * 11))
        assert trial['scores']['betweenness'] == trial['scores']['vertex_score']
        assert trial['scores']['edge_betweenness'] == trial['scores']['edge_score']
    assert result == evaluate(graph, metrics=list(options), measure_options=options, trials=4,
                              seed=17, n_jobs=2)


def test_oversized_exact_budget_is_infeasible():
    plan = optimize(nx.path_graph(3), 'remove_edge', 2**64, 'diameter', 'minimize',
                    method='joint', spend='exact')
    assert plan['stop_reason'] == 'infeasible'
    assert not plan['actions'] and not plan['metadata']['optimal']


def test_centrality_sample_counts():
    graph = nx.path_graph(5)
    options = dict(vertex_score=dict(kind='betweenness', node=2, k=1))
    rejected(evaluate, graph, metrics='vertex_score', measure_options=options)
    options['vertex_score']['k'] = 6
    options['edge_score'] = dict(kind='betweenness', edge=(1, 2), k=6)
    result = evaluate(graph, metrics=list(options), measure_options=options)
    assert result['scores']['vertex_score'] == nx.betweenness_centrality(graph)[2]
    assert result['scores']['edge_score'] == nx.edge_betweenness_centrality(graph)[1, 2]


def test_scenario_weight_scale():
    graph = nx.path_graph(5)
    for scale in [1., 1e308, 1e-320]:
        cases = [dict(weight=scale), dict(weight=scale, remove_nodes=[2])]
        result = evaluate(graph, scenarios=cases, aggregate='mean', metrics=['largest_connected_component', 'smallest'],
                          reducers={'smallest': lambda history: min(s['edges'] for s in history)})
        assert result['scores'] == {'largest_connected_component': 3.5, 'smallest': 3.}


def main():
    test_exact_and_sampled_study_objectives()
    test_scenario_weight_scale()
    test_oversized_exact_budget_is_infeasible()
    test_centrality_sample_counts()
    test_sampled_centralities_follow_trial_seeds()
    test_scaling_domain()
    test_complete_loss()
    test_betweenness_samples()
    test_invalid_simulation_options()
    test_live_influence_link_validation()
    test_protected_score_names()
    test_zero_budget_policy()
    test_priority_permutation()


if __name__ == '__main__':
    main()
