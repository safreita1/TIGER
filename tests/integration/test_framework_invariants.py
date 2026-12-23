"""Cross-check decisions, sampling, reporting and discovery across the public interfaces."""

from itertools import combinations, permutations

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.attacks import Attack
from graph_tiger.defenses import Defense


def test_decision_candidates():
    # Enumerate every single edit before a decision on all four-node graphs and three-node digraphs.
    def pairs(graph):
        count = sum(len(nx.descendants(graph, v)) for v in graph)
        return count if graph.is_directed() else count // 2

    for directed, n in [(False, 4), (True, 3)]:
        edges = list((permutations if directed else combinations)(range(n), 2))
        for bits in range(1 << len(edges)):
            graph = nx.DiGraph() if directed else nx.Graph()
            graph.add_nodes_from(range(n))
            graph.add_edges_from(e for i, e in enumerate(edges) if bits & (1 << i))
            for edge in edges:
                current = graph.copy()
                exists = current.has_edge(*edge)
                (current.remove_edge if exists else current.add_edge)(*edge)
                prior = {'removed' if exists else 'added': [edge]}
                for action in ['add_edge'] if exists else ['protect_edge', 'remove_edge']:
                    events = [dict(actions=[prior]), tiger.decision()]
                    if action == 'protect_edge':
                        events.append(dict(remove_edges=[edge]))
                    candidates = [e for e in edges if current.has_edge(*e) == (action != 'add_edge')]
                    values = []
                    for candidate in candidates:
                        final = current.copy()
                        if action == 'add_edge':
                            final.add_edge(*candidate)
                        elif action == 'remove_edge':
                            final.remove_edge(*candidate)
                        elif candidate != edge:
                            final.remove_edge(*edge)
                        values.append(pairs(final))
                    direction = 'minimize' if action == 'remove_edge' else 'maximize'
                    expected = (min if direction == 'minimize' else max)(values)
                    for pool in (None, candidates):
                        plan = tiger.optimize(graph, action, 1, 'reachable_pairs', direction, method='joint',
                                              spend='exact', candidates=pool, timeline=events, seed=4)
                        assert plan['feasible'] and plan['after'] == expected, (action, edge, bits)


def test_decision_relays_and_prices():
    for graph in (nx.path_graph(3), nx.path_graph(3).to_directed()):
        nx.set_edge_attributes(graph, 1, 'price')
        edge = (2, 'relay')
        prior = dict(relays=['relay'], added=[edge], attributes=[dict(price=2)])
        for method in ('greedy', 'ranked', 'joint'):
            for action, target, outage in [('protect_edge', edge, dict(remove_edges=[edge])),
                                            ('protect_node', 'relay', dict(remove_nodes=['relay']))]:
                events = [dict(actions=[prior]), tiger.decision(), outage]
                priced = action == 'protect_edge'
                options = dict(budget_unit='cost' if priced else 'replacements', edge_fields={'cost': 'price'},
                               spend='exact', method=method, maximize='reachable_pairs', trials=2, seed=4)
                for pool in (None, [target]):
                    plan = tiger.optimize(graph, action, 2 if priced else 1, candidates=pool, timeline=events, **options)
                    # The directed path starts with six ordered pairs and gains three routes to the relay.
                    assert plan['after'] == (9 if graph.is_directed() else 6)
                    assert tiger.evaluate(graph, plan).scores['reachable_pairs'] == plan['after']
        assert 'relay' not in graph


def test_decision_rewiring():
    graph = nx.empty_graph(4)
    edges = [(0, 1), (2, 3)]
    events = [dict(actions=[dict(added=edges)]), tiger.decision()]
    for mode in ('replacement', 'fixed_endpoint', 'degree_preserving'):
        swap = mode == 'degree_preserving'
        move = dict(removed=edges if swap else edges[:1], added=[(0, 2), (1, 3)] if swap else [(0, 2)])
        for method in ('greedy', 'ranked', 'joint'):
            for pool in (None, [move]):
                plan = tiger.optimize(graph, 'rewire_edge', 1, maximize='reachable_pairs', method=method,
                                      mode=mode, timeline=events, candidates=pool, spend='exact',
                                      budget_unit='swaps' if swap else 'replacements')
                assert plan['feasible'] and plan['after'] == (2 if swap else 3)
                assert tiger.evaluate(graph, plan).scores['reachable_pairs'] == plan['after']


def test_matched_decisions():
    graph = nx.path_graph(4)
    # A fixed plan cannot protect a different new link in each scenario.
    cases = [dict(timeline=[dict(actions=[dict(added=[edge])]), tiger.decision(),
                            dict(remove_edges=[edge, (1, 2)])]) for edge in [(0, 2), (1, 3)]]
    for order in (cases, cases[::-1]):
        for method in ('greedy', 'joint', 'ranked'):
            plan = tiger.optimize(graph, 'protect_edge', 1, maximize='reachable_pairs', method=method,
                                  scenarios=order, spend='exact', seed=7)
            assert plan['actions'][0]['protected_edges'] == [(1, 2)]
            assert plan['after'] == 6
    events = [dict(actions=[dict(added=[(0, 3)])]), tiger.decision()]
    plan = tiger.optimize(graph, 'remove_edge', 2, minimize='reachable_pairs', method='greedy',
                          candidates=[(0, 3), (1, 2)], timeline=events, spend='exact')
    assert plan['after'] == 2


def test_generator_scalars():
    for key, params in [('ER', dict(n=20, p=.5)), ('WS', dict(n=20, m=4, p=.5)), ('BA', dict(n=20, m=2)),
                        ('CSF', dict(n=20, m=3, p=.5)), ('GNM', dict(n=20, m=120)), ('RR', dict(n=20, d=14)),
                        ('RGG', dict(n=20, radius=.25, dim=2)), ('ENT', dict(n=20, peers=2, servers=.25)),
                        ('SWAP', dict(graph=nx.cycle_graph(8), swaps=2, max_tries=50))]:
        def scalar(v):
            return np.uint8(v) if isinstance(v, int) else np.float16(v) if isinstance(v, float) else v

        for seed in (1, 16, 9730):
            expected = tiger.load_graph(key, seed=seed, **params)
            with np.errstate(over='raise'):
                actual = tiger.load_graph(key, seed=seed, **{k: scalar(v) for k, v in params.items()})
            assert list(actual.edges) == list(expected.edges), key
    for key in ('SBM', 'DCSBM'):
        options = dict(theta=np.ones(300)) if key == 'DCSBM' else {}
        with np.errstate(over='raise'):
            graph = tiger.load_graph(key, sizes=np.array([150, 150], dtype=np.uint8),
                                     p=np.zeros((2, 2)), seed=1, **options)
        assert len(graph) == 300 and graph.size() == 0
        options = dict(theta=[1] * 10) if key == 'DCSBM' else {}
        graph = tiger.load_graph(key, sizes=[10], p=[[np.float16(1)]], seed=9730, **options)
        assert graph.size() == 45
    with np.errstate(over='raise'):
        for dtype in (np.uint8, np.float16):
            graph = tiger.load_graph('CL', weights=[dtype(16)] * 20, seed=2)
            assert list(graph.edges) == list(tiger.load_graph('CL', weights=[16] * 20, seed=2).edges)


def test_failure_scalars():
    graph = nx.path_graph(5)
    for dtype in (float, np.float16, np.float32):
        for asset in ('node', 'edge', 'both'):
            expected = tiger.sample_failures(graph, asset=asset, probability=1, seed=9730)
            actual = tiger.sample_failures(graph, asset=asset, probability=dtype(1), seed=9730)
            assert actual == expected
        regimes = [(dtype(1), 0)] + [(dtype(1 / 4096), 1)] * 512
        reference = [(float(w), p) for w, p in regimes]
        assert tiger.sample_failures(graph, regimes=regimes, seed=19, trials=100) == tiger.sample_failures(
            graph, regimes=reference, seed=19, trials=100)
    for options in [dict(count=1, weights=[np.bool_(True)] * 5), dict(regimes=[(np.bool_(True), 1)])]:
        with np.testing.assert_raises(ValueError):
            tiger.sample_failures(graph, **options)


def test_epidemic_scalars():
    for size in (2049, 2051):
        graph = nx.empty_graph(size)
        for model in ('SIS', 'SIR'):
            for dtype in (float, np.float16, np.float32):
                options = dict(initial_fraction=dtype(1), recovery=dtype(1), seed=9, trials=2, steps=1)
                result = tiger.simulate(graph, model, **options)
                assert result.history() == ([size, 0] if model == 'SIS' else [0, size])


def test_threshold_boundaries():
    # A value just outside the boundary must stay outside when the threshold has low precision.
    graph = nx.path_graph(2)
    graph[0][1]['w'] = .99998
    for dtype in (float, np.float16, np.float32):
        cases = tiger.sample_failures(graph, positions={0: (1.0001, 0), 1: (2, 0)}, centers=[(0, 0)],
                                      radius=dtype(1), seed=12)
        assert cases == [dict(remove_nodes=[])]
        options = dict(seeds=[0], threshold={1: dtype(1), 0: dtype(1)})
        fields = dict(strength='w')
        standalone = tiger.simulate(graph, 'linear_threshold', steps=1, trials=1, edge_fields=fields, **options)
        events = [tiger.start('linear_threshold', **options), tiger.advance(1)]
        report = tiger.evaluate(graph, timeline=events, metrics='process', edge_fields=fields)
        assert report.scores == standalone.scores == {'active_count': 1}

        model = tiger.start('local_load_sharing', initial_load={0: .0001, 1: 1.}, capacities={0: 1., 1: 1.},
                            overload_tolerance=dtype(0))
        events = [model, dict(remove_nodes=[0]), tiger.advance(1)]
        assert tiger.evaluate(graph, timeline=events, metrics='process').scores['largest_connected_component'] == 0


def test_persistent_actions():
    graph = nx.path_graph(4)
    for key in ('monitors', 'blocked_nodes', 'blocked_edges', 'protected_nodes', 'protected_edges'):
        edge = key.endswith('edges')
        first = {key: [(0, 1) if edge else 0]}
        repeat = {key: [(1, 0) if edge else 0]}
        events = [dict(actions=[first]), tiger.decision()]
        for method in ('greedy', 'ranked', 'joint'):
            plan = tiger.optimize(graph, 'portfolio', 1, maximize='reachable_pairs', candidates=[repeat],
                                  timeline=events, spend='exact', method=method)
            assert not plan['feasible'] and plan['spent'] == 0
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, dict(actions=[repeat]), timeline=events)
        if edge:
            assert tiger.evaluate(graph.to_directed(), dict(actions=[repeat]), timeline=events).scores


def test_trace_start():
    graph = nx.path_graph(5)
    for model in ('motter_lai', 'local_load_sharing', 'SIS'):
        events = [dict(remove_edges=[(0, 1)]), dict(actions=[dict(repaired=[(0, 1)])]),
                  tiger.start(model), tiger.advance(1)]
        for mode in (True, 'graph', 'metrics', 'both'):
            options = dict(timeline=events, disconnected='raise', metrics='process', seed=2)
            result = tiger.evaluate(graph, trace=mode, **options)
            assert result.scores == tiger.evaluate(graph, **options).scores
            assert not result.history()[0].get('scores')
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, trace='metrics', timeline=events, disconnected='raise', metrics='reachable_pairs')


def test_asset_histories():
    graph = nx.path_graph(5)
    for model, options in [(Attack, dict(steps=1)), (Defense, dict(steps=0, k_a=1))]:
        sim = model(graph, attack='degree', runs=1, seed=3, **options)
        sim.run_single_sim()
        frame = sim.sim_info[max(sim.sim_info)]
        assert frame['failed'] == 1 and frame['failed_nodes'] == [1]
        assert frame['disconnected_nodes'] == [0] and frame['failed_edges'] == []
        assert frame['measure'] == 3


def test_component_ties_and_failures():
    graph = nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 3), (3, 2)])
    for cls in (Attack, Defense):
        sim = cls(graph, steps=0, runs=1, connectivity_kind='strong')
        assert sim.sim_info[0]['disconnected_nodes'] == [2, 3]
        assert sim.sim_info[0]['status'][0] == .15
    events = [dict(remove_edges=[(0, 1)]), dict(remove_nodes=[3])]
    edges, nodes = tiger.evaluate(graph, timeline=events, trace=True).history()
    assert edges['failed_edges'] == [(0, 1)] and not edges['failed_nodes']
    assert nodes['failed_nodes'] == [3] and not nodes['failed_edges']


def test_intervention_budgets():
    graph = nx.path_graph(6)
    events = [tiger.defend('degree', 2), tiger.attack('degree', 3)]
    defense, attack = tiger.evaluate(graph, timeline=events, trace=True).history()
    assert defense['requested_budget'] == defense['applied_budget'] == defense['attempts'] == 2
    assert attack['applied_budget'] == 1 and attack['blocked_count'] == 2
    settings = dict(trials=6, keep_trials=True, seed=17, defense='degree', defense_budget=2, attack_budget=3)
    for model in ('attack', 'defense'):
        options = dict(settings, attack='random_node')
        serial, parallel = [tiger.simulate(graph, model, n_jobs=n, **options) for n in (1, 2)]
        assert serial == parallel
        for i in range(6):
            trial = serial.trial(i)
            assert trial['requested_budget'] == trial['attempts'] == (3 if model == 'attack' else 2)
            assert trial['applied_budget'] + trial['blocked_count'] == trial['attempts']
            if model == 'attack':
                replay = tiger.simulate(graph, model, trial_seed=trial.seed, attack='random_node',
                                        defense='degree', defense_budget=2, attack_budget=3)
                assert replay['blocked_count'] == trial['blocked_count']
        assert serial['applied_budget'] == sum(r['applied_budget'] for r in serial['trials']) / 6


def test_discovery_parameters():
    graph = nx.path_graph(5)
    for get in (tiger.get_measures, tiger.get_attacks, tiger.get_defenses, tiger.get_generators,
                tiger.get_datasets, tiger.get_simulations):
        for info in get(details=True).values():
            assert set(info['required']) <= set(info['parameters'])
    assert 'seed' in tiger.get_generators(details=True)['SBM']['parameters']
    assert 'directed' in tiger.get_datasets(details=True)['wiki_vote']['parameters']
    assert 'directed' not in tiger.get_datasets(details=True)['karate']['parameters']
    attacks = tiger.get_attacks(graph.to_directed(), details=True)
    assert 'direction' in attacks['pagerank']['parameters']
    assert 'direction' not in attacks['random_node']['parameters']
    assert 'attack_samples' in attacks['betweenness']['parameters']
    assert 'attack_samples' not in tiger.get_defenses(graph, details=True)['betweenness']['parameters']
    nx.set_edge_attributes(graph, 1, 'w')
    for network in (graph, graph.to_directed()):
        plain = tiger.get_measures(network, details=True)
        assert all('weight_bound' not in info['parameters'] for info in plain.values())
        assert 'normalized' not in plain['average_clustering_coefficient']['parameters']
        for role in ('distance', 'strength', 'conductance'):
            measures = tiger.get_measures(network, details=True, edge_fields={role: 'w'})
            for key, info in measures.items():
                if 'weight_bound' in info['parameters']:
                    assert role in info['edge_roles']


def main():
    test_decision_candidates()
    test_decision_relays_and_prices()
    test_decision_rewiring()
    test_matched_decisions()
    test_generator_scalars()
    test_failure_scalars()
    test_epidemic_scalars()
    test_threshold_boundaries()
    test_persistent_actions()
    test_trace_start()
    test_asset_histories()
    test_component_ties_and_failures()
    test_intervention_budgets()
    test_discovery_parameters()


if __name__ == '__main__':
    main()
