"""Compare intervention decisions across entry points, representations and trace modes."""

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.defenses import run_defense_method


def test_scenario_weight_precision():
    graph = nx.path_graph(4)
    demand = {'delivered': dict(trips=[(0, 3, 100000)])}
    for dtype in (int, float, np.float16, np.float32, np.float64):
        cases = [dict(weight=dtype(1), remove_nodes=[1]), dict(weight=dtype(3), remove_nodes=[2])]
        for method in ('greedy', 'ranked', 'joint'):
            with np.errstate(over='raise'):
                plan = tiger.optimize(graph, 'add_edge', 1, maximize=demand, method=method,
                                      candidates=[(0, 2), (1, 3)], scenarios=cases, seed=5,
                                      edge_attributes=lambda u, v: {'capacity': 100000 if u == 0 else 20000})
                assert plan['actions'][0]['added'] == [(0, 2)]
                assert plan['after'] == tiger.evaluate(graph, plan).scores['delivered'] == 25000
                assert plan['metadata']['skipped'] == 0
        result = tiger.evaluate(graph, metrics=lambda g: np.float32(10 if 1 in g else 2), scenarios=cases)
        assert result.scores['<lambda>'] == 8


def test_preferential_replacements():
    methods = ('rewire_edge_preferential', 'rewire_edge_preferential_random')
    # Every incomplete connected simple graph has a nonadjacent pair with neighbors.
    for graph in nx.graph_atlas_g():
        if not 3 <= len(graph) <= 6 or not nx.is_connected(graph) or graph.size() == len(graph) * (len(graph) - 1) // 2:
            continue
        for method in methods:
            for seed in range(12):
                move = run_defense_method(graph, method, 1, seed=seed)
                assert graph.has_edge(*move['removed'][0])
                assert not graph.has_edge(*move['added'][0])
                assert len(set(move['removed'][0]) & set(move['added'][0])) == 1

    for graph in (nx.complete_graph(4), nx.complete_graph(4).to_directed()):
        graph.remove_edge(2, 3)
        for method in methods:
            for seed in range(40):
                events = [tiger.decision(), tiger.defend(method)]
                plan = tiger.optimize(graph, 'protect_edge', 1, candidates=[(0, 2)], method='joint', spend='exact',
                                      maximize='reachable_pairs', seed=seed, timeline=events)
                assert plan['feasible']
                replay = tiger.evaluate(graph, plan, trace='graph')
                assert replay.scores['reachable_pairs'] == plan['after']
                assert replay.graph().has_edge(0, 2) and replay.graph().has_edge(2, 3)
            key = tuple if graph.is_directed() else frozenset
            with np.testing.assert_raises(ValueError):
                run_defense_method(graph, method, 1, excluded={key((2, 3))})


def test_late_candidates():
    for graph in (nx.path_graph(5), nx.path_graph(5, create_using=nx.DiGraph)):
        for action, key, edge, prior in [
                ('protect_edge', 'protected_edges', (0, 4), dict(added=[(0, 4)])),
                ('remove_edge', 'removed', (0, 4), dict(added=[(0, 4)])),
                ('add_edge', 'added', (0, 1), dict(removed=[(0, 1)]))]:
            events = [dict(actions=[prior]), tiger.decision()]
            if action == 'protect_edge':
                events.append(dict(remove_edges=[(0, 4), (1, 2)]))
            moves = [{key: [edge]}]
            expected = tiger.evaluate(graph, dict(actions=moves), timeline=events, metrics='reachable_pairs')
            for method in ('joint', 'ranked', 'greedy'):
                settings = dict(timeline=events, spend='exact', method=method, maximize='reachable_pairs')
                portfolio = tiger.optimize(graph, 'portfolio', 1, candidates=moves, **settings)
                plan = tiger.optimize(graph, action, 1, candidates=[edge], **settings)
                assert plan['after'] == portfolio['after'] == expected.scores['reachable_pairs']
                assert tiger.evaluate(graph, plan).scores == expected.scores
            with np.testing.assert_raises(ValueError):
                tiger.optimize(graph, action, 1, candidates=[edge], maximize='reachable_pairs')
        cases = [dict(timeline=events), dict(timeline=[tiger.decision()])]
        plan = tiger.optimize(graph, 'add_edge', 1, candidates=[(0, 1)], maximize='reachable_pairs',
                              method='joint', spend='exact', scenarios=cases)
        assert plan['feasible'] is False


def test_decision_costs():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 1, 'price')
    cases = [dict(timeline=[dict(actions=[dict(added=[(0, 3)], attributes=[{'price': price}])]),
                            tiger.decision()]) for price in (3, 4)]
    for action in ('protect_edge', 'remove_edge'):
        for method in ('greedy', 'ranked', 'joint'):
            options = dict(candidates=[(0, 3)], edge_fields={'cost': 'price'}, budget_unit='cost', seed=4,
                           spend='exact', method=method, trials=2, maximize='reachable_pairs')
            plan = tiger.optimize(graph, action, 3, scenarios=cases[:1], **options)
            assert plan['spent'] == 3 and plan['after'] == tiger.evaluate(graph, plan).scores['reachable_pairs']
            with np.testing.assert_raises_regex(ValueError, 'costs vary'):
                tiger.optimize(graph, action, 3, scenarios=cases, **options)
            plan = tiger.optimize(graph, action, 3, scenarios=cases[:1] + [{}], **options)
            assert not plan['feasible']


def test_prior_protection():
    graph = nx.path_graph(5)
    for action, key, first, second, prior in [
            ('protect_node', 'protected_nodes', 1, 2, tiger.defend('degree')),
            ('protect_edge', 'protected_edges', (0, 1), (1, 2), dict(actions=[dict(protected_edges=[(1, 0)])]))]:
        events = [prior, tiger.decision()]
        for method in ('joint', 'greedy', 'ranked'):
            options = dict(maximize='reachable_pairs', timeline=events, method=method, spend='exact')
            plan = tiger.optimize(graph, action, 1, candidates=[first, second], **options)
            assert plan['actions'][0][key] == [second] and plan['spent'] == 1
            assert tiger.evaluate(graph, plan).scores['reachable_pairs'] == 10
            plan = tiger.optimize(graph, action, 1, candidates=[first], **options)
            assert plan['feasible'] is (False if method == 'joint' else None)
        with np.testing.assert_raises_regex(ValueError, 'protected'):
            tiger.evaluate(graph, dict(actions=[{key: [first]}]), timeline=events)

    graph = graph.to_directed()
    events = [dict(actions=[dict(protected_edges=[(1, 0)])]), tiger.decision()]
    plan = tiger.optimize(graph, 'protect_edge', 1, candidates=[(0, 1), (1, 0)], method='joint',
                          spend='exact', maximize='reachable_pairs', timeline=events)
    assert plan['actions'][0]['protected_edges'] == [(0, 1)]


def test_action_validation():
    graph = nx.path_graph(5)
    for move in [dict(protected_nodes=[1, 1]), dict(monitors=[1, 1]), dict(blocked_nodes=[1, 1]),
                 dict(repaired_nodes=[1, 1]), dict(relays=[5, 5]), dict(repaired=[(0, 1), (1, 0)]),
                 dict(removed_nodes=[1, 1]), dict(blocked_edges=[(0, 1), (1, 0)]),
                 dict(added=[(0, 2), (2, 0)]), dict(removed=[(0, 1), (1, 0)]), dict(protected_edges=[(0, 1), (1, 0)])]:
        for method in ('joint', 'greedy', 'ranked'):
            for budget in (0, 1):
                with np.testing.assert_raises_regex(ValueError, 'repeat|distinct|duplicate'):
                    tiger.optimize(graph, 'portfolio', budget, maximize='reachable_pairs', candidates=[move],
                                   method=method)
        for events in [[dict(actions=[move])], [dict(observe=len), dict(policy=lambda n: [move], budget=1)]]:
            with np.testing.assert_raises_regex(ValueError, 'repeat|distinct|duplicate'):
                tiger.evaluate(graph, timeline=events)
    for extra in [dict(cost=99), dict(protected_nodes=[1]), dict(atributes=[dict(x=2)])]:
        move = dict(removed=[(0, 1)], added=[(0, 4)], **extra)
        with np.testing.assert_raises_regex(ValueError, 'rewir|replacement'):
            tiger.optimize(graph, 'rewire_edge', 1, mode='replacement', candidates=[move], maximize='reachable_pairs')
    moves = [dict(protected_edges=[(0, 1), (1, 0)])]
    assert tiger.evaluate(graph.to_directed(), dict(actions=moves)).scores
    nx.set_edge_attributes(graph, 2, 'capacity')
    moves = [dict(capacity=[(0, 1, 1), (0, 1, 3)])]
    assert tiger.evaluate(graph, dict(actions=moves), trace='graph').graph()[0][1]['capacity'] == 6


def test_attack_accounting():
    graph = nx.path_graph(5)
    for key, method, assets, size in [('protected_nodes', 'degree', [1, 3], 5),
                                      ('protected_edges', 'random_edge', [(1, 0), (2, 3)], 4)]:
        for rule, budget in [('attempts', size), ('successes', size), ('attempts', 0), ('successes', 1)]:
            event = tiger.attack(method, budget, budget_rule=rule)
            result = tiger.evaluate(graph, dict(actions=[{key: assets}]), timeline=[tiger.decision(), event],
                                    seed=7, trace=True)
            frame = result.history()[-1]
            assert frame['requested_budget'] == budget
            assert frame['applied_budget'] == len(frame['failed']) == min(size - 2, budget)
            assert frame['attempts'] == len(frame['blocked']) + frame['applied_budget']
            assert frame['attempts'] <= size
            if budget == size:
                assert len(frame['blocked']) == 2


def test_process_traces():
    import matplotlib.pyplot as plt

    graph = nx.path_graph(5)
    for model in ('motter_lai', 'local_load_sharing', 'crucitti', 'SIS'):
        events = [tiger.start(model), dict(remove_nodes=[2]), tiger.advance(1)]
        expected = tiger.evaluate(graph, timeline=events, metrics='process', seed=7, trace='metrics')
        name, = expected.scores
        values = [frame['scores'][name] for frame in expected.history()]
        if model in ('motter_lai', 'local_load_sharing'):
            assert values[:2] == [5, 2]
        for mode in (True, 'graph', 'metrics', 'both'):
            calls = []

            def size(g):
                calls.append(len(g))
                return len(g)

            report = tiger.evaluate(graph, timeline=events, metrics=['process', size], seed=7, trace=mode)
            assert report.scores[name] == expected.scores[name]
            assert len(calls) == (3 if mode in ('metrics', 'both') else 1)
            for frame in report.history():
                assert ('graph' in frame) == (mode in ('graph', 'both'))
                assert ('size' in frame.get('scores', {})) == (mode in ('metrics', 'both'))
            ax = report.plot('process')
            assert list(ax.lines[0].get_ydata()) == values
            plt.close(ax.figure)

    events = [tiger.decision(), tiger.start('motter_lai'), tiger.advance(2)]
    plan = tiger.optimize(graph, 'protect_node', 1, maximize='process', timeline=events, seed=4)
    for jobs in (1, 2):
        report = tiger.evaluate(graph, plan, trace='both', trials=2, n_jobs=jobs)
        for trial in (0, 1):
            for step, frame in enumerate(report.history(trial=trial)):
                current = report.graph(step=step, trial=trial)
                largest = max(map(len, nx.connected_components(current)))
                if step == 0:
                    assert 'largest_connected_component' not in frame['scores']
                else:
                    assert frame['scores']['largest_connected_component'] == largest


def test_measure_parameters():
    graph = nx.path_graph(4)
    for network in (graph, graph.to_directed()):
        measures = tiger.get_measures(network, details=True)
        for label, info in measures.items():
            assert set(info['required']) <= set(info['parameters']), label
        assert {'alpha', 'personalization', 'node'} <= set(measures['pagerank']['parameters'])
        assert 'kind' not in measures['pagerank']['parameters']
        assert 'alpha' not in measures['weighted_degree']['parameters']
        assert ('direction' in measures['pagerank']['parameters']) == network.is_directed()
        assert ('root' in measures['number_spanning_trees']['parameters']) == network.is_directed()
    measures = tiger.get_measures(graph, details=True)
    assert {'k', 'source', 'target', 'normalized'} <= set(measures['effective_resistance']['parameters'])
    assert 'weight_bound' not in measures['effective_resistance']['parameters']


def test_discovered_options():
    # Exercise each advertised parameter separately, including any companion inputs.
    network = nx.cycle_graph(6)
    network.add_edge(0, 2)
    for graph in (network, network.to_directed()):
        nx.set_edge_attributes(graph, 3, 'weight')
        nx.set_node_attributes(graph, 4, 'limit')
        fields = dict.fromkeys(('distance', 'strength', 'capacity', 'conductance'), 'weight')
        vector = dict.fromkeys(graph, 1)
        values = dict(node=0, edge=(0, 1), k=3, hops=3, failures=1, pairs=[(0, 1)], group=[0, 1],
                      communities=[{0, 1}, {2, 3, 4, 5}], trips=[(0, 2, 2)], reference=graph.copy(),
                      root=0, source=0, target=2, weight_bound=3, alpha=.01, beta=1, block_size=3,
                      blocked_nodes=[4], blocked_edges=[(0, 5)], dangling=vector, distance_block_size=3,
                      endpoints=True, ideal_efficiency=1, laplacian='normalized', limit=12, log=True,
                      max_iter=1000, n_jobs=1, node_capacity='limit', normalized=True, nstart=vector,
                      personalization=vector, q=3, relative=True, routes=[[[0, 1, 2]]], shared_capacity=True,
                      sources=[0, 1, 2], stretch=1.2, sum_one=True, tol=1e-5, weight_unit=3,
                      direction='out', connectivity_kind='strong', approximation='spectral', probes=30,
                      diagnostics=True, confidence=.95, rtol=.1, lanczos_steps=4)
        for name, info in tiger.get_measures(graph, details=True, edge_fields=fields).items():
            for key in info['parameters']:
                options = {k: values[k] for k in info['required'] + (key,)}
                if key in ('ideal_efficiency', 'weight_unit', 'weight_bound') and name != 'relative_conductance':
                    options['normalized'] = True
                if options.get('normalized'):
                    for bound in ('weight_bound', 'ideal_efficiency'):
                        if bound in info['parameters']:
                            options[bound] = values[bound]
                    if name == 'number_spanning_trees':
                        options.update(log=True, weight_unit=3)
                if key == 'approximation':
                    options['k'] = 3
                if key in ('confidence', 'lanczos_steps'):
                    options['probes'] = 30
                if name == 'number_spanning_trees' and key in ('probes', 'lanczos_steps'):
                    options['log'] = True
                if name == 'effective_resistance' and key in ('source', 'target'):
                    options.update(source=0, target=2)
                score = tiger.measure(graph, name, edge_fields=fields, seed=5, **options)
                assert score is not None, (name, key)


def main():
    test_scenario_weight_precision()
    test_preferential_replacements()
    test_late_candidates()
    test_decision_costs()
    test_prior_protection()
    test_action_validation()
    test_attack_accounting()
    test_process_traces()
    test_measure_parameters()
    test_discovered_options()


if __name__ == '__main__':
    main()
