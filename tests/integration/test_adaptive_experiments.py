"""Keep standalone simulations, decisions and timeline transitions consistent."""

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.attacks import Attack, get_edge_rb, get_edge_rd, run_attack_method
from graph_tiger.cascading import Cascading
from graph_tiger.diffusion import Diffusion
from graph_tiger.influence import Influence


def test_decision_enables_policy():
    for g in nx.graph_atlas_g():
        if not 3 <= len(g) <= 5 or not nx.is_connected(g):
            continue
        for graph in (g, g.to_directed()):
            missing = list(nx.non_edges(graph))
            pairs = graph.size() + len(missing)
            # The later policy removes every edge or fills every missing edge.
            for action, event, score in [
                    ('add_edge', tiger.attack('random_edge', graph.size() + 1), 0),
                    ('remove_edge', tiger.defend('add_edge_random', len(missing) + 1), pairs)]:
                if action == 'add_edge' and not missing:
                    continue
                timeline = [tiger.decision(), event]
                for method in ('joint', 'ranked', 'greedy'):
                    plan = tiger.optimize(graph, action, 1, minimize='reachable_pairs', method=method,
                                          spend='exact', timeline=timeline, seed=17)
                    assert plan['before'] is None and plan['feasible'] and plan['after'] == score
                    assert tiger.evaluate(graph, plan).scores == {'reachable_pairs': score}

    graph = nx.path_graph(4)
    for event in (tiger.attack('random_edge', 4), tiger.defend('add_edge_random', 4)):
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, timeline=[tiger.decision(), event])
        with np.testing.assert_raises(ValueError):
            tiger.optimize(graph, 'add_edge', 1, maximize='reachable_pairs', timeline=[event, tiger.decision()])
    with np.testing.assert_raises(ValueError):
        tiger.optimize(graph, 'add_edge', 1, maximize='reachable_pairs',
                       timeline=[tiger.decision(), tiger.attack('unknown')])
    for method, feasible in [('joint', False), ('greedy', None)]:
        plan = tiger.optimize(graph, 'remove_edge', 1, maximize='reachable_pairs', method=method,
                              timeline=[tiger.decision(), tiger.attack('random_edge', 4)])
        assert plan['feasible'] is feasible and plan['after'] is None


def test_protected_rankings():
    for graph in nx.graph_atlas_g():
        if not 3 <= len(graph) <= 6 or not nx.is_connected(graph):
            continue
        for method, scores in [('degree', dict(graph.degree)), ('betweenness', nx.betweenness_centrality(graph))]:
            # A blocked first attempt leaves all scores unchanged.
            first, second = sorted(graph, key=lambda v: -round(scores[v], 7))[:2]
            plan = {'actions': [{'protected_nodes': [first]}]}
            events = [tiger.decision(), tiger.attack(method, 2, recalculate=True)]
            result = tiger.evaluate(graph, plan, timeline=events, metrics='reachable_pairs', trace=True)
            assert result.history()[-1]['failed'] == [second]
            remaining = graph.copy()
            remaining.remove_node(second)
            pairs = sum(len(c) * (len(c) - 1) // 2 for c in nx.connected_components(remaining))
            assert result.scores == {'reachable_pairs': pairs}


def test_blocked_attempts():
    graph = nx.path_graph(5)
    for attack in ('degree', 'betweenness'):
        options = dict(attack=attack, attack_budget=2, defense=attack, defense_budget=1,
                       recalculate=True, metric='reachable_pairs', trials=1)
        expected = [10, 10, 2 if attack == 'degree' else 3]
        assert tiger.simulate(graph, 'attack', **options).history() == expected
        assert Attack(graph, **options).run_simulation() == expected
    result = tiger.simulate(graph, 'defense', attack='rd_node', defense='degree', attack_budget=2,
                            defense_budget=1, metric='reachable_pairs', trials=1, steps=2)
    assert result.history() == [2, 2, 2]
    events = [tiger.decision(), tiger.attack('degree', 2, recalculate=True)]
    plan = tiger.optimize(graph, 'protect_node', 1, maximize='reachable_pairs', timeline=events,
                          candidates=[1], method='joint', spend='exact')
    assert plan['after'] == tiger.evaluate(graph, plan).scores['reachable_pairs'] == 2
    for recalculate, failed in [(False, [2, 3]), (True, [2, 0])]:
        events = [tiger.defend('degree'), tiger.attack('degree', 2, recalculate=recalculate, budget_rule='successes')]
        record = tiger.evaluate(graph, timeline=events, trace=True).history()[-1]
        assert record['failed'] == failed and record['blocked'] == [1]

    cycle = nx.cycle_graph(4)
    for graph in (graph, graph.to_directed(), cycle, cycle.to_directed()):
        nx.set_edge_attributes(graph, 2, 'qty')
        fields = dict(strength='qty', distance='qty')
        for method, alias in [('weighted_edge_degree_product', 'rd_edge'), ('edge_betweenness', 'rb_edge')]:
            first, second = run_attack_method(graph, method, k=2, edge_fields=fields)
            if len(graph) == 4:
                # All four sides tie. Losing the first link makes the opposite side the next target.
                assert (first, second) == ((0, 1), (0, 3))
                rank = get_edge_rd if alias == 'rd_edge' else get_edge_rb
                assert set(rank(graph, k=2, edge_fields=fields)[1]) == {2, 3}
            protected = first if graph.is_directed() else first[::-1]
            plan = {'actions': [{'protected_edges': [protected]}]}
            for name in (method, alias):
                for rule, budget in [('attempts', 2), ('successes', 1)]:
                    event = tiger.attack(name, budget, recalculate=name == method, budget_rule=rule)
                    result = tiger.evaluate(graph, plan, timeline=[tiger.decision(), event], edge_fields=fields,
                                            metrics='reachable_pairs', trace=True)
                    assert result.history()[-1]['failed'] == [second]


def test_empty_population():
    for graph in (nx.Graph(), nx.DiGraph()):
        for model, options, output in [('SIS', {}, 'infected'), ('SIR', {}, 'recovered'),
                                       ('independent_cascade', {}, 'active'),
                                       ('linear_threshold', dict(threshold=1), 'active'),
                                       ('competitive_cascade', dict(message_seeds={1: []}), 'active')]:
            for normalized, value in [(False, 0), (True, None)]:
                metric = output + ('_fraction' if normalized else '_count')
                events = [tiger.start(model, **options), tiger.advance(2)]
                assert tiger.evaluate(graph, timeline=events, metrics=metric).scores == {metric: value}
                for trials in (1, 3):
                    result = tiger.simulate(graph, model, steps=2, trials=trials, normalized=normalized, **options)
                    assert result.history() == [value] * 3 and result.scores == {metric: value}
                    if normalized:
                        assert 'standard_error' not in result


def test_conditional_options():
    graph = nx.path_graph(4)
    for cls, model, options, key in [
            (Diffusion, 'SIS', dict(method='typo'), 'method'),
            (Diffusion, 'SIR', dict(k=True), 'k'),
            (Cascading, 'local_load_sharing', dict(allocation='greedy', beta=3), 'beta'),
            (Influence, 'competitive_cascade', dict(message_seeds={1: [0]}, priority=[1]), 'priority')]:
        for call in (lambda: cls(graph, model, **options), lambda: tiger.simulate(graph, model, **options),
                     lambda: tiger.evaluate(graph, timeline=[tiger.start(model, **options)]),
                     lambda: tiger.optimize(graph, 'add_edge', 1, maximize='process',
                                            timeline=[tiger.decision(), tiger.start(model, **options)])):
            with np.testing.assert_raises_regex(ValueError, key):
                call()
    for model in ('attack', 'defense', 'local_load_sharing'):
        for key in ('attack', 'defense'):
            budget = key + '_budget'
            with np.testing.assert_raises_regex(ValueError, budget):
                tiger.simulate(graph, model, **{key: None, budget: 1})
            tiger.simulate(graph, model, trials=1, **{key: None, budget: 0})
    for width in (2, -2):
        with np.testing.assert_raises_regex(ValueError, 'beam_width'):
            tiger.optimize(graph, 'add_edge', 1, maximize='reachable_pairs', beam_width=width)
    with np.testing.assert_raises_regex(ValueError, 'defense_budget'):
        Attack(graph, 1, 2, 'degree', None, 1)
    assert Attack(graph, attack=None, steps=2, runs=1).run_simulation() == [4, 4, 4]


def test_timeline_identifiers():
    for graph in (nx.path_graph(4), nx.path_graph(4).to_directed()):
        for change in [{'set_nodes': [(7, {'x': 1})]}, {'set_edges': [(0, 7, {'x': 1})]},
                       {'degrade_nodes': [(7, .5)]}, {'degrade': [(7, 0, .5)]},
                       {'set_edges': [(0, 0, {'x': 1})]}, {'degrade': [(1, 1, .5)]}]:
            events = [tiger.decision(), tiger.start('local_load_sharing'), change]
            with np.testing.assert_raises_regex(ValueError, 'unknown node|invalid edge'):
                tiger.evaluate(graph, timeline=events)
            with np.testing.assert_raises_regex(ValueError, 'unknown node|invalid edge'):
                tiger.optimize(graph, 'add_edge', 1, maximize='reachable_pairs', timeline=events)
        events = [tiger.start('local_load_sharing'), {'remove_nodes': [0]}, {'degrade_nodes': [(0, .5)]},
                  {'degrade': [(0, 1, .5)]}, {'set_nodes': [(0, {'x': 1})]}, {'set_edges': [(0, 1, {'x': 1})]}]
        assert tiger.evaluate(graph, timeline=events, metrics='component_count').scores == {'component_count': 1}


def test_model_discovery():
    standalone = tiger.get_simulations(details=True)
    timeline = tiger.get_simulations(details=True, timeline=True)
    for model in ('attack', 'defense', 'motter_lai', 'local_load_sharing', 'legacy_redistribution', 'crucitti'):
        keys = {'attack', 'defense', 'attack_budget', 'defense_budget', 'attack_samples', 'recalculate', 'metric'}
        assert keys.issubset(standalone[model]['parameters'])
        if model in timeline:
            assert keys.isdisjoint(timeline[model]['parameters'])
    assert standalone['attack']['aliases']['steps'] == 'attack_budget'
    assert standalone['defense']['aliases']['k_d'] == 'defense_budget'
    for model in ('SIS', 'SIR'):
        for details in (standalone, timeline):
            assert {'infected', 'transmission', 'recovery', 'initial_fraction'} <= set(details[model]['parameters'])
            assert details[model]['aliases'] == dict(b='transmission', c='initial_fraction', d='recovery')
        assert {'diffusion', 'method', 'k'} <= set(standalone[model]['parameters'])
        assert {'diffusion', 'method', 'k'}.isdisjoint(timeline[model]['parameters'])


def main():
    test_decision_enables_policy()
    test_protected_rankings()
    test_blocked_attempts()
    test_empty_population()
    test_conditional_options()
    test_timeline_identifiers()
    test_model_discovery()


if __name__ == '__main__':
    main()
