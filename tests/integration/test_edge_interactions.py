"""Check which edge attributes survive interventions and reach the scoring step."""

import networkx as nx
import numpy as np

from graph_tiger.attacks import Attack
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense, add_edge_pref
from graph_tiger.diffusion import Diffusion
from graph_tiger.influence import Influence
from graph_tiger.simulations import Simulation
from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures
from graph_tiger.optimization import optimize
from graph_tiger.service import delivery


def test_failed_link_is_not_a_netgel_candidate():
    graph = nx.cycle_graph(4)
    nx.set_edge_attributes(graph, 1., 'traffic')
    nx.set_edge_attributes(graph, 0., 'p')
    offered = []

    def attributes(u, v):
        edge = tuple(sorted((u, v)))
        offered.append(edge)
        return {'traffic': {(0, 2): 4., (1, 3): 1.}[edge], 'p': 1.}

    events = [{'start': 'SIS', 'infected': [0], 'd': 0},
              {'remove_edges': [(1, 0)]}, {'defense': 'add_edge_netgel'}, {'advance': 1}]
    result = evaluate(graph, scenarios={'timeline': events}, edge_attributes=attributes,
                      metrics=['infected_count', 'reachable_pairs'], trace=True,
                      edge_fields={'strength': 'traffic', 'probability': 'p'})
    assert sorted(offered) == [(0, 2), (1, 3)]
    assert result['cases'][0]['trace'][2]['event']['selected'][0]['added'] == [(0, 2)]
    assert result['scores'] == {'infected_count': 2, 'reachable_pairs': 6}
    assert graph.has_edge(0, 1) and not graph.has_edge(0, 2)


def test_priced_outage_response():
    graph = nx.path_graph(6)
    fields = {'strength': 'traffic', 'probability': 'risk', 'cost': 'price'}
    for u, v in graph.edges:
        graph[u][v].update(traffic=int(u == 2), risk=int(u == 0), price=np.uint8(2 if u == 2 else 3))

    # Fixed counts use strength. Independent failures use probability.
    outages = sample_failures(graph, 'edge', count=1, edge_fields=fields, seed=29)
    assert outages == [{'remove_edges': [(2, 3)]}]
    assert sample_failures(graph, 'edge', edge_fields=fields, seed=29) == [{'remove_edges': [(0, 1)]}]

    for action, direction, cases, expected in [('remove_edge', 'minimize', None, 6),
                                                ('protect_edge', 'maximize', outages, 15)]:
        plan = optimize(graph, action, 2, 'reachable_pairs', direction, budget_unit='cost',
                        method='joint', scenarios=cases, edge_fields=fields)
        assert plan['spent'] == 2 and plan['after'] == expected
        result = evaluate(graph, plan, metrics='reachable_pairs', scenarios=cases)
        assert result['scores']['reachable_pairs'] == expected


def test_capacity_edits_during_redistribution():
    graph = nx.path_graph(2)
    graph[0][1].update(limit=1, traffic=0)
    events = [{'start': 'local_load_sharing', 'initial_load': {0: 5., 1: 0.},
               'capacities': {0: 6., 1: 10.}, 'beta': 1.},
              {'actions': [{'capacity': [(0, 1, 3)]}]}, {'degrade': [(0, 1, .5)]},
              {'remove_nodes': [0]}, {'advance': 1}]
    result = evaluate(graph, scenarios={'timeline': events}, metrics=['served_load', 'lost_load'],
                      edge_fields={'capacity': 'limit', 'strength': 'traffic'})
    # The only route can carry (1 + 3) / 2 of the five units.
    assert result['scores'] == {'served_load': 2., 'lost_load': 3.}
    assert graph[0][1]['limit'] == 1


def test_capacity_edits_and_repair():
    graph = nx.path_graph(2)
    nx.set_edge_attributes(graph, np.uint8(200), 'seats')
    events = [{'actions': [{'capacity': [(0, 1, np.uint8(100))]}]}, {'remove_edges': [(0, 1)]},
              {'actions': [{'repaired': [(1, 0)]}]}, {'degrade': [(0, 1, .5)]}]
    for fields in [{'capacity': 'seats'}, {}]:
        nx.set_edge_attributes(graph, np.uint8(200), 'capacity')
        result = evaluate(graph, scenarios={'timeline': events}, edge_fields=fields,
                          metrics='delivered', measure_options={'delivered': {'trips': [(0, 1, 500)]}})
        assert result['scores']['delivered'] == 150
        assert graph[0][1]['seats'] == graph[0][1]['capacity'] == 200


def test_demand_totals():
    graph = nx.path_graph(2)
    nx.set_edge_attributes(graph, 200, 'seats')
    trips = [(0, 1, np.uint8(200)), (1, 0, np.uint8(200))]
    result = delivery(graph, trips, edge_fields={'capacity': 'seats'})
    assert result['requested'] == result['reachable_demand'] == 400
    assert result['delivered'] == result['lost_demand'] == 200
    assert result['delivery_fraction'] == .5


def test_upgrade_costs():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 200, 'seats')
    options = {'delivered': {'trips': [(0, 2, 300)]}}
    candidates = [{'capacity': [(u, v, 5)], 'cost': np.uint8(160)} for u, v in graph.edges]
    # Both links need upgrades. Each one alone leaves the bottleneck at 200.
    for budget, expected in [(200, 200), (320, 205)]:
        plan = optimize(graph, 'portfolio', budget, 'delivered', 'maximize', method='joint',
                        candidates=candidates, edge_fields={'capacity': 'seats'}, measure_options=options)
        assert plan['after'] == expected
        assert plan['spent'] == (0 if budget == 200 else 320)


def test_preferential_strength_totals():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, np.uint8(200), 'passengers')
    changes = add_edge_pref(graph, k=1, edge_fields={'strength': 'passengers'},
                            edge_attributes={'passengers': 80})
    assert changes['added'] == [(0, 3)]
    assert isinstance(graph[0][1]['passengers'], np.uint8)


def test_undefined_steps_keep_their_place():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 2., 'minutes')
    options = dict(edge_fields={'distance': 'minutes'}, robust_measure='diameter',
                   steps=1, runs=2, _prepare_plots=False)
    attack = Attack(graph, attack='id_node', **options)
    assert attack.run_single_sim() == [4, None]
    # Closing the middle station disconnects the endpoints until a bypass opens.
    defense = Defense(graph, attack='id_node', k_a=1, defense='add_edge_deg', k_d=1,
                      edge_attributes={'minutes': 3.5}, **options)
    assert defense.run_simulation() == [None, 3.5]


def test_undefined_cascade_average():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 2., 'minutes')
    for failed in [[1], [0, 1, 2]]:
        sim = Cascading(graph, model='local_load_sharing', attack=None, initial_failures=failed,
                        initial_load=dict.fromkeys(graph, 0), robust_measure='average_distance',
                        edge_fields={'distance': 'minutes'}, steps=2, runs=2, _prepare_plots=False)
        assert sim.run_simulation() == [None, None, None]


def test_response_costs_do_not_wrap():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 3, 'seats')

    def upgrade(edges):
        return [{'cost': np.uint8(160), 'capacity': [(u, v, 1)]} for u, v in edges]

    events = [{'observe': lambda g: list(g.edges)}, {'policy': upgrade, 'budget': 200}]
    try:
        evaluate(graph, scenarios={'timeline': events}, edge_fields={'capacity': 'seats'})
    except ValueError as exc:
        assert 'budget' in str(exc)
    else:
        raise AssertionError('two upgrades exceed the response budget')


def test_weighted_bypass_changes_routes_and_transmission():
    graph = nx.path_graph(3)
    fields = dict(distance='minutes', capacity='seats', strength='flow', probability='p',
                  conductance='g', efficiency='eff', cost='price')
    for u, v in graph.edges:
        graph[u][v].update(minutes=2, seats=3, flow=2, p=u, g=2, eff=.5, price=1)
    bypass = dict(minutes=1, seats=8, flow=1, p=1, g=1, eff=1, price=2)
    events = [{'start': 'SIR', 'infected': [0], 'd': 0}, {'advance': 1}, {'decision': 'open'},
              {'degrade': [(0, 2, .5)]}, {'advance': 2}]
    case = {'timeline': events}
    plan = optimize(graph, 'add_edge', 2, 'delivered', 'maximize', at='open', budget_unit='cost',
                    scenarios=case, edge_fields=fields, edge_attributes=bypass,
                    measure_options={'delivered': {'trips': [(0, 2, 6)]}})
    assert (plan['before'], plan['after'], plan['spent']) == (3, 4, 2)
    result = evaluate(graph, plan, scenarios=case, trace=True,
                      metrics=['delivered', 'diameter', 'effective_resistance', 'infected_count'])
    assert result['scores']['delivered'] == 4
    assert result['scores']['diameter'] == 2
    assert abs(result['scores']['effective_resistance'] - 1.25) < 1e-12
    assert [e['outcomes']['infected_count'] for e in result['cases'][0]['trace']] == [1, 1, 1, 1, 2, 3]
    assert bypass['seats'] == 8 and not graph.has_edge(0, 2)


def test_outage_before_efficiency_initialization():
    graph = nx.path_graph(2)
    graph[0][1].update(rate=.25, efficiency=.75)
    events = [{'remove_edges': [(0, 1)]}, {'start': 'crucitti'},
              {'actions': [{'repaired': [(1, 0)]}]}]
    for fields, expected in [({'efficiency': 'rate'}, .25), ({'efficiency': 'efficiency'}, .75), ({}, 1.)]:
        result = evaluate(graph, scenarios={'timeline': events}, edge_fields=fields,
                          metrics=['network_efficiency', 'retained_efficiency'])
        assert result['scores'] == {'network_efficiency': expected, 'retained_efficiency': 1.}
    assert graph[0][1] == {'rate': .25, 'efficiency': .75}


def test_layout_ignores_unmapped_weight():
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 'unused', 'weight')
    sim = Attack(graph, steps=1, _prepare_plots=False)
    points, _ = sim.get_graph_coordinates()
    assert set(points) == set(graph)
    assert all(np.isfinite(value).all() for value in points.values())


def test_simulation_score_options():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, 2., 'minutes')
    base = dict(steps=1, runs=3, _prepare_plots=False, edge_fields={'distance': 'minutes'})
    for model, kwargs in [(Attack, {}), (Defense, dict(k_a=1)), (Cascading, dict(k_a=1))]:
        sim = model(graph, attack='id_node', normalized=True, **base, **kwargs)
        expected = [1, .5] if model is Attack else [.5, .5]
        for jobs in [1, 2]:
            assert sim.run_simulation(n_jobs=jobs) == expected
        with np.testing.assert_raises(ValueError):
            model(graph, robust_measure='diameter', normalized=True, weight_bound=1, **base, **kwargs)
    name = 'diameter'
    options = {name: dict(normalized=True, weight_bound=4)}
    attack = Attack(graph, robust_measure=name, measure_options=options, **base)
    assert attack.run_single_sim() == [.5, None]
    gap = Attack(graph, attack='id_node', robust_measure='spectral_gap', normalized=True, raw=True, **base)
    initial, after = gap.run_single_sim()
    assert np.isclose(initial, 2 / 3) and after is None
    defense = Defense(graph, attack='id_node', k_a=1, defense='add_edge_deg', k_d=1,
                      edge_attributes={'minutes': 3.5}, robust_measure=name,
                      normalized=True, weight_bound=4, raw=True, **base)
    assert defense.run_simulation() == [None, .875]
    for invalid in [dict(normalized='False'), dict(weight_bound=1), dict(normalized=True, measure_options=options),
                    dict(measure_options={name: {'edge_fields': {}}})]:
        error = TypeError if invalid.get('normalized') == 'False' else ValueError
        with np.testing.assert_raises(error):
            Attack(graph, robust_measure=name, **base, **invalid)


def test_process_fraction_curves():
    graph = nx.cycle_graph(5)
    nx.set_edge_attributes(graph, .5, 'p')
    nx.set_edge_attributes(graph, 2, 'flow')
    base = dict(steps=3, runs=3, seed=35, _prepare_plots=False, edge_fields=dict(probability='p', strength='flow'))
    for cls, options in [(Diffusion, dict(model='SIS', c=.4)), (Diffusion, dict(model='SIR', c=.4)),
                         (Influence, dict(model='independent_cascade', seeds=[0])),
                         (Influence, dict(model='linear_threshold', seeds=[0], threshold=.3)),
                         (Influence, dict(model='competitive_cascade', message_seeds={1: [0], 2: [2]})),
                         (Influence, dict(model='voter', initial_state={v: v % 2 for v in graph}))]:
        for jobs in [1, 2]:
            counts = cls(graph, **base, **options).run_simulation(n_jobs=jobs)
            ratios = cls(Simulation.prepare_graph(graph), normalized=True, **base, **options).run_simulation(n_jobs=jobs)
            np.testing.assert_allclose(ratios, np.asarray(counts) / len(graph))
        with np.testing.assert_raises(ValueError):
            cls(graph, weight_bound=1, normalized=True, **base, **options)
    settings = dict(model='crucitti', attack=None, k_a=0, **base)
    raw = Cascading(graph, **settings).run_single_sim()
    ratio = Cascading(graph, normalized=True, ideal_efficiency=2, **settings).run_single_sim()
    np.testing.assert_allclose(ratio, np.asarray(raw) / 2)
    with np.testing.assert_raises(ValueError):
        Cascading(graph, normalized=True, **settings)


def main():
    test_simulation_score_options()
    test_process_fraction_curves()
    test_outage_before_efficiency_initialization()
    test_layout_ignores_unmapped_weight()
    test_weighted_bypass_changes_routes_and_transmission()
    test_undefined_steps_keep_their_place()
    test_undefined_cascade_average()
    test_response_costs_do_not_wrap()
    test_failed_link_is_not_a_netgel_candidate()
    test_priced_outage_response()
    test_capacity_edits_during_redistribution()
    test_capacity_edits_and_repair()
    test_demand_totals()
    test_upgrade_costs()
    test_preferential_strength_totals()


if __name__ == '__main__':
    main()
