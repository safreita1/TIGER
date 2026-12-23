"""Public shortcuts preserve the behavior of the underlying experiments."""

from copy import deepcopy
import math
import warnings

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.attacks import Attack, get_node_id, run_attack_method
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import add_edge_degree, run_defense_method
from graph_tiger.diffusion import Diffusion
from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures
from graph_tiger.graphs import erdos_reyni
from graph_tiger.indices import natural_bounds
from graph_tiger.influence import Influence
from graph_tiger.measures import run_measure
from graph_tiger.optimization import optimize


def test_numeric_inputs():
    graph = nx.path_graph(4)
    for flag in (True, False, np.bool_(True)):
        for call in (lambda: run_attack_method(graph, 'degree', k=flag),
                     lambda: get_node_id(graph, k=flag),
                     lambda: add_edge_degree(graph, k=flag),
                     lambda: erdos_reyni(4, seed=flag),
                     lambda: Cascading(graph, model='local_load_sharing', initial_failures=[], beta=flag),
                     lambda: run_defense_method(graph, 'degree', k=flag),
                     lambda: optimize(graph, 'add_edge', flag, 'reachable_pairs', 'maximize'),
                     lambda: evaluate(graph, trials=flag),
                     lambda: evaluate(graph, seed=flag),
                     lambda: evaluate(graph, scenarios={'timeline': [dict(attack='degree', budget=flag)]}),
                     lambda: evaluate(graph, plan={'actions': [{'removed_nodes': [0], 'cost': flag}]}),
                     lambda: sample_failures(graph, count=flag),
                     lambda: sample_failures(graph, probability=flag),
                     lambda: natural_bounds(graph, k=flag),
                     lambda: tiger.load_graph('ER', n=4, seed=flag),
                     lambda: Influence(graph, probability=flag),
                     lambda: Diffusion(graph, b=flag),
                     lambda: Attack(graph, seed=flag),
                     lambda: run_measure(graph, 'diameter', seed=flag)):
            with np.testing.assert_raises((ValueError, TypeError)):
                call()
    for threshold in (1.5, True):
        with np.testing.assert_raises((ValueError, TypeError)):
            run_attack_method(graph, 'degree', min_gpu_nodes=threshold)
    assert run_attack_method(graph, 'degree', k=np.int64(1), recalculate=True) == [1]
    assert run_measure(graph, 'degree', normalized=True, node=1) == 2/3


def test_measure_and_discovery():
    graph = tiger.load_graph('p4')
    assert tiger.measure(graph, 'average_distance') == 5/3
    assert run_measure(graph, 'average_distance') == 1.67
    assert tiger.measure(graph, {'degree': {'node': 1}}) == 2
    split = nx.empty_graph(3)
    with np.testing.assert_raises(nx.NetworkXException):
        tiger.measure(split, 'average_distance')
    assert tiger.measure(split, 'average_distance', errors='coerce') is None
    with np.testing.assert_raises((ValueError, TypeError)):
        tiger.measure(graph, 'degree', mistake=True, errors='coerce')
    for getter, key in [(tiger.get_measures, 'degree'), (tiger.get_attacks, 'degree'),
                        (tiger.get_defenses, 'netgel'), (tiger.get_simulations, 'SIR'),
                        (tiger.get_generators, 'BA'), (tiger.get_datasets, 'karate')]:
        keys = getter()
        assert isinstance(keys, list) and key in keys
    assert 'netshield' not in tiger.get_attacks(graph=nx.DiGraph(graph))


def test_replay_and_overrides():
    graph = nx.path_graph(4)
    case = {'remove_nodes': [1]}
    plan = tiger.optimize(graph, 'add_edge', 1, maximize='reachable_pairs', scenarios=case)
    assert plan['before'] == 1 and plan['after'] == 3
    case['remove_nodes'].clear()
    assert tiger.evaluate(graph, plan).scores == {'reachable_pairs': 3}
    assert tiger.evaluate(graph, plan, scenarios=None).scores == {'reachable_pairs': 6}
    assert tiger.evaluate(graph, plan, metrics='component_count').scores == {'component_count': 1}
    assert evaluate(graph, plan)['scores'] == {'reachable_pairs': 3}
    assert evaluate(graph, plan, metrics='largest_connected_component', scenarios=None)['scores'] == {
        'largest_connected_component': 4}
    assert tiger.optimize(graph, 'remove_edge', 1, minimize='reachable_pairs')['after'] == 2
    for opts in [{}, dict(maximize='diameter', minimize='diameter'),
                 dict(minimize='diameter', direction='maximize')]:
        with np.testing.assert_raises((TypeError, ValueError)):
            tiger.optimize(graph, 'add_edge', 1, **opts)
    plan = tiger.optimize(graph, 'add_edge', 1, maximize=lambda g: g.number_of_edges())
    assert list(tiger.evaluate(graph, plan).scores.values()) == [4]


def test_labels_and_results():
    graph = nx.DiGraph([(0, 1), (2, 1), (1, 0)])
    metrics = {'incoming': dict(measure='degree', node=1, direction='in'),
               'outgoing': dict(measure='degree', node=1, direction='out')}
    original = deepcopy(metrics)
    report = tiger.evaluate(graph, metrics=metrics, trace='graph', trials=2,
                            scenarios={'timeline': [tiger.attack('degree', budget=1, direction='out')]})
    assert metrics == original
    assert report.scores == report['scores'] == {'incoming': 1, 'outgoing': 0}
    assert report.standard_error == {'incoming': 0, 'outgoing': 0}
    with np.testing.assert_raises(ValueError):
        report.history()
    assert set(report.graph(trial=0)) == {1, 2}
    assert report.history(trial=1)[-1]['failed'] == [0]
    assert len(graph) == 3
    with np.testing.assert_raises(ValueError):
        tiger.evaluate(graph, metrics={'pagerank': dict(measure='degree', node=1)})


def test_simulation_and_events():
    graph = nx.path_graph(4)
    sim = tiger.simulate(graph, 'SIS', transmission=0, recovery=1, initial_fraction=.5, trials=2, steps=2)
    assert sim.history() == [2, 0, 0]
    assert sim.scores['infected_count'] == 0
    assert Diffusion(graph, b=0, d=1, c=.5, runs=2, steps=2).run_simulation() == sim.history()
    with np.testing.assert_raises((TypeError, ValueError)):
        Diffusion(graph, b=.1, transmission=.2)
    steps = [tiger.defend('degree'), tiger.attack('degree'),
             tiger.start('SIR', infected=[0], transmission=1, recovery=0), tiger.advance(2)]
    report = tiger.evaluate(graph, scenarios={'timeline': steps}, metrics='infected_count', trace=True)
    assert report.scores['infected_count'] == 3
    assert report.history()[1]['blocked'] == [1]
    assert tiger.simulate(graph, 'attack', attack='degree', steps=1,
                          trials=1, metric='reachable_pairs').history() == [6, 1]
    assert math.isclose(tiger.measure(graph, 'average_inverse_distance'), 13/18)


def test_simulation_registry_and_plots():
    import matplotlib.pyplot as plt

    graph = nx.cycle_graph(12)
    settings = dict(independent_cascade=dict(seeds=[0]), linear_threshold=dict(seeds=[0], threshold=.4),
                    competitive_cascade=dict(message_seeds={1: [0], 2: [1]}),
                    voter=dict(initial_state={v: v % 2 for v in graph}),
                    coupled=dict(dependencies=[dict(target=0, providers=[4, 5])]),
                    defense=dict(attack_budget=1, defense='degree', defense_budget=1))
    for name, info in tiger.get_simulations(details=True).items():
        report = tiger.simulate(graph, name, trials=2, steps=2, seed=4, **settings.get(name, {}))
        assert len(report.history()) == 3
        assert info['default_output'] in report.scores
        assert list(report.scores.values()) == [report.history()[-1]]
    for name in tiger.get_simulations(graph, timeline=True):
        events = [tiger.start(name, **settings.get(name, {})), tiger.advance(1), tiger.defend('degree'),
                  tiger.decision(), tiger.attack('edge_betweenness', attack_samples=4), tiger.advance(1)]
        plan = tiger.optimize(graph, 'protect_edge', 1, maximize='reachable_pairs', timeline=events, seed=7)
        baseline = tiger.evaluate(graph, scenarios={'timeline': events}, metrics='reachable_pairs', seed=7)
        assert baseline.scores['reachable_pairs'] == plan['before'], name
        assert tiger.evaluate(graph, plan).scores['reachable_pairs'] == plan['after'], name
    figure, ax = plt.subplots()
    try:
        assert report.plot(ax=ax) is ax
        assert list(ax.lines[0].get_ydata()) == report.history()
        report = tiger.evaluate(graph, timeline=[tiger.start('SIS', infected=[0], transmission=1,
                                                            recovery=0), tiger.advance(2)], trace=True)
        report.plot('infected_count', ax=ax)
        assert list(ax.lines[1].get_ydata()) == [1, 3, 5]
    finally:
        plt.close(figure)
    with np.testing.assert_raises((TypeError, ValueError)):
        tiger.simulate(graph, 'motter_lai', initial_fraction=.25)


def test_simulation_units_and_precision():
    graph = nx.path_graph(4)
    for model, key, value, settings in [
            ('SIS', 'infected_fraction', .5, dict(initial_fraction=.5, transmission=0, recovery=0)),
            ('SIR', 'recovered_fraction', 1, dict(initial_fraction=1, recovery=1)),
            ('independent_cascade', 'active_fraction', .25, dict(seeds=[0], probability=0))]:
        report = tiger.simulate(graph, model, steps=1, normalized=True, trials=1, **settings)
        assert report.scores == {key: value}
    name = 'average_inverse_distance'
    for raw in (True, False):
        report = tiger.simulate(graph, 'attack', metric={name: {'raw': raw}}, attack_budget=1, trials=1)
        assert math.isclose(report.history()[0], 13/18 if raw else .72)
        assert math.isclose(report.scores[name], 1/3 if raw else .33)


def test_stochastic_replay():
    graph = nx.path_graph(5)
    cases = [dict(timeline=[dict(decision='install'), tiger.start('SIS', infected=[v], transmission=.5,
                                                                 recovery=.2), tiger.advance(3)])
             for v in (0, 4)]
    plan = tiger.optimize(graph, 'add_edge', 1, maximize='infected_count', scenarios=cases,
                          trials=3, seed=42)
    result = tiger.evaluate(graph, plan, trace=True)
    assert result.scores['infected_count'] == plan['after']
    with np.testing.assert_raises(ValueError):
        result.history()
    assert result.history(case=1, trial=2)[-1]['time'] == 3
    with np.testing.assert_raises(ValueError):
        result.graph(case=0, trial=0)
    assert result['cases'] == tiger.evaluate(graph, plan, trace=True, n_jobs=2)['cases']


def test_decision_and_replay_contract():
    graph = nx.Graph([(0, 1), (2, 3)])
    events = [tiger.start('SIS', infected=[0]), tiger.advance(1)]
    options = dict(minimize='reachable_pairs', connectivity='require', method='joint')
    for budget, candidates in [(0, None), (1, []), (1, None)]:
        with np.testing.assert_raises_regex(ValueError, 'decision'):
            tiger.optimize(graph, 'add_edge', budget, scenarios={'timeline': events},
                           candidates=candidates, **options)
    assert tiger.evaluate(graph, timeline=events, metrics='reachable_pairs').scores['reachable_pairs'] == 2
    failed = tiger.optimize(graph, 'add_edge', 0, **options)
    partial = tiger.optimize(graph, 'remove_edge', 2, minimize='reachable_pairs',
                             candidates=[(0, 1)], spend='exact')
    assert failed['feasible'] is False and partial['feasible'] is None and partial['spent'] == 1
    for replay in (tiger.evaluate, evaluate):
        for plan in (failed, partial):
            with np.testing.assert_raises_regex(ValueError, 'feasible'):
                replay(graph, plan)
        result = replay(graph, {'actions': partial['actions']}, metrics='reachable_pairs')
        assert result['scores']['reachable_pairs'] == 1
    assert tiger.decision('design') == {'decision': 'design'}
    plan = tiger.optimize(graph, 'add_edge', 1, timeline=[tiger.decision('design')] + events, **options)
    assert plan['after'] == tiger.evaluate(graph, plan).scores['reachable_pairs'] == 6
    with np.testing.assert_raises(ValueError):
        tiger.optimize(graph, 'add_edge', 1, timeline=[], scenarios={}, **options)
    for slots in [[tiger.decision('other')], [tiger.decision(), tiger.decision()]]:
        with np.testing.assert_raises_regex(ValueError, 'decision'):
            tiger.optimize(graph, 'add_edge', 0, timeline=slots, at='initial', **options)


def test_scenario_options():
    graph = nx.path_graph(4)
    scenarios = [dict(weight=1), dict(weight=3, remove_nodes=[1])]
    for options in [dict(maximize='reachable_pairs'), dict(objective='reachable_pairs', direction='maximize')]:
        for aggregate, expected in [(None, 2.25), ('min', 1), ('max', 6)]:
            plan = tiger.optimize(graph, 'add_edge', 0, scenarios=scenarios, aggregate=aggregate, **options)
            assert plan['after'] == tiger.evaluate(graph, plan).scores['reachable_pairs'] == expected
    for method in ('betweenness', 'edge_betweenness'):
        event = tiger.attack(method, attack_samples=2)
        report = evaluate(graph, timeline=[event], seed=9, trace='graph')
        target = report['cases'][0]['trace'][-1]['failed']
        assert len(target) == 1
        assert target == evaluate(graph, timeline=[event], seed=9, trace=True)['cases'][0]['trace'][-1]['failed']
    for event in (tiger.attack('degree', attack_samples=1), tiger.defend('betweenness', attack_samples=2)):
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, timeline=[event])


def test_shared_process_outputs():
    graph = nx.path_graph(['a', 'b', 'c', 'd'], create_using=nx.DiGraph)
    for model, output, options, expected in [
            ('SIS', 'infected_fraction', dict(infected=['a'], transmission=1, recovery=0), [.25, .5, .75]),
            ('SIR', 'recovered_fraction', dict(infected=['a'], transmission=1, recovery=1), [0, .25, .5]),
            ('independent_cascade', 'active_fraction', dict(seeds=['a'], probability=1), [.25, .5, .75])]:
        events = [tiger.start(model, **options), tiger.advance(2)]
        for jobs in (1, 2):
            simulation = tiger.simulate(graph, model, normalized=True, trials=4, steps=2, n_jobs=jobs, **options)
            assert simulation.history() == expected and simulation.scores[output] == expected[-1]
            result = tiger.evaluate(graph, timeline=events, metrics=output, trials=2, n_jobs=jobs, trace=True)
            assert result.scores == simulation.scores
            assert result.history(trial=0)[-1]['outcomes'][output] == expected[-1]
        plan = tiger.optimize(graph, 'remove_edge', 1, minimize=output, timeline=[tiger.decision()] + events)
        assert tiger.evaluate(graph, plan).scores[output] == plan['after'] == .25
    sim = Diffusion(graph, infected=iter(['a']), runs=2, steps=1, b=1, d=0)
    assert sim.run_simulation() == sim.run_simulation() == [1, 2]
    for options in [dict(infected=['missing']), dict(infected=['a'], initial_fraction=.25),
                    dict(infected='a'), dict(infected=[], c=1)]:
        with np.testing.assert_raises(ValueError):
            Diffusion(graph, **options)
    events = [tiger.start('SIS', infected=['a']), {'remove_nodes': ['d']}]
    for remaining, expected in [([], 1 / 3), (['a', 'b', 'c'], None)]:
        result = tiger.evaluate(graph, timeline=events + [{'remove_nodes': remaining}],
                                metrics=['prevalence', 'infected_fraction'])
        assert result.scores['infected_fraction'] == result.scores['prevalence'] == expected


def test_discovery_details():
    graph = nx.path_graph(4)
    directed = nx.DiGraph([(0, 1), (1, 2)])
    for getter in (tiger.get_measures, tiger.get_attacks, tiger.get_defenses, tiger.get_generators,
                   tiger.get_datasets, tiger.get_simulations):
        assert list(getter(details=True)) == getter()
        with np.testing.assert_raises(TypeError):
            getter(details=1)
    scores = tiger.get_measures(graph, details=True)
    assert scores['degree']['required'] == () and scores['degree']['target'] == 'node'
    assert scores['weighted_degree']['edge_roles'] == ('strength',)
    assert scores['delivered']['required'] == ('trips',)
    assert scores['effective_resistance']['required'] == ()
    assert scores['operating_fraction']['required'] == ('reference',)
    assert scores['relative_conductance']['required'] == ()
    assert tiger.get_measures(details=True)['available_capacity_fraction']['required'] == ('reference', 'edge_fields')
    assert tiger.get_measures(directed, details=True)['number_spanning_trees']['required'] == ('root',)
    assert tiger.get_generators(details=True)['BA']['required'] == ('n',)
    assert tiger.get_datasets(details=True)['wiki_vote']['directed']
    for getter in (tiger.get_attacks, tiger.get_defenses):
        choices = getter(directed, target='node', details=True)
        assert 'netshield' not in choices and choices['pagerank']['target'] == 'node'
    models = tiger.get_simulations(graph, details=True)
    timed = tiger.get_simulations(graph, timeline=True)
    assert models['SIR']['timeline'] and 'SIR' in timed and 'attack' not in timed
    assert 'legacy_redistribution' not in timed and 'coupled' in timed
    assert not {'lateral_movement', 'voter'}.intersection(tiger.get_simulations(nx.Graph()))
    assert models['linear_threshold']['required'] == ('threshold',)
    nx.set_node_attributes(graph, .5, 'threshold')
    processes = tiger.get_simulations(graph, timeline=True, details=True)
    assert processes['linear_threshold']['required'] == ()
    assert processes['coupled']['one_of'] == ('dependencies', 'solver')
    assert processes['SIS']['edge_roles'] == ('probability',)
    with np.testing.assert_raises(TypeError):
        tiger.get_simulations(timeline=1)
    with np.testing.assert_raises(ValueError):
        tiger.get_simulations(nx.MultiGraph())


def test_discovered_inputs():
    for graph in (nx.cycle_graph(6), nx.cycle_graph(6).to_directed()):
        nx.set_edge_attributes(graph, 3, 'cap')
        fields = dict.fromkeys(('distance', 'strength', 'capacity', 'conductance'), 'cap')
        values = dict(node=0, edge=(0, 1), k=3, hops=3, failures=1, pairs=[(0, 1)], group=[0, 1],
                      communities=[{0, 1}, {2, 3, 4, 5}], trips=[(0, 2, 2)],
                      reference=graph.copy(), root=0, source=0, target=2, weight_bound=3)
        for name, info in tiger.get_measures(graph, edge_fields=fields, details=True).items():
            options = {key: values[key] for key in info['required']}
            score = tiger.measure(graph, name, edge_fields=fields, **options)
            assert isinstance(score, dict) == (info['target'] != 'graph'), name
            for key in options:
                missing = {k: v for k, v in options.items() if k != key}
                with np.testing.assert_raises((TypeError, ValueError)):
                    tiger.measure(graph, name, edge_fields=fields, **missing)

            # Reuse one labeled scalar on the same intact graph across the package.
            for selector in info.get('scalar_one_of', (None,)):
                params = {key: values[key] for key in info['scalar_required']}
                if selector:
                    params[selector] = values[selector]
                metric = {'score': dict(params, measure=name)}
                reference = {'reference': graph} if 'reference' in options else {}
                expected = tiger.measure(graph, metric, edge_fields=fields, **reference)
                report = tiger.evaluate(graph, metrics=metric, edge_fields=fields)
                sim = tiger.simulate(graph, 'attack', attack_budget=0, trials=1, metric=metric, edge_fields=fields)
                for value in (report.scores['score'], sim.scores['score']):
                    assert value is expected or math.isclose(value, expected, abs_tol=1e-9), name
                if expected is not None and math.isfinite(expected):
                    plan = tiger.optimize(graph, 'remove_edge', 0, minimize=metric, edge_fields=fields)
                    assert math.isclose(plan['after'], expected, abs_tol=1e-9), name


def test_initial_precision():
    graph = nx.path_graph(50)
    name = 'algebraic_connectivity'
    expected = 2 - 2 * math.cos(math.pi / len(graph))
    for model in ['attack', 'defense', 'motter_lai', 'local_load_sharing', 'legacy_redistribution']:
        settings = dict(attack=None, metric=name, steps=1)
        for trials, jobs in [(1, 1), (4, 2)]:
            report = tiger.simulate(graph, model, trials=trials, n_jobs=jobs, **settings)
            assert all(math.isclose(value, expected) for value in report.history()), model
        assert tiger.simulate(graph, model, trials=1, raw=False, **settings).history() == [0, 0]
    assert Attack(graph, runs=1, **settings).run_simulation() == [0, 0]


def test_shared_measure_labels():
    graph = nx.path_graph(5)
    for key, settings, expected in [('effective_resistance', {}, 20),
                                    ('number_spanning_trees', {'log': True}, 0),
                                    ('degree', {'node': 2}, 2), ('edge_degree_product', {'edge': (0, 1)}, 2)]:
        metric = {'score': dict(settings, measure=key)}
        original = deepcopy(metric)
        assert math.isclose(tiger.measure(graph, metric), expected, abs_tol=1e-10)
        report = tiger.simulate(graph, 'attack', attack_budget=0, trials=1, metric=metric)
        assert report.scores == tiger.evaluate(graph, metrics=metric).scores
        assert math.isclose(report.scores['score'], expected, abs_tol=1e-10)
        assert metric == original
    assert tiger.measure(graph, {'counts': {'measure': 'degree'}}) == dict(graph.degree)
    for bad in ['degree', 'prevalence', 'solver_rate', 'detection_delay']:
        metric = {bad: {'measure': 'diameter'}}
        for call in [lambda: tiger.measure(graph, metric), lambda: tiger.evaluate(graph, metrics=metric),
                     lambda: tiger.simulate(graph, 'attack', attack_budget=0, metric=metric),
                     lambda: tiger.optimize(graph, 'add_edge', 1, minimize=metric)]:
            with np.testing.assert_raises(ValueError):
                call()


def test_labeled_search():
    graph = nx.path_graph(6)
    for name, options, direction, numerics in [
            ('effective_resistance', {}, 'minimize', {'update': 'low_rank'}),
            ('number_spanning_trees', {'log': True}, 'maximize', {'update': 'low_rank'}),
            ('effective_resistance', {}, 'minimize', {'screen': {'method': 'probes', 'keep': 3}}),
            ('spectral_radius', {}, 'maximize', {'screen': {'method': 'first_order', 'keep': 2}})]:
        metric = {'score': dict(options, measure=name)}
        settings = dict(numerics=numerics, seed=5)
        plain = tiger.optimize(graph, 'add_edge', 1, **{direction: {name: options}}, **settings)
        plan = tiger.optimize(graph, 'add_edge', 1, **{direction: metric}, **settings)
        assert plain['actions'] == plan['actions']
        assert math.isclose(plain['after'], plan['after'])
        assert math.isclose(tiger.evaluate(graph, plan).scores['score'], plan['after'])

    graph = nx.barbell_graph(4, 2)
    swaps = dict(method='edgerewire', mode='degree_preserving', budget_unit='swaps')
    for name, action, settings in [('algebraic_connectivity', 'rewire_edge', swaps),
                                   ('natural_connectivity', 'add_edge', dict(method='miobi'))]:
        plan = tiger.optimize(graph, action, 1, maximize={'score': {'measure': name}}, **settings)
        plain = tiger.optimize(graph, action, 1, maximize=name, **settings)
        assert math.isclose(plain['after'], plan['after'])
        assert math.isclose(tiger.evaluate(graph, plan).scores['score'], plan['after'])
    with np.testing.assert_raises(ValueError):
        tiger.optimize(graph, 'rewire_edge', 1, maximize='algebraic_connectivity',
                       measure_options={'bogus': {}}, **swaps)


def test_disabled_policies():
    graph = nx.path_graph(4)
    for model in ['attack', 'defense', 'motter_lai', 'local_load_sharing']:
        for invalid in [dict(attack='typo'), dict(defense='typo')]:
            with np.testing.assert_raises_regex(ValueError, 'typo'):
                tiger.simulate(graph, model, trials=1, attack_budget=0, defense_budget=0, **invalid)
        if model != 'defense':
            with np.testing.assert_raises_regex(ValueError, 'attack_budget'):
                tiger.simulate(graph, model, trials=1, attack_budget=len(graph) + 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        baseline = tiger.simulate(graph, 'defense', defense='degree', trials=1, steps=1)
        tiger.simulate(graph, 'SIR', diffusion='min', method='degree', k=0, steps=0, trials=1)
    assert any('defense_budget=0' in str(item.message) for item in caught)
    assert any('k=0' in str(item.message) for item in caught)
    assert baseline.history() == [4, 4]
    with np.testing.assert_raises(ValueError):
        tiger.simulate(graph, 'SIR', diffusion='min', method='typo', k=0, trials=1)
    assert tiger.simulate(graph, 'SIS', diffusion='min', k=0, steps=0, trials=1).history() == [4]


def test_discovered_outputs():
    graph = nx.path_graph(4)
    info = tiger.get_measures(graph, details=True)
    assert info['degree']['scalar_required'] == ('node',)
    assert info['edge_betweenness']['scalar_required'] == ('edge',)
    assert info['operating_fraction']['scalar_required'] == ()
    assert 'alternative_betweenness' in tiger.get_measures(graph, target='edge')
    assert info['alternative_betweenness']['scalar_one_of'] == ('node', 'edge')
    models = tiger.get_simulations(graph, timeline=True, details=True)
    assert models['SIR']['default_output'] == 'recovered_count'
    assert 'peak_infected' in models['SIS']['outcomes']
    for model, details in models.items():
        if details['outcomes']:
            settings = dict(competitive_cascade=dict(message_seeds={1: [0], 2: [1]}),
                            linear_threshold=dict(threshold=.4), voter=dict(initial_state={n: n % 2 for n in graph}))
            timeline = [tiger.start(model, **settings.get(model, {})), tiger.advance(1)]
            report = tiger.evaluate(graph, timeline=timeline, metrics=details['outcomes'], seed=5)
            assert set(report.scores) == set(details['outcomes'])


def test_mixed_outages_and_result_selection():
    graph = nx.path_graph(5)
    event = {'remove_nodes': [0], 'remove_edges': []}
    assert tiger.evaluate(graph, timeline=[event], metrics='reachable_pairs').scores == {'reachable_pairs': 6}
    outage = {'remove_edges': [(2, 3)], 'remove_nodes': [1]}
    events = [tiger.start('SIS', infected=[2], transmission=1, recovery=0), tiger.advance(1), outage]
    report = tiger.evaluate(graph, timeline=events, metrics='infected_count', trace=True)
    assert report.scores['infected_count'] == 2
    assert [frame['time'] for frame in report.history()[-2:]] == [1, 1]
    assert [frame['failed'] for frame in report.history()[-2:]] == [[1], [(2, 3)]]
    for trials in (1, 3):
        options = dict(trials=trials, metrics='reachable_pairs', trace='graph', seed=3)
        report = tiger.evaluate(graph, timeline=[outage], **options)
        assert report.scores == tiger.evaluate(graph, scenarios=outage, **options).scores == {'reachable_pairs': 1}
        assert list(report.trial(trial=0).graph()) == [0, 2, 3, 4]
        cases = tiger.sample_failures(graph, asset='both', count=2, trials=4, seed=42)
        scenarios = [dict(timeline=[tiger.decision(), case]) for case in cases]
        plan = tiger.optimize(graph, 'protect_node', 1, maximize='reachable_pairs', scenarios=scenarios, seed=3)
        result = tiger.evaluate(graph, plan, **options)
        fixed = tiger.evaluate(graph, plan, scenarios=cases, **options)
        assert result.scores == fixed.scores == {'reachable_pairs': plan['after']}
        for i in range(len(cases)):
            case = result.case(i)
            assert case.scores == fixed['cases'][i]['scores']
            assert case.standard_error == ({} if trials == 1 else {'reachable_pairs': 0})
            run = result.trial(case=i, trial=0)
            assert run.scores == case.trial(trial=0).scores == case.scores
            assert nx.utils.graphs_equal(run.graph(), result.graph(case=i, trial=0))
        with np.testing.assert_raises(ValueError):
            result.trial(trial=0)
        with np.testing.assert_raises(IndexError):
            result.case(-1)
        with np.testing.assert_raises(IndexError):
            report.trial(trial=trials)
    with np.testing.assert_raises(ValueError):
        tiger.evaluate(graph, timeline=[dict(outage, attack='degree')])


def test_no_implicit_output():
    from contextlib import redirect_stdout
    from io import StringIO
    from unittest.mock import patch

    stream = StringIO()
    with patch('os.makedirs', side_effect=AssertionError('unexpected directory')), redirect_stdout(stream):
        tiger.simulate(nx.path_graph(4), 'SIS', trials=1, steps=1)
    assert not stream.getvalue()


def main():
    test_numeric_inputs()
    test_measure_and_discovery()
    test_replay_and_overrides()
    test_labels_and_results()
    test_simulation_and_events()
    test_simulation_registry_and_plots()
    test_simulation_units_and_precision()
    test_stochastic_replay()
    test_decision_and_replay_contract()
    test_scenario_options()
    test_shared_process_outputs()
    test_discovery_details()
    test_discovered_inputs()
    test_initial_precision()
    test_shared_measure_labels()
    test_labeled_search()
    test_disabled_policies()
    test_discovered_outputs()
    test_mixed_outages_and_result_selection()
    test_no_implicit_output()


if __name__ == '__main__':
    main()
