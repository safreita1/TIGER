"""Independent contracts for the approximation registry and its numerical boundaries."""

import math

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.measures import run_measure


def test_tied_modes():
    for n in (99, 100, 101):
        graph = nx.star_graph(n - 1)
        nx.set_edge_attributes(graph, .1, 's')
        name = 'natural_connectivity'
        fields = {'strength': 's'}
        settings = dict(k=3, probes=10)
        result = tiger.measure(graph, name, seed=7, diagnostics=True, edge_fields=fields, **settings)
        assert result['k'] == 1
        for key, options in [('effective_resistance', {}), ('number_spanning_trees', dict(log=True))]:
            report = tiger.measure(graph, key, seed=7, diagnostics=True, **settings, **options)
            assert report['k'] == 1
            plain = tiger.measure(graph, key, seed=7, probes=10, **options)
            assert np.isclose(report['value'], plain)
        expected = tiger.measure(graph, name, seed=7, k=1, probes=10, edge_fields=fields)
        assert np.isclose(result['value'], expected)
        for _ in range(3):
            score = tiger.evaluate(graph, metrics={name: settings}, trial_seed=7, edge_fields=fields)
            assert np.isclose(score.scores[name], expected)
        plan = tiger.optimize(graph, 'add_edge', 1, maximize={name: settings}, seed=7, spend='exact',
                              candidates=[(1, 2), (3, 4)], edge_fields=fields, edge_attributes={'s': .1})
        assert np.isclose(tiger.evaluate(graph, plan).scores[name], plan['after'])


def test_full_rank_and_units():
    for n in [3, 5]:
        graph = nx.path_graph(n)
        nx.set_edge_attributes(graph, 1e-8, 's')
        nx.set_edge_attributes(graph, 1e-307, 'c')
        fields = dict(strength='s', conductance='c')
        for settings in [{}, dict(probes=18, k=n), dict(approximation='hutch++', probes=18)]:
            result = tiger.measure(graph, 'natural_connectivity', weight_bound=1e-8, seed=7, normalized=True,
                                   edge_fields=fields, diagnostics=True, **settings)
            assert np.isclose(result['value'], 2 / n)
            assert result['exact'] and result['probes'] == 0
            resistance = tiger.measure(graph, 'effective_resistance', seed=7, normalized=True,
                                       edge_fields=fields, **settings)
            assert np.isclose(resistance * 1e-307, (n + 1) / 3)
        for settings in [dict(probes=17), dict(k=2, probes=17), dict(k=2)]:
            expected = tiger.measure(graph, 'effective_resistance', seed=3, normalized=True, **settings)
            actual = tiger.measure(graph, 'effective_resistance', seed=3, normalized=True,
                                   edge_fields=fields, **settings)
            assert np.isclose(actual * 1e-307, expected)

    # The exponential of the largest eigenvalue overflows without a shift.
    graph = nx.path_graph(7)
    nx.set_edge_attributes(graph, 500., 's')
    settings = dict(normalized=True, edge_fields={'strength': 's'}, weight_bound=500, seed=7)
    for method in [dict(k=2), dict(approximation='hutch++'), dict()]:
        report = tiger.measure(graph, 'natural_connectivity', probes=9, diagnostics=True, **method, **settings)
        assert not report['exact'] and report['probes'] == 9
        assert np.isclose(report['value'], tiger.measure(graph, 'natural_connectivity', **settings), atol=.002)


def test_common_probes():
    graph = nx.path_graph(5)
    nx.set_edge_attributes(graph, 1., 'g')
    edited = graph.copy()
    edited.add_edge(0, 4, g=1e-12)
    for seed in (0, 7, 13):
        for settings in [dict(probes=30), dict(probes=30, k=2)]:
            scores = [tiger.measure(g, 'effective_resistance', seed=seed, edge_fields={'conductance': 'g'},
                                    **settings) for g in (graph, edited)]
            assert np.isclose(*scores, rtol=1e-9)


def test_sampling_limits():
    graph = nx.complete_graph(10)
    result = tiger.measure(graph, 'natural_connectivity', probes=100, lanczos_steps=1, seed=7, diagnostics=True)
    assert result['step_limit_reached']
    assert result['relative_error_bound'] is None and result['confidence'] is None
    assert 0 < result['sampling_error_bound'] < 1 and result['sampling_confidence'] == .95
    assert abs(math.expm1(result['value'] - tiger.measure(graph, 'natural_connectivity'))) > .5
    with np.testing.assert_raises(ValueError):
        tiger.measure(graph, 'effective_resistance', approximation='hutchinson', rtol=1e-20)
    for g in (graph, nx.empty_graph(3), nx.empty_graph(0)):
        for method in ['hutchinson', 'hutch++']:
            settings = dict(approximation=method, probes=8, seed=7)
            expected = tiger.measure(g, 'effective_resistance', **settings)
            assert tiger.measure(g, 'effective_resistance', confidence=.95, **settings) == expected


def test_verified_decisions():
    graph = nx.path_graph(7)
    name = 'effective_resistance'
    for objective in [{name: dict(probes=30)}, {'score': dict(measure=name, probes=30)}]:
        key = next(iter(objective))
        args = dict(minimize=objective, method='joint', seed=0, spend='exact')
        sampled = tiger.optimize(graph, 'add_edge', 1, **args)
        assert sampled['metadata']['estimated_optimal'] and not sampled['metadata']['optimal']
        for keep in [2, 15]:
            plan = tiger.optimize(graph, 'add_edge', 1, numerics=dict(verify='exact', keep=keep), **args)
            metadata = plan['metadata']
            assert metadata['optimal'] == (keep == 15)
            assert metadata['verified'] == keep
            assert np.isclose(plan['before'], 56)
            assert np.isclose(tiger.evaluate(graph, plan).scores[key], plan['after'])
            edited = tiger.evaluate(graph, plan, trace='graph').graph()
            assert np.isclose(tiger.measure(edited, name), plan['after'])
            if keep == 15:
                assert np.isclose(plan['after'], 28)


def test_discovery():
    from graph_tiger._approximation import APPROXIMATIONS
    from graph_tiger.measures import measures

    graph = nx.wheel_graph(9)
    details = tiger.get_measures(graph, details=True)
    names = {'natural_connectivity', 'effective_resistance', 'number_spanning_trees',
             'spectral_scaling', 'generalized_robustness_index'}
    assert names == set(APPROXIMATIONS) == {m for m in details if 'approximations' in details[m]}
    for name in sorted(names):
        info = details[name]
        methods = ('spectral',)
        defaults = dict(approximation=None)
        if name in ('natural_connectivity', 'effective_resistance', 'number_spanning_trees'):
            methods += ('hutchinson', 'deflation', 'hutch++')
            defaults.update(probes=None, diagnostics=False)
            if name != 'effective_resistance':
                defaults.update(lanczos_steps=None)
            if name != 'number_spanning_trees':
                defaults.update(rtol=None, confidence=None)
        assert info['approximations'] == methods
        assert info['sampling_error'] == ('probes' in defaults)
        assert info['relative_error_bound'] == ('rtol' in defaults)
        assert set(defaults) <= set(info['parameters'])
        assert APPROXIMATIONS[name]['defaults'] == defaults
        if name == 'number_spanning_trees':
            defaults.update(root=None, direction=None)
        for method in (None,) + methods:
            settings = dict(defaults, approximation=method)
            if method in ('spectral', 'deflation'):
                settings['k'] = 3
            if method in ('deflation', 'hutchinson', 'hutch++'):
                settings['probes'] = 9
                if name == 'number_spanning_trees':
                    settings['log'] = True
            args = {key: value for key, value in settings.items() if value is not None}
            expected = tiger.measure(graph, name, seed=7, **args)
            results = [measures[name](graph, raw=True, seed=7, **settings),
                       run_measure(graph, name, raw=True, seed=7, **settings),
                       tiger.evaluate(graph, metrics={name: settings}, trial_seed=7).scores[name]]
            for result in results:
                assert result is expected or np.isclose(result, expected), (name, settings, result, expected)
    directed = tiger.get_measures(graph.to_directed(), details=True)
    assert 'approximations' not in directed['number_spanning_trees']
    for name, g, options in [('effective_resistance', graph, dict(source=0, target=1)),
                             ('number_spanning_trees', graph.to_directed(), dict(root=0))]:
        expected = tiger.measure(g, name, **options)
        for flag in (False, np.bool_(False)):
            settings = dict(options, diagnostics=flag)
            assert np.isclose(tiger.measure(g, name, **settings), expected)
            assert np.isclose(tiger.evaluate(g, metrics={name: settings}).scores[name], expected)
        with np.testing.assert_raises(TypeError):
            tiger.measure(g, name, diagnostics=0, **options)


def test_calibration():
    # Compare the observed dispersion to the reported sampling variance.
    # The sum of pair resistances is (n^3-n)/6 on a path and half that on a cycle.
    for graph, divisor in [(nx.path_graph(12), 6), (nx.cycle_graph(12), 12)]:
        exact = (12 ** 3 - 12) / divisor
        for method in ('hutchinson', 'deflation', 'hutch++'):
            options = dict(approximation=method, probes=27, diagnostics=True)
            if method == 'deflation':
                options.update(k=3)
            runs = [tiger.measure(graph, 'effective_resistance', seed=seed, **options) for seed in range(64)]
            errors = np.array([run['value'] - exact for run in runs])
            variance = np.mean([run['standard_error'] ** 2 for run in runs])
            assert abs(errors.mean()) < 5 * np.sqrt(variance / len(runs))
            assert .35 < np.mean(errors ** 2) / variance < 2.5
            for run in runs:
                assert run['samples'] + 2 * run['sketch_rank'] == 27
                if run['sampling_error_bound'] is not None:
                    assert run['sampling_confidence'] == .95

    from graph_tiger._approximation import _trace

    for sketch in (0, 3, 8):
        actions = []

        def apply(matrix):
            actions.append(matrix.shape[1])
            return matrix

        _trace(apply, 13, np.random.default_rng(7), 90 - 2 * sketch, sketch)
        assert sum(actions) == 90


def test_experiment_decisions():
    graph = nx.cycle_graph(9)
    events = [tiger.decision(), tiger.attack('random_edge', 1), tiger.defend('add_edge_random', 1)]
    for name in ('natural_connectivity', 'effective_resistance', 'number_spanning_trees'):
        for method in ('spectral', 'hutchinson', 'deflation', 'hutch++'):
            settings = dict(approximation=method)
            if name == 'number_spanning_trees':
                settings.update(log=True)
            if method in ('spectral', 'deflation'):
                settings.update(k=3)
            if method != 'spectral':
                settings.update(probes=9)
            objective = {name: settings}
            for model, params in [('attack', dict(attack='random_edge')),
                                  ('defense', dict(defense='add_edge_random', defense_budget=1))]:
                result = tiger.simulate(graph, model, runs=1, steps=1, trial_seed=7, raw=True,
                                        robust_measure=name, measure_options=objective, **params)
                assert result['applied_budget'] == 1
                assert np.isclose(result['curve'][0], tiger.measure(graph, name, seed=7, **settings))
                assert np.isfinite(result['curve'][1])
            args = dict(maximize=objective, method='joint', candidates=[(0, 2), (0, 3), (2, 6)],
                        timeline=events, seed=4, spend='exact', numerics=dict(verify='exact', keep=2))
            serial = tiger.optimize(graph, 'add_edge', 1, **args)
            plan = tiger.optimize(graph, 'add_edge', 1, n_jobs=2, **args)
            assert plan['actions'] == serial['actions']
            assert plan['metadata']['verified'] == 2 and plan['metadata']['screened_out'] == 1
            assert plan['metadata']['evaluations'] == 5 and not plan['metadata']['optimal']
            replay = tiger.evaluate(graph, plan, trace='graph')
            exact = tiger.measure(replay.graph(), name, **({'log': True} if 'log' in settings else {}))
            assert np.allclose([serial['after'], replay.scores[name], plan['after']], exact)
            assert objective[name]['approximation'] == method


def test_verification_options():
    graph = nx.path_graph(6)
    objective = {'natural_connectivity': dict(probes=9)}
    for numerics in [dict(keep=1), dict(verify='exact', keep=True), dict(verify='exact', keep=0),
                     dict(verify='exact', screen=dict(method='first_order', keep=1))]:
        with np.testing.assert_raises(ValueError):
            tiger.optimize(graph, 'add_edge', 1, maximize=objective, numerics=numerics)
    for options in [dict(maximize='natural_connectivity'), dict(maximize=objective, max_evaluations=10),
                    dict(maximize=objective, floors={'natural_connectivity': 0}, method='joint')]:
        with np.testing.assert_raises(ValueError):
            tiger.optimize(graph, 'add_edge', 1, numerics=dict(verify='exact'), **options)
    floors = {'effective_resistance': 1e6}
    args = dict(method='joint', floors=floors, measure_options={'effective_resistance': {'probes': 9}})
    plan = tiger.optimize(graph, 'add_edge', 1, maximize=objective, seed=7, **args)
    assert not plan['metadata']['optimal'] and plan['feasible'] is None
    with np.testing.assert_raises(ValueError):
        tiger.optimize(graph, 'add_edge', 1, maximize=objective, numerics=dict(verify='exact'), **args)
    for settings in [dict(k=2), dict(probes=8), dict(approximation='hutch++', probes=9)]:
        plan = tiger.optimize(graph, 'add_edge', 1, minimize=dict(effective_resistance=settings),
                              numerics=dict(verify='exact'), seed=7)
        assert plan['metadata']['verified'] == 5 and not plan['metadata']['optimal']
        assert np.isclose(tiger.evaluate(graph, plan).scores['effective_resistance'], plan['after'])


def main():
    test_tied_modes()
    test_full_rank_and_units()
    test_common_probes()
    test_sampling_limits()
    test_verified_decisions()
    test_discovery()
    test_calibration()
    test_experiment_decisions()
    test_verification_options()


if __name__ == '__main__':
    main()
