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
        defaults = dict(approximation=None, diagnostics=False)
        if name in ('natural_connectivity', 'effective_resistance', 'number_spanning_trees'):
            methods += ('hutchinson', 'deflation', 'hutch++')
            defaults.update(probes=None)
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


def test_weak_links():
    from graph_tiger.indices import resistance_bounds

    fields = dict(conductance='c')
    name = 'effective_resistance'
    for n in (10, 99, 100, 101):
        # Start with a resolvable mode so a missing fallback fails the exactness check
        # before the eigensolver rejects the smaller modes.
        for weak in (1e-9, 1e-14, 1e-17):
            graph = nx.path_graph(n)
            nx.set_edge_attributes(graph, 1., 'c')
            mid = n // 2
            graph[mid - 1][mid]['c'] = weak
            # Each edge of a tree carries one unit for every pair across its cut.
            expected = math.fsum(i * (n - i) / graph[i - 1][i]['c'] for i in range(1, n))
            for settings in [dict(k=3), {}, dict(rtol=.01), dict(probes=12), dict(k=3, probes=12),
                             dict(approximation='hutch++', probes=12)]:
                report = tiger.measure(graph, name, diagnostics=True, seed=4, edge_fields=fields, **settings)
                assert report['exact'] and math.isclose(report['value'], expected)
                assert report['relative_error_bound'] == 0
            assert np.allclose(resistance_bounds(graph, 2, edge_fields=fields), expected)
            assert math.isclose(tiger.measure(graph, name, edge_fields=fields, source=0, target=n-1),
                                1 / weak + n - 2)
            assert math.isclose(tiger.measure(graph, name, normalized=True, edge_fields=fields),
                                expected / (n * (n - 1) / 2))
            assert math.isclose(tiger.measure(graph, 'number_spanning_trees', edge_fields=fields), weak)
            assert tiger.measure(graph, 'algebraic_connectivity', edge_fields=fields) > 0

    graph = nx.path_graph(10)
    nx.set_edge_attributes(graph, 1., 'c')
    graph[4][5]['c'] = 1e-16
    from graph_tiger.indices import resistance_estimates

    args = dict(edge_fields=fields, edge_attributes={'c': 1.})
    links = [(0, 9), (0, 4)]
    gains = resistance_estimates(graph, links, seed=7, **args)
    assert np.allclose(gains['resistance'], [1e16, 4])
    assert math.isclose(gains['decrease'][0], 25e16) and 0 < gains['decrease'][1] < 165
    for edge, expected in zip(links, gains['decrease']):
        plan = {'actions': [dict(added=[edge], attributes=[{'c': 1.}])]}
        result = tiger.evaluate(graph, plan, metrics='resistance_decrease', edge_fields=fields)
        assert math.isclose(result.scores['resistance_decrease'], expected)
    # Each half has volume 8. The cut contributes 1e-16 * (1/8 + 1/8) to first order.
    gap = tiger.measure(graph, 'algebraic_connectivity', laplacian='normalized', edge_fields=fields)
    assert math.isclose(gap, 2.5e-17)
    for settings in [dict(screen=dict(method='probes', keep=1)), dict(update='low_rank')]:
        plan = tiger.optimize(graph, 'add_edge', 1, minimize=name, spend='exact', candidates=links,
                              numerics=settings, seed=7, **args)
        assert math.isclose(plan['after'], 165)
    for edges in [links, links[::-1]]:
        plan = tiger.optimize(graph, 'add_edge', 1, minimize=name, method='joint', spend='exact',
                              candidates=edges, edge_fields=fields, edge_attributes={'c': 1.}, seed=7)
        assert plan['metadata']['optimal'] and plan['actions'][0]['added'] == [(0, 9)]
        assert math.isclose(plan['after'], 165.)
        assert tiger.evaluate(graph, plan).scores[name] == plan['after']
    graph.add_edge(0, 4, c=1.)
    # A five-cycle with a path attached by the weak link.
    assert math.isclose(tiger.measure(graph, name, edge_fields=fields), 25e16)
    assert math.isclose(tiger.measure(graph, 'number_spanning_trees', edge_fields=fields), 5e-16)


def test_unresolved_modes():
    from unittest.mock import patch

    # A finite positive value can still be indistinguishable from the null mode.
    graph = nx.path_graph(4)
    for mode in [-1e-16, 0., 1e-16, np.nan]:
        with patch('graph_tiger._approximation.get_laplacian_spectrum', return_value=np.array([0., mode, 2., 3.])):
            with np.testing.assert_raises(ArithmeticError):
                tiger.optimize(graph, 'add_edge', 1, minimize='effective_resistance', method='joint', spend='exact')
            with np.testing.assert_raises(ArithmeticError):
                tiger.measure(graph, 'number_spanning_trees')


def test_weak_forests():
    from itertools import combinations

    # Two-component spanning forests separate s(n-s) pairs. Dividing their
    # weighted sum by the tree weight gives the Kirchhoff index.
    for n in range(4, 8):
        graph = nx.cycle_graph(n)
        graph.add_edge(0, 2)
        for u, v in graph.edges():
            graph[u][v]['c'] = (u + v + 1) * (1e-18 if v == n - 1 else 1.)
        totals = {1: 0., 2: 0.}
        for count in totals:
            for edges in combinations(graph.edges, n - count):
                forest = nx.Graph()
                forest.add_nodes_from(graph)
                forest.add_edges_from(edges)
                if nx.number_connected_components(forest) == count:
                    size = len(nx.node_connected_component(forest, 0))
                    pairs = size * (n - size) if count == 2 else 1
                    totals[count] += pairs * math.prod(graph[u][v]['c'] for u, v in edges)
        other = nx.Graph()
        other.add_nodes_from(reversed(list(graph)))
        other.add_edges_from(graph.edges(data=True))
        for network in (graph, other):
            for name, value in [('effective_resistance', totals[2] / totals[1]), ('number_spanning_trees', totals[1])]:
                actual = tiger.measure(network, name, edge_fields={'conductance': 'c'})
                assert math.isclose(value, actual, rel_tol=1e-12)


def test_tree_product_range():
    name = 'number_spanning_trees'
    for weight in [4e102, 1e-100, 1.]:
        graph = nx.path_graph(4)
        nx.set_edge_attributes(graph, weight, 'c')
        for settings in [{}, dict(k=4)]:
            with np.errstate(over='raise'):
                value = tiger.measure(graph, name, edge_fields={'conductance': 'c'}, **settings)
            logged = tiger.measure(graph, name, log=True, edge_fields={'conductance': 'c'})
            assert math.isclose(value, weight ** 3) and math.isclose(value, math.exp(logged))


def test_spectral_permutations():
    from graph_tiger.indices import resistance_estimates

    # A wheel with a 99-node rim has two modes at the third-largest magnitude.
    for n, ranks in [(9, {2: 1, 3: 3}), (100, {3: 2, 4: 4}), (101, {4: 3, 5: 3})]:
        graph = nx.wheel_graph(n)
        other = nx.Graph()
        other.add_nodes_from(reversed(list(graph)))
        other.add_edges_from(graph.edges())
        for name in ('spectral_scaling', 'generalized_robustness_index'):
            for k, expected in ranks.items():
                values = [tiger.measure(g, name, k=k, diagnostics=True) for g in (graph, other)]
                assert values[0]['k'] == values[1]['k'] == expected
                assert np.isclose(values[0]['value'], values[1]['value'])
                assert np.isclose(tiger.evaluate(other, metrics={name: dict(k=k)}).scores[name],
                                  values[0]['value'])
        cycle = nx.cycle_graph(n)
        base, tied = [resistance_estimates(cycle, [(0, 2)], 5, 3, modes=i) for i in [0, 1]]
        assert np.isclose(base['total'], tied['total'])


def test_executed_rank():
    graph = nx.path_graph(5)
    name = 'effective_resistance'
    for metric, settings in [(name, dict(k=5)), (name, dict(probes=15, approximation='hutch++')),
                             (name, dict(rtol=.001)), ('average_vertex_betweenness', dict(k=5)),
                             ('alternative_betweenness', dict(node=0, k=1, q=10))]:
        plan = tiger.optimize(graph, 'add_edge', 1, minimize={metric: settings}, method='joint', spend='exact', seed=7)
        assert plan['metadata']['optimal'] and 'estimated_optimal' not in plan['metadata'], (metric, settings)
    # A full-rank request needs no second pass or shortlist, including for a floor.
    for method in ['ranked', 'joint']:
        plan = tiger.optimize(graph, 'add_edge', 2, minimize={name: dict(k=5)}, spend='exact', method=method,
                              floors={'natural_connectivity': 0} if method == 'joint' else None,
                              measure_options={'natural_connectivity': dict(k=5)} if method == 'joint' else None,
                              numerics=dict(verify='exact', keep=1))
        assert plan['spent'] == 2 and not plan['metadata']['screened_out']
        assert plan['metadata']['optimal'] == (method == 'joint')
    # A partial floor affects the proof even when the objective is exact.
    for k in (3, 5):
        plan = tiger.optimize(graph, 'add_edge', 1, maximize='reachable_pairs', method='joint', spend='exact',
                              measure_options={name: dict(k=k)}, floors={name: 0})
        assert plan['metadata']['optimal'] == (k == 5)


def test_registry_defaults():
    from graph_tiger._approximation import APPROXIMATIONS
    from graph_tiger.measures import measures

    graph = nx.watts_strogatz_graph(50, 6, .3, seed=9)
    for name, entry in APPROXIMATIONS.items():
        k = entry['default_k']
        assert k == math.inf
        value = tiger.measure(graph, name)
        assert np.isclose(value, measures[name](graph, k=k, raw=True))
        reverse = nx.Graph()
        reverse.add_nodes_from(reversed(list(graph)))
        reverse.add_edges_from(graph.edges())
        for network in (graph, reverse):
            for method in entry['methods']:
                if method == 'hutchinson':
                    continue  # No exact rank for random signs alone.
                settings = dict(approximation=method)
                if method != 'hutch++':
                    settings['k'] = np.int64(len(graph))
                if method != 'spectral':
                    settings['probes'] = 3 * len(graph)
                if name == 'number_spanning_trees':
                    settings['log'] = True
                report = tiger.measure(network, name, diagnostics=True, **settings)
                assert report['exact']
                expected = math.log(value) if settings.get('log') else value
                assert np.isclose(report['value'], expected), (name, settings)
                result = tiger.evaluate(network, metrics={name: settings})
                assert np.isclose(result.scores[name], expected) and not result['cases'][0]['estimated']
        assert np.isclose(value, tiger.evaluate(graph, metrics=name).scores[name])
        assert np.isclose(value, run_measure(graph, name, raw=True, k=np.inf))
        if 'legacy_k' in entry:
            assert np.isclose(measures[name](graph, raw=True), tiger.measure(graph, name, k=entry['legacy_k']))


def test_edge_attribute_scope():
    import warnings

    graph = nx.cycle_graph(6)
    nx.set_edge_attributes(graph, 1., 's')
    args = dict(edge_fields={'strength': 's'}, edge_attributes={'s': 1.})
    with np.testing.assert_raises_regex(ValueError, 'edge_attributes'):
        tiger.simulate(graph, 'attack', attack='degree', steps=2, trial_seed=7, **args)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', FutureWarning)
        tiger.evaluate(graph, timeline=[tiger.attack('degree', 2)], trial_seed=7, **args)
        tiger.optimize(graph, 'remove_edge', 1, minimize='reachable_pairs', **args)
        assert sum(w.category is FutureWarning and 'edge_attributes' in str(w.message) for w in caught) == 2
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        tiger.evaluate(graph, timeline=[tiger.attack('degree', 1), tiger.defend('add_edge_random', 1)],
                       trial_seed=7, **args)
        plan = tiger.optimize(graph, 'add_edge', 1, minimize='diameter', **args)
        tiger.evaluate(graph, plan)


def main():
    test_weak_links()
    test_unresolved_modes()
    test_weak_forests()
    test_tree_product_range()
    test_spectral_permutations()
    test_executed_rank()
    test_registry_defaults()
    test_edge_attribute_scope()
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
