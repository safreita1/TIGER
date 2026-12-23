"""Cross-check public trace estimates with dense matrix calculations."""

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.indices import resistance_estimates
from graph_tiger.measures import run_measure


def test_resistance_trace():
    graph = nx.path_graph(7)
    inverse = np.linalg.pinv(nx.laplacian_matrix(graph).toarray())
    for modes in [0, 2, 6]:
        settings = dict(probes=31, seed=7)
        reference = resistance_estimates(graph, [], modes=modes, **settings)
        if modes:
            settings['k'] = modes + 1
        result = tiger.measure(graph, 'effective_resistance', diagnostics=True, **settings)
        # Pre-registry plans used the paired vertex/edge stream, even for a total alone.
        options = {key: value for key, value in settings.items() if key != 'seed'}
        plan = tiger.optimize(graph, 'add_edge', 0, minimize={'score': dict(measure='effective_resistance',
                                                                           **options)}, seed=7)
        del plan['metadata']['probe_stream']
        assert np.isclose(tiger.evaluate(graph, plan, trial_seed=7).scores['score'], reference['total'])
        assert result['approximation'] == ('deflation' if modes else 'hutchinson')
        if modes == 6:
            assert np.isclose(result['value'], 7 * np.trace(inverse))
            assert np.isclose(result['standard_error'], 0)


def test_triangle_example():
    # Section 5.5. The exact trace of A² is twice the sum of squared edge weights.
    from graph_tiger._approximation import _trace

    matrix = np.array([[0., 1., 2.], [1., 0., 1.], [2., 1., 0.]])
    square = matrix @ matrix
    values, vectors = np.linalg.eigh(square)
    assert np.trace(square) == 12
    assert round(sum(values[1:]), 4) == 11.4641
    for rank, value, error in [(0, 11.9485, .0635), (2, 12.0025, .0048)]:
        basis = vectors[:, -rank:] if rank else None
        known = sum(values[-rank:]) if rank else 0.
        mean, sd = _trace(square.dot, 3, np.random.default_rng(7), 8854, basis=basis, known=known)
        assert round(mean, 4) == value
        assert round(sd / np.sqrt(8854), 4) == error

    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 1), (0, 2, 2), (1, 2, 1)])
    settings = dict(edge_fields=dict(strength='weight', conductance='weight'), diagnostics=True)
    result = tiger.measure(graph, 'natural_connectivity', k=1, **settings)
    assert np.isclose(np.exp(result['value']) * 3, 15.3644, atol=.00005)
    assert round(result['relative_error_bound'], 4) == .0589
    score = tiger.measure(graph, 'effective_resistance', rtol=.05, **settings)
    assert np.isclose(score['value'], 1.6) and score['k'] == 3
    for name in ('natural_connectivity', 'effective_resistance'):
        report = tiger.measure(graph, name, approximation='hutchinson', seed=7, rtol=.05, confidence=.95, **settings)
        assert report['probes'] == 8854 and report['relative_error_bound'] <= .05
        assert report['error_target'] == ('value' if name == 'effective_resistance' else 'exponential_sum')


def test_dense_trace_references():
    # Build all three matrix functions independently. Reconstruct the sample and
    # each projected quadratic form without any TIGER solver or trace helper.
    from scipy.linalg import expm

    graph = nx.path_graph(8)
    graph.add_edge(0, 4)
    for i, (u, v) in enumerate(graph.edges):
        graph[u][v]['flow'] = (i + 2) / 8.
        graph[u][v]['g'] = (i + 2) / 3.
    fields = dict(strength='flow', conductance='g')
    n = len(graph)
    adjacency = nx.to_numpy_array(graph, weight='flow')
    lap = nx.laplacian_matrix(graph, weight='g').toarray()
    eigenvalues, vectors = np.linalg.eigh(lap)
    scale = lap.diagonal().max()
    log_matrix = (vectors[:, 1:] * np.log(eigenvalues[1:] / scale)) @ vectors[:, 1:].T
    exponential = expm(adjacency)
    for name, matrix in [('effective_resistance', np.linalg.pinv(lap)),
                         ('natural_connectivity', exponential), ('number_spanning_trees', log_matrix)]:
        options = dict(log=True) if name == 'number_spanning_trees' else {}
        for method in ('hutchinson', 'deflation', 'hutch++'):
            rng = np.random.default_rng(12)
            samples = 12
            extra = {}
            projector = np.eye(n)
            if method == 'deflation':
                extra['k'] = 3
                basis = np.linalg.eigh(adjacency)[1][:, -3:] if name == 'natural_connectivity' else vectors[:, 1:3]
                projector -= basis @ basis.T
            if method == 'hutch++':
                samples = 4
                sketch = matrix @ rng.choice([-1., 1.], (n, 4))
                assert np.linalg.matrix_rank(sketch) == 4
                projector -= sketch @ np.linalg.pinv(sketch)
            signs = rng.choice([-1., 1.], (samples, n))
            captured = np.trace(matrix @ (np.eye(n) - projector))
            values = captured + np.diag(signs @ projector @ matrix @ projector @ signs.T)
            mean, sd = values.mean(), values.std(ddof=1)
            if name == 'natural_connectivity':
                mean, sd = np.log(mean / n), sd / mean
            elif name == 'effective_resistance':
                mean, sd = n * mean, n * sd
            else:
                mean += (n - 1) * np.log(scale) - np.log(n)
            settings = dict(approximation=method, probes=12, seed=12, edge_fields=fields, **options, **extra)
            report = tiger.measure(graph, name, diagnostics=True, **settings)
            assert np.isclose(report['value'], mean), (name, method, report, mean)
            assert np.isclose(report['standard_deviation'], sd)
            assert np.isclose(report['standard_error'], sd / np.sqrt(samples))
            assert report['probes'] == 12 and report['samples'] == samples
            assert report['confidence'] is None
            assert np.isclose(run_measure(graph, name, raw=True, **settings), mean)
            assert run_measure(graph, name, **settings) == round(mean, 2)


def test_spectral_bounds():
    for n in (7, 99, 100, 101):
        graph = nx.path_graph(n)
        values = 2 * np.cos(np.pi * np.arange(1, n + 1) / (n + 1))
        for name, exact in [('natural_connectivity', np.exp(values).mean()),
                            ('effective_resistance', n * (n ** 2 - 1) / 6)]:
            for options in [dict(k=3), dict(rtol=.15), dict(k=n)]:
                report = tiger.measure(graph, name, approximation='spectral', diagnostics=True, **options)
                actual = report['value'] if name == 'effective_resistance' else np.exp(report['value'])
                bound = report['relative_error_bound']
                assert abs(actual / exact - 1) <= bound + 1e-9
                assert bound <= options.get('rtol', 1)
                assert report['k'] <= n and not report['probes']
        for name in ('effective_resistance', 'natural_connectivity'):
            settings = dict(approximation='deflation', k=3, probes=18, seed=10)
            assert np.isclose(tiger.measure(graph, name, **settings), tiger.measure(graph, name, **settings))


def test_approximation_replay():
    graph = nx.cycle_graph(6)
    before = nx.to_dict_of_dicts(graph)
    for name in ('natural_connectivity', 'effective_resistance', 'number_spanning_trees'):
        for method, options in [('spectral', dict(k=3)), ('hutchinson', dict(probes=9)),
                                ('deflation', dict(k=3, probes=9)), ('hutch++', dict(probes=9))]:
            options['approximation'] = method
            if name == 'number_spanning_trees':
                options['log'] = True
            metrics = {name: options}
            expected = tiger.measure(graph, name, seed=7, **options)
            score = tiger.evaluate(graph, metrics=metrics, trial_seed=7).scores[name]
            assert np.isclose(score, expected)
            for model in ['attack', 'defense', 'motter_lai', 'local_load_sharing']:
                settings = dict(k_a=0) if model in ('motter_lai', 'local_load_sharing') else {}
                sim = tiger.simulate(graph, model, runs=1, steps=0, raw=True, trial_seed=7,
                                     robust_measure=name, measure_options=metrics, **settings)
                assert np.isclose(sim['curve'][0], expected), (model, method, name)
            events = [tiger.attack('random_edge', 1), tiger.start('SIR'), tiger.advance(1)]
            outcome = tiger.evaluate(graph, metrics=metrics, trial_seed=7, timeline=events, trace='graph')
            assert np.isclose(outcome.scores[name], tiger.measure(outcome.graph(), name, seed=7, **options))
            plan = tiger.optimize(graph, 'add_edge', 1, maximize=metrics, seed=11, spend='exact')
            replay = tiger.evaluate(graph, plan, metrics=name)
            assert np.isclose(plan['after'], replay.scores[name])
            candidates = [tiger.evaluate(graph, dict(actions=[dict(added=[edge])]), metrics=metrics, seed=11)
                          for edge in nx.non_edges(graph)]
            assert np.isclose(plan['after'], max(result.scores[name] for result in candidates))
    assert nx.to_dict_of_dicts(graph) == before


def test_trace_boundaries():
    graph = nx.path_graph(5)
    name = 'effective_resistance'
    for options in [dict(probes=True), dict(probes=0), dict(approximation='other'),
                    dict(approximation='hutch++', probes=2), dict(approximation='deflation'),
                    dict(approximation='hutchinson', k=2), dict(approximation='spectral'),
                    dict(approximation='spectral', probes=30, k=2), dict(probes=30, rtol=.1),
                    dict(confidence=.5), dict(rtol=np.nan), dict(confidence=1, probes=10),
                    dict(probes=1, confidence=0), dict(rtol=False), dict(k=1, probes=3),
                    dict(lanczos_steps=3, probes=4), dict(probes=1, source=1, target=2)]:
        with np.testing.assert_raises((ValueError, TypeError)):
            tiger.measure(graph, name, **options)
        with np.testing.assert_raises((ValueError, TypeError)):
            tiger.evaluate(graph, metrics={name: options})
    for key, options in [('number_spanning_trees', dict(probes=10)),
                         ('number_spanning_trees', dict(log=True, rtol=.2)),
                         ('natural_connectivity', dict(probes=12, lanczos_steps=0)),
                         ('spectral_radius', dict(probes=10)), ('spectral_scaling', dict(probes=20))]:
        with np.testing.assert_raises((ValueError, TypeError)):
            tiger.measure(graph, key, **options)
    with np.testing.assert_raises(ValueError):
        tiger.measure(graph, name, probes=30, backend='gpu')
    with np.testing.assert_raises(ValueError):
        tiger.measure(graph.to_directed(), 'number_spanning_trees', log=True, root=0, probes=3)
    for diagnostics in [True, np.bool_(True)]:
        with np.testing.assert_raises(ValueError):
            tiger.evaluate(graph, metrics={name: dict(probes=30, diagnostics=diagnostics)})
    for n in (0, 1, 3):
        empty = nx.empty_graph(n)
        for key, options in [(name, {}), (name, dict(normalized=True)), ('natural_connectivity', {}),
                             ('number_spanning_trees', dict(log=True))]:
            expected = tiger.measure(empty, key, **options)
            result = tiger.measure(empty, key, diagnostics=True, probes=8, seed=5, **options)
            assert result['value'] == expected
    assert tiger.measure(graph, name, probes=1, diagnostics=True)['standard_error'] is None
    report = tiger.measure(nx.path_graph(40), name, approximation='hutch++', rtol=.4, confidence=.9,
                           seed=2, diagnostics=True)
    assert report['relative_error_bound'] <= .4 and report['confidence'] == .9
    assert report['probes'] == 2 * report['sketch_rank'] + report['samples']


def test_trace_units_and_convergence():
    graph = nx.path_graph(7)
    for method in ('spectral', 'deflation', 'hutchinson', 'hutch++'):
        options = dict(approximation=method, seed=8, diagnostics=True)
        if method in ('spectral', 'deflation'):
            options.update(k=3)
        if method != 'spectral':
            options.update(probes=9)
        for name in ('number_spanning_trees', 'effective_resistance'):
            trees = name == 'number_spanning_trees'
            score = dict(normalized=True)
            if trees:
                score['log'] = True
            reference = tiger.measure(graph, name, **options, **score)
            for weight in [1e-120, 1e120]:
                nx.set_edge_attributes(graph, weight, 'g')
                units = dict(weight_unit=weight) if trees else {}
                report = tiger.measure(graph, name, edge_fields={'conductance': 'g'}, **score, **options, **units)
                for key in ['value', 'standard_error']:
                    if reference[key] is not None:
                        assert np.isclose(report[key] * (1 if trees else weight), reference[key], atol=1e-10)
    for n in (2, 3, 6):
        ring = nx.cycle_graph(n)
        expected = 0. if n == 2 else np.log(n)
        full = tiger.measure(ring, 'number_spanning_trees', log=True, k=n, probes=12, seed=7)
        assert np.isclose(full, expected)

    for name, options in [('natural_connectivity', {}), ('number_spanning_trees', dict(log=True))]:
        report = tiger.measure(graph, name, lanczos_steps=1, probes=10, seed=2, diagnostics=True, **options)
        assert report['step_limit_reached'] and report['max_steps_used'] == 1
    nx.set_edge_attributes(graph, 500., 'strength')
    state = np.random.get_state()
    settings = dict(edge_fields=dict(strength='strength'), normalized=True, weight_bound=500)
    exact = tiger.measure(graph, 'natural_connectivity', **settings)
    result = tiger.measure(graph, 'natural_connectivity', probes=10, k=7, seed=7, **settings)
    assert np.isfinite(result) and np.isclose(result, exact)
    assert np.array_equal(np.random.get_state()[1], state[1]) and np.random.get_state()[2:] == state[2:]


def test_approximate_search_uses_measured_scores():
    # The direction of an exact score cannot prove optimality for sampled scores.
    graph = nx.path_graph(5)
    for options in [dict(probes=8), dict(approximation='hutch++', probes=9), dict(rtol=.4)]:
        metrics = dict(natural_connectivity=options)
        plan = tiger.optimize(graph, 'add_edge', 1, minimize=metrics, seed=11)
        candidates = [tiger.evaluate(graph, metrics=metrics, seed=11).scores['natural_connectivity']]
        for edge in nx.non_edges(graph):
            score = tiger.evaluate(graph, dict(actions=[dict(added=[edge])]), metrics=metrics, seed=11)
            candidates.append(score.scores['natural_connectivity'])
        assert np.isclose(plan['after'], min(candidates))
        assert plan['metadata']['evaluations'] > 1


def main():
    test_resistance_trace()
    test_triangle_example()
    test_dense_trace_references()
    test_spectral_bounds()
    test_approximation_replay()
    test_trace_boundaries()
    test_trace_units_and_convergence()
    test_approximate_search_uses_measured_scores()


if __name__ == '__main__':
    main()
