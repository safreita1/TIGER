"""Generate small experiments with independent answers and reproducible counterexamples."""

from fractions import Fraction
import json
import math
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory

import networkx as nx
import numpy as np

import graph_tiger as tiger
from graph_tiger.attacks import run_attack_method
from graph_tiger.defenses import run_defense_method
from graph_tiger.service import delivery

from .cases import draws, run_case


def networks(seed, extra):
    axes = [(False, True), ('path', 'star', 'cycle', 'clique', 'split', 'random'),
            (3, 4, 5, 6), ('integer', 'decimal', 'fraction'), (1, 10), (False, True)]
    for child, (directed, shape, n, unit, factor, reverse) in draws(axes, seed, extra):
        rng = Random(child)
        if shape == 'random':
            graph = nx.gnp_random_graph(n, .45, directed=directed, seed=child)
        elif shape == 'split':
            graph = nx.path_graph(n)
            graph.remove_edge(n//2 - 1, n//2)
        else:
            graph = {'path': nx.path_graph, 'star': nx.star_graph, 'clique': nx.complete_graph,
                     'cycle': nx.cycle_graph}[shape](n - 1 if shape == 'star' else n)
        edges = [[v, u] if reverse else [u, v] for u, v in graph.edges]
        yield dict(seed=child, n=n, directed=directed, unit=unit, factor=factor,
                   edges=[edge + [rng.randrange(1, 5)] for edge in edges])


def network(case):
    graph = nx.DiGraph() if case['directed'] else nx.Graph()
    graph.add_nodes_from(range(case['n']))
    graph.add_weighted_edges_from(case['edges'], weight='units')
    return graph


def check_properties(case):
    original = network(case)
    graph = original.copy()
    factor = case['factor']
    scale = Fraction(factor, 10 if case['unit'] != 'integer' else 1)
    for _, _, data in graph.edges(data=True):
        weight = scale * data['units']
        data['w'] = float(weight) if case['unit'] == 'decimal' else weight if case['unit'] == 'fraction' else int(weight)
    before = graph.copy()
    fields = dict(strength='w', distance='w', conductance='w')
    opts = dict(edge_fields=fields)
    n = len(graph)
    expected = {v: float(d * scale) for v, d in original.degree(weight='units')}
    values = tiger.measure(graph, 'weighted_degree', **opts)
    assert values == expected, (expected, values)
    best = max(expected, key=expected.get)
    for policy in (run_attack_method, run_defense_method):
        chosen = policy(graph, 'weighted_degree', 1, **opts)
        assert chosen == [best], ([best], chosen)
    # Compare the chosen intervention as well as the reported score across representations.
    if case['unit'] == 'decimal':
        alternative = graph.copy()
        for _, _, data in alternative.edges(data=True):
            data['w'] = scale * data['units']
        settings = dict(method='joint', seed=case['seed'], maximize='reachable_pairs', **opts,
                        timeline=[tiger.decision(), tiger.attack('weighted_degree')])
        plan = tiger.optimize(graph, 'protect_node', 1, **settings)
        second = tiger.optimize(alternative, 'protect_node', 1, **settings)
        assert plan['actions'] == second['actions'], (plan['actions'], second['actions'])
        score = tiger.evaluate(alternative, plan).scores['reachable_pairs']
        assert plan['after'] == second['after'] == score, (plan['after'], second['after'], score)
    if graph.is_directed():
        incoming = tiger.measure(graph, 'weighted_degree', direction='in', **opts)
        outgoing = tiger.measure(graph.reverse(), 'weighted_degree', direction='out', **opts)
        assert incoming == outgoing, (incoming, outgoing)

    # Enumerate routes using the original integer units, independent of the weighted path solver.
    def cost(path):
        return sum(original[u][v]['units'] for u, v in zip(path, path[1:]))

    trips = [(u, v, 1) for u in graph for v in graph if u != v]
    paths = delivery(graph, trips, edge_fields={'distance': 'w'})['paths']
    reached = 0
    assert len(paths) == len(trips)
    for (u, v, _), path in zip(trips, paths):
        distance = min(map(cost, nx.all_simple_paths(original, u, v)), default=None)
        assert (cost(path) if path else None) == distance, (u, v, distance, path)
        reached += bool(path)
    pairs = reached if graph.is_directed() else reached // 2
    assert tiger.measure(graph, 'reachable_pairs') == pairs
    added = next(iter(nx.non_edges(graph)), None)
    if added:
        changed = graph.copy()
        changed.add_edge(*added, w=1)
        assert tiger.measure(changed, 'reachable_pairs') >= pairs
    if not graph.is_directed() and nx.is_connected(graph):
        # Dense Laplacian and the matrix-tree theorem on small integer networks.
        matrix = nx.to_numpy_array(original, weight='units')
        laplacian = np.diag(matrix.sum(axis=1)) - matrix
        trees = round(np.linalg.det(laplacian[1:, 1:])) * float(scale)**(n-1)
        resistance = n * np.trace(np.linalg.pinv(laplacian)) / float(scale)
        targets = dict(algebraic_connectivity=np.linalg.eigvalsh(laplacian)[1] * float(scale),
                       number_spanning_trees=trees, effective_resistance=resistance)
        scores = tiger.evaluate(graph, metrics=list(targets), **opts).scores
        for name, target in targets.items():
            assert math.isclose(scores[name], target, rel_tol=1e-8), (name, target, scores[name])
        if added:
            assert tiger.measure(changed, 'algebraic_connectivity', **opts) + 1e-10 >= targets['algebraic_connectivity']
            assert tiger.measure(changed, 'effective_resistance', **opts) <= resistance + 1e-10
    assert nx.utils.graphs_equal(graph, before)


def check_sequence(case):
    graph = network(case)
    original = graph.copy()
    current = graph.copy()
    model = case['model']
    # At probabilities zero and one the full trajectory has an independent set-based solution.
    events = [tiger.start(model, infected=[0], b=1, d=1)]
    infected, recovered, protected = {0}, set(), set()
    expected = []

    def snapshot(failed=(), blocked=()):
        pairs = sum(len(nx.descendants(current, v)) for v in current)
        scores = dict(reachable_pairs=pairs if current.is_directed() else pairs // 2,
                      infected_count=len(infected), recovered_count=len(recovered))
        expected.append((current.copy(), scores, list(failed), list(blocked)))

    snapshot()
    for operation, index in case['events']:
        if operation == 'advance':
            events.append(tiger.advance(index))
            for _ in range(index):
                new = {v for u in infected for v in current[u]} - infected - recovered
                if model == 'SIR':
                    recovered.update(infected)
                infected = new
                snapshot()
        elif operation == 'protect':
            candidates = [v for v in current if v not in protected]
            if candidates:
                target = max(candidates, key=current.degree(weight='units').__getitem__)
                events.append(tiger.defend('weighted_degree'))
                protected.add(target)
                snapshot()
        elif operation in ('attack', 'failure') and len(current) > 1:
            target = max(current, key=current.degree(weight='units').__getitem__)
            if operation == 'failure':
                target = list(current)[index % len(current)]
                events.append(dict(remove_nodes=[target]))
            else:
                events.append(tiger.attack('weighted_degree'))
            if target in protected:
                snapshot(blocked=[target])
            else:
                current.remove_node(target)
                infected.discard(target)
                recovered.discard(target)
                snapshot(failed=[target])
        elif operation == 'rewire' and current.size():
            # Only use previously absent links. A failed link is unavailable until repaired.
            links = sorted(edge for edge in nx.non_edges(current) if not graph.has_edge(*edge))
            if links:
                old = list(current.edges)[index % current.size()]
                new = links[index % len(links)]
                events.append(dict(actions=[dict(removed=[old], added=[new], attributes=[dict(units=2)])]))
                current.remove_edge(*old)
                current.add_edge(*new, units=2)
                snapshot()
    args = dict(timeline=events, seed=case['seed'], edge_fields={'strength': 'units'},
                metrics=['infected_count', 'recovered_count', 'reachable_pairs'])
    report = tiger.evaluate(graph, trace='both', **args)
    history = report.history()
    assert len(history) == len(expected), (len(expected), len(history))
    for i, (row, (target, scores, failed, blocked)) in enumerate(zip(history, expected)):
        assert nx.utils.graphs_equal(target, row['graph']), (i, list(target.edges), list(row['graph'].edges))
        assert row['scores'] == scores, (i, scores, row['scores'])
        assert row['failed'] == failed and row['blocked'] == blocked, (i, failed, blocked, row)
    assert report.scores == tiger.evaluate(graph, **args).scores
    assert nx.utils.graphs_equal(graph, original)


def sequences(seed, extra):
    for case in networks(seed, extra):
        rng = Random(case['seed'])
        steps = ['protect', 'advance', 'failure', 'rewire', 'attack', 'advance']
        rng.shuffle(steps)
        steps.extend(rng.choices(steps, k=6 if extra else 2))
        steps.append('advance')
        case.update(model=rng.choice(('SIR', 'SIS')), events=[[op, rng.randint(1, 3)] for op in steps])
        yield case


def test_generated_properties():
    for case in networks(17, 0):
        run_case(check_properties, case)


def test_state_sequences():
    for case in sequences(29, 0):
        run_case(check_sequence, case)


def replay(path):
    from .test_interactions import check_threshold_case

    record = json.loads(Path(path).read_text(encoding='utf8'))
    checks = {check.__name__: check for check in (check_properties, check_sequence, check_threshold_case)}
    for key in ('reduced', 'original'):
        checks[record['check']](record[key])


def test_invalid_sequences():
    graph = nx.path_graph(4)
    original = graph.copy()
    start = tiger.start('SIR', infected=[0], b=1, d=1)
    for events in ([tiger.advance(1)], [start, start], [start, dict(remove_nodes=[99])],
                   [start, tiger.advance(-1)], [start, dict(actions=[dict(added=[(0, 1)])])]):
        with np.testing.assert_raises((ValueError, TypeError)):
            tiger.evaluate(graph, timeline=events)
        assert nx.utils.graphs_equal(graph, original)


def test_failure_replay():
    def wrong(case):
        assert [0, 1, 1] not in case['edges'], 'wrong answer'

    with TemporaryDirectory() as folder:
        case = dict(seed=0, events=['irrelevant'], edges=[[0, 1, 1], [1, 2, 2]])
        with np.testing.assert_raises(AssertionError):
            run_case(wrong, case, folder)
        data = json.loads(Path(folder, 'wrong-0.json').read_text(encoding='utf8'))
        assert data['original'] == case
        assert data['reduced'] == dict(seed=0, events=[], edges=[[0, 1, 1]])
        assert 'wrong answer' in data['detail']
    for path in sorted((Path(__file__).parents[1] / 'fixtures' / 'counterexamples').glob('*.json')):
        replay(path)


def main():
    if len(sys.argv) == 2:
        replay(sys.argv[1])
        return
    extra, seed = (int(sys.argv[1]), int(sys.argv[2]) % 2**31) if len(sys.argv) > 1 else (0, 17)
    for generate, check in [(networks, check_properties), (sequences, check_sequence)]:
        for i, case in enumerate(generate(seed, extra), 1):
            run_case(check, case)
        print(check.__name__, i, 'cases passed with seed', seed)
    test_invalid_sequences()
    test_failure_replay()


if __name__ == '__main__':
    main()
