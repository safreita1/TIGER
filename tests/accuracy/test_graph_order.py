"""Independent spectral references for deletion, isolation and repeated edits."""

import math

import networkx as nx
import numpy as np
from scipy.linalg import expm

from graph_tiger.evaluation import evaluate
from graph_tiger.measures import run_measure
from graph_tiger.optimization import optimize
from .test_objectives import actions


def spectral_reference(graph, weight=None):
    n = len(graph)
    a = nx.to_numpy_array(graph, weight=weight)
    lap = np.diag(a.sum(1)) - a
    values = np.linalg.eigvalsh(a)
    connected = n > 0 and nx.is_connected(graph)
    # Shift the known constant mode to 1 instead of estimating the numerical rank.
    resistance = n * (np.trace(np.linalg.inv(lap + 1 / n)) - 1) if connected else (np.inf if n else 0.)
    return dict(spectral_radius=values[-1] if n else 0.,
                spectral_gap=values[-1] - values[-2] if n > 1 else 0.,
                natural_connectivity=np.log(np.trace(expm(a)) / n) if n else 0.,
                algebraic_connectivity=np.linalg.eigvalsh(lap)[1] if connected and n > 1 else 0.,
                effective_resistance=resistance,
                number_spanning_trees=np.linalg.det(lap[:-1, :-1]) if connected else 0.)


def check(graph, remaining, **options):
    expected = spectral_reference(remaining)
    result = evaluate(graph, metrics=list(expected), **options)
    assert result['cases'][0]['observed_nodes'] == len(remaining)
    for name, value in expected.items():
        np.testing.assert_allclose(result['scores'][name], value, rtol=1e-9, atol=1e-10,
                                   err_msg=f'{graph.name} {options} {name}')


def test_deletion_isolation_and_projection():
    # All unlabeled simple graphs through order six, including disconnected inputs.
    for graph in nx.graph_atlas_g():
        if len(graph) > 6:
            continue
        check(graph, graph)
        for v in graph:
            remaining = graph.copy()
            remaining.remove_node(v)
            case = {'remove_nodes': [v]}
            check(graph, remaining, scenarios=case)
            if remaining and not nx.is_connected(remaining):
                component = max(nx.connected_components(remaining), key=len)
                check(graph, remaining.subgraph(component), scenarios=case, disconnected='largest_component')
                with np.testing.assert_raises(ValueError):
                    evaluate(graph, metrics='effective_resistance', scenarios=case, disconnected='raise')
            isolated = graph.copy()
            incident = list(graph.edges(v))
            isolated.remove_edges_from(incident)
            check(graph, isolated, scenarios={'remove_edges': incident})


def test_normalization_and_large_orders():
    for n in (5, 6, 99, 100, 101):
        graph = nx.complete_graph(n)
        scores = evaluate(graph, metrics=['effective_resistance', 'number_spanning_trees',
                                          'natural_connectivity', 'spectral_gap'],
                          measure_options={'number_spanning_trees': dict(log=True)})['scores']
        total = scores['effective_resistance']
        np.testing.assert_allclose(total, n - 1)
        np.testing.assert_allclose(total / math.comb(n, 2), 2 / n)
        np.testing.assert_allclose(scores['number_spanning_trees'], (n - 2) * math.log(n))
        np.testing.assert_allclose(scores['natural_connectivity'],
                                   np.log((np.exp(n - 1) + (n - 1) / np.e) / n))
        np.testing.assert_allclose(scores['spectral_gap'], n)
        path = nx.path_graph(n)
        np.testing.assert_allclose(spectral_reference(path)['effective_resistance'], n * (n**2 - 1) / 6)
        for graph in [path, nx.cycle_graph(n), nx.star_graph(n - 1)]:
            check(graph, graph)
    for graph in (nx.grid_2d_graph(3, 4), nx.barbell_graph(4, 2), nx.random_regular_graph(3, 10, seed=6)):
        bridges = set(nx.bridges(graph))
        for i, (u, v) in enumerate(graph.edges):
            graph[u][v]['w'] = 1e-5 if (u, v) in bridges or (v, u) in bridges else 1 + i % 3
        fields = {'strength': 'w', 'conductance': 'w'}
        expected = spectral_reference(graph, 'w')
        result = evaluate(graph, metrics=list(expected), edge_fields=fields)
        for name, value in expected.items():
            raw = run_measure(graph, name, edge_fields=fields, raw=True)
            np.testing.assert_allclose([raw, result['scores'][name]], value, rtol=1e-7, atol=1e-10)


def test_two_step_spectral_searches():
    # Rebuild the entire legal pool on the actual first successor, including ties.
    graph = nx.circular_ladder_graph(3)
    cache = {}

    def candidates(current, kind):
        key = tuple(current), frozenset(current.edges), kind
        if key not in cache:
            choices = []
            for name, removed, old, new in actions(current):
                if kind != name:
                    continue
                changed = current.copy()
                changed.remove_nodes_from(removed)
                changed.remove_edges_from(old)
                changed.add_edges_from(new)
                if nx.is_connected(changed):
                    choices.append(spectral_reference(changed))
            cache[key] = choices
        return cache[key]

    for kind in ('add_edge', 'remove_edge', 'remove_node', 'replacement', 'fixed_endpoint', 'degree_preserving'):
        mode = kind if kind in ('replacement', 'fixed_endpoint', 'degree_preserving') else None
        for name in spectral_reference(graph):
            for direction, best in [('minimize', min), ('maximize', max)]:
                plan = optimize(graph, 'rewire_edge' if mode else kind, 2, name, direction, mode=mode,
                                budget_unit='swaps' if mode == 'degree_preserving' else 'replacements',
                                spend='exact', seed=42, connectivity='require')
                current = graph.copy()
                assert plan['spent'] == len(plan['actions']) == 2
                for change in plan['actions']:
                    score = best(row[name] for row in candidates(current, kind))
                    current.remove_nodes_from(change.get('removed_nodes', []))
                    current.remove_edges_from(change.get('removed', []))
                    current.add_edges_from(change.get('added', []))
                    np.testing.assert_allclose(spectral_reference(current)[name], score, atol=1e-10, rtol=1e-9)
                np.testing.assert_allclose(plan['after'], score, atol=1e-10, rtol=1e-9)
    assert nx.utils.graphs_equal(graph, nx.circular_ladder_graph(3))


def main():
    test_deletion_isolation_and_projection()
    test_normalization_and_large_orders()
    test_two_step_spectral_searches()


if __name__ == '__main__':
    main()
