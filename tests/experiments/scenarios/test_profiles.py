"""Exercise mapped fields together across file input, interventions and processes."""

import math

import networkx as nx
import numpy as np
import pytest

from graph_tiger.evaluation import evaluate
from graph_tiger.measures import get_measures
from .profiles import check_profile, network, profiles, reference


def test_graphml_round_trip():
    for index in range(len(profiles)):
        graph, fields, seed = network(index)
        loaded = nx.parse_graphml('\n'.join(nx.generate_graphml(graph)))
        assert list(loaded) == list(graph)
        for u, v in graph.edges:
            assert loaded[u][v] == graph[u][v]
        for mapping in [{}, fields]:
            expected = reference(graph, mapping)
            assert set(get_measures()) == set(expected)
            actual = evaluate(loaded, metrics=get_measures(), edge_fields=mapping, seed=seed)['scores']
            assert actual == pytest.approx(expected, abs=1e-8, rel=1e-7), index


def test_bipartite_reference():
    # A swap can remove the last odd cycle. Other scores remain available.
    graph = nx.cycle_graph(6)
    with np.errstate(divide='raise', invalid='raise'):
        scores = reference(graph, {})
    assert scores['spectral_scaling'] is scores['generalized_robustness_index'] is None
    assert math.isclose(scores['algebraic_connectivity'], 1)


def test_invalid_fields_before_scoring():
    graph, fields, _ = network(0)
    u, v = next(iter(graph.edges))
    for role, key in fields.items():
        invalid = [None, -1, np.nan, np.inf, 'unknown', True]
        if role not in ['strength', 'probability', 'capacity']:
            invalid.append(0)
        if role in ['probability', 'cost']:
            invalid.append(1.1)
        for value in invalid:
            damaged = graph.copy()
            if value is None:
                del damaged[u][v][key]
            else:
                damaged[u][v][key] = value
            with pytest.raises(ValueError):
                evaluate(damaged, metrics='reachable_pairs', edge_fields=fields)


def check_timeline(graph, fields, seed, source, target, start, metrics):
    model = start['start']
    edge = next(iter(graph.edges(source)))
    events = [dict(defense='id_node'), dict(attack='id_node'), start, dict(advance=1),
              dict(remove_edges=[edge]), dict(attack='ib_edge')]
    if model in ['coupled', 'local_load_sharing']:
        events.append(dict(remove_nodes=[source]))
    events.append(dict(advance=2))
    report = evaluate(graph, scenarios=dict(timeline=events), edge_fields=fields, seed=seed,
                      metrics=['reachable_pairs', 'largest_connected_component', 'component_count'] + metrics,
                      trace='graph')
    trace = report['cases'][0]['trace']
    assert len(trace[1]['blocked']) == 1 and not trace[1]['failed']
    final = trace[-1]['graph']
    sizes = [len(c) for c in nx.connected_components(final)]
    scores = report['scores']
    assert scores['reachable_pairs'] == sum(n * (n - 1) // 2 for n in sizes)
    assert scores['largest_connected_component'] == max(sizes, default=0)
    assert scores['component_count'] == len(sizes)
    if model == 'coupled':
        blocked = source in trace[-3]['blocked']
        assert (source in final) == (target in final) == blocked
        return blocked
    if model == 'local_load_sharing':
        load = sum(d for _, d in graph.degree(weight=fields['strength']))
        assert math.isclose(sum(scores[key] for key in metrics), load)
    elif model == 'crucitti':
        assert math.isfinite(scores['network_efficiency']) and scores['network_efficiency'] >= 0
    elif metrics:
        assert 0 <= scores[metrics[0]] <= len(graph)


def test_weighted_timelines():
    outcomes = set()
    for index in range(len(profiles)):
        graph, fields, seed = network(index)
        original = graph.copy()
        nodes = list(graph)
        source = nodes[index % len(nodes)]
        target = nodes[(index + len(nodes) // 2) % len(nodes)]
        processes = [
            (dict(start='SIS', infected=[source], d=.2), ['peak_infected']),
            (dict(start='SIR', infected=[source], d=.2), ['peak_infected']),
            (dict(start='independent_cascade', seeds=[source]), ['active_count']),
            (dict(start='linear_threshold', seeds=[source], threshold=.4), ['active_count']),
            (dict(start='voter', initial_state={v: int(v == source) for v in graph}), ['active_count']),
            (dict(start='competitive_cascade', message_seeds={1: [source], 2: [target]},
                  tracked_state=1), ['active_count']),
            (dict(start='motter_lai', r=.2), []),
            (dict(start='crucitti', r=.2), ['network_efficiency']),
            (dict(start='local_load_sharing', r=.2), ['served_load', 'lost_load', 'pending_load']),
            (dict(start='coupled', dependencies=[dict(target=target, providers=[source], delay=1)]), [])
        ]
        for start, metrics in processes:
            blocked = check_timeline(graph, fields, seed, source, target, start, metrics)
            if start['start'] == 'coupled':
                outcomes.add(blocked)
            assert nx.utils.graphs_equal(original, graph)
    assert outcomes == {True, False}


def test_complete_profile():
    # Keep the complete workflow in PR checks. The nightly study varies all inputs.
    pairs, configurations = check_profile(0)
    assert pairs == 324 and configurations == 15


def main():
    test_graphml_round_trip()
    test_bipartite_reference()
    test_invalid_fields_before_scoring()
    test_weighted_timelines()
    test_complete_profile()


if __name__ == '__main__':
    main()
