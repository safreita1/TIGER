"""Exercise every policy pair against the registered measures on a small graph.

Run with python -m tests.experiments.scenarios.measure_matrix [workers] [timeline|native].
Each job runs one model with and without an explicit mapping of all seven roles.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import math
import sys

import networkx as nx

from graph_tiger.attacks import Attack, get_attack_category, get_attack_methods
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense, get_defense_methods
from graph_tiger.evaluation import evaluate
from graph_tiger.measures import get_measures, run_measure
from tests.experiments.scenarios.expert_review import processes


def fixture(weighted):
    graph = nx.circular_ladder_graph(5)
    fields = dict(distance='time', strength='flow', conductance='g', capacity='seats',
                  probability='p', efficiency='quality', cost='price')

    def link(u, v):
        i = 3 * min(u, v) + max(u, v)
        return dict(time=1 + i % 5, flow=1 + i % 4, g=1 + i % 3, seats=1 + i % 6,
                    p=(i % 5) / 4, quality=1 / (1 + i % 3), price=1 + i % 2, weight=99)

    for u, v in graph.edges:
        graph[u][v].update(link(u, v))
    return graph, fields if weighted else {}, link


def references(fields):
    options = {name: dict(normalized=True) for name in [
        'node_connectivity', 'edge_connectivity', 'diameter', 'average_distance',
        'average_inverse_distance', 'average_vertex_betweenness', 'average_edge_betweenness',
        'largest_connected_component', 'spectral_radius', 'natural_connectivity',
        'algebraic_connectivity', 'effective_resistance']}
    options['average_inverse_distance']['ideal_efficiency'] = 2
    if fields:
        options['average_clustering_coefficient'] = dict(normalized=True)
        for name in ['diameter', 'average_distance', 'average_clustering_coefficient',
                     'spectral_radius', 'natural_connectivity', 'algebraic_connectivity']:
            options[name]['weight_bound'] = 6
    return options


def expected(graph, fields):
    """Direct raw scores and independently calculated divisors for this snapshot."""
    n = len(graph)
    raw = {}
    for name in get_measures():
        if ((not n and name in ['node_connectivity', 'edge_connectivity'])
                or (name in ['diameter', 'average_distance'] and (not n or not nx.is_connected(graph)))):
            raw[name] = None
        else:
            raw[name] = run_measure(graph, name, edge_fields=fields, raw=True)
    b = 6 if fields else 1
    ref = math.log((math.exp((n - 1) * b) + (n - 1) * math.exp(-b)) / n) if n > 1 else 1
    divisors = dict(node_connectivity=max(1, n - 1), edge_connectivity=max(1, n - 1),
                    diameter=max(1, n - 1) * b, average_distance=(n + 1) * b / 3,
                    average_inverse_distance=2, average_vertex_betweenness=max(1, (n - 1) * (n - 2) / 2),
                    average_edge_betweenness=max(1, n * (n - 1) / 2), largest_connected_component=max(1, n),
                    spectral_radius=max(1, n - 1) * b, natural_connectivity=ref,
                    algebraic_connectivity=max(1, n) * b, effective_resistance=max(1, n * (n - 1) / 2))
    if fields:
        divisors['average_clustering_coefficient'] = b / max((d['flow'] for _, _, d in graph.edges(data=True)), default=1)
    scaled = {key: raw[key] / div if raw[key] is not None else None for key, div in divisors.items()}
    if n < 2:
        scaled.update(node_connectivity=0, edge_connectivity=0, effective_resistance=None)
    return raw, scaled


def compare(actual, target, context):
    assert actual == target or (actual is not None and target is not None
                                and math.isclose(actual, target, rel_tol=1e-7, abs_tol=1e-10)), (context, actual, target)


def starts(graph, weighted):
    cases = processes(graph) + [dict(start='coupled', dependencies=[dict(target=9, providers=[0])])]
    if weighted:
        for case in cases:
            case.pop('b', None)
            case.pop('probability', None)
    return cases


def timeline(index, weighted):
    graph, fields, link = fixture(weighted)
    start = starts(graph, weighted)[index]
    options = references(fields)
    counts, cache = Counter(), {}
    for attack, defense, reverse, stagger in product(get_attack_methods(), get_defense_methods(), range(2), range(2)):
        events = [dict(attack=attack), dict(defense=defense)]
        if reverse:
            events.reverse()
        if stagger:
            events.insert(1, dict(advance=1))
        events = [start] + events + [dict(advance=2)]
        config = dict(seed=635, edge_fields=fields, edge_attributes=link, trace='graph')
        previous = None
        for scaled in (False, True):
            context = (start['start'], weighted, attack, defense, reverse, stagger, scaled)
            metrics = list(options) if scaled else get_measures()
            try:
                result = evaluate(graph, metrics=metrics, measure_options=options if scaled else None,
                                  scenarios=dict(timeline=events), **config)
            except ValueError as error:
                if 'NetMelt and NetGel require a connected graph' not in str(error):
                    raise
                pos = next(i for i, event in enumerate(events) if event.get('attack') == 'netmelt_edge'
                           or event.get('defense') == 'add_edge_netgel')
                prefix = evaluate(graph, metrics='component_count', scenarios=dict(timeline=events[:pos]), **config)
                assert prefix['scores']['component_count'] > 1 and not scaled, context
                counts['disconnected'] += 1
                break
            trace = result['cases'][0]['trace']
            history = [(step['event'], step['failed'], step['blocked'], step['outcomes']) for step in trace]
            current = trace[-1]['graph']
            if scaled:
                assert previous == history, context
            previous = history
            for u, v, data in current.edges(data=True):
                assert all(data[key] == value for key, value in link(u, v).items()), context
            # Only expected values are cached. Every observation runs through evaluate.
            key = (tuple(current), tuple(current.edges))
            if key not in cache:
                cache[key] = expected(current, fields)
            for name in metrics:
                compare(result['scores'][name], cache[key][scaled][name], (context, name))
                counts['scores'] += 1
            counts['normalized' if scaled else 'raw'] += 1
    assert counts['raw'] == counts['normalized']
    assert counts['raw'] + counts['disconnected'] == 4 * len(get_attack_methods()) * len(get_defense_methods())
    assert nx.utils.graphs_equal(graph, fixture(weighted)[0])
    return start['start'], weighted, counts


def native(model, weighted, part):
    """Exercise the public single-run classes, including the legacy cascade."""
    graph, fields, link = fixture(weighted)
    cls = {'attack': Attack, 'defense': Defense}.get(model, Cascading)
    settings = dict(runs=1, steps=1, k_d=1, seed=635, edge_fields=fields, edge_attributes=link, _prepare_plots=False)
    if cls != Attack:
        settings['k_a'] = 1
    if cls == Cascading:
        settings.update(model=model, r=.25)
    counts, cache = Counter(), {}
    cases = [(name, {}, False) for name in get_measures()]
    cases += [(name, options, True) for name, options in references(fields).items()]
    if model == 'crucitti':
        cases = [('network_efficiency', {}, False),
                 ('network_efficiency', dict(normalized=True, ideal_efficiency=2), True)]
    for attack, defense in product(list(get_attack_methods())[part::3], get_defense_methods()):
        config = dict(settings, attack=attack, defense=defense)
        if model in ('crucitti', 'local_load_sharing') and get_attack_category(attack) == 'edge':
            try:
                cls(graph, **config)
            except ValueError as error:
                assert 'requires a node attack' in str(error)
                counts['node_only'] += 1
                continue
            raise AssertionError(config)
        for name, options, scaled in cases:
            if model != 'crucitti':
                options = dict(options, raw=True)
            sim = cls(graph, robust_measure=name, measure_options={name: options}, **config)
            before = sim.graph.subgraph(set(sim.graph) - sim.failed).copy() if cls == Cascading else sim.graph_.copy()
            values = sim.run_single_sim()
            after = sim.graph.subgraph(set(sim.graph) - sim.failed) if cls == Cascading else sim.graph_
            for step, current in enumerate([before, after]):
                for u, v, data in current.edges(data=True):
                    assert all(data[k] == val for k, val in link(u, v).items())
                if model == 'crucitti':
                    routing = sim._routing_graph(current)
                    total = math.fsum(1 / d for _, row in nx.all_pairs_dijkstra_path_length(routing, weight='distance')
                                      for d in row.values() if d)
                    value = total / max(1, len(current) * (len(current) - 1)) / (2 if scaled else 1)
                else:
                    key = (tuple(current), tuple(current.edges))
                    if key not in cache:
                        cache[key] = expected(current, fields)
                    value = cache[key][scaled][name]
                compare(values[step], value, (model, weighted, attack, defense, name, scaled, step))
                counts['scores'] += 1
            counts['normalized' if scaled else 'raw'] += 1
    assert nx.utils.graphs_equal(graph, fixture(weighted)[0])
    return model, weighted, counts


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    mode = sys.argv[2] if len(sys.argv) > 2 else 'timeline'
    if mode == 'native':
        models = ['attack', 'defense', 'motter_lai', 'legacy_redistribution', 'local_load_sharing', 'crucitti']
        jobs = product(models, [False, True], range(3))
    elif mode == 'timeline':
        jobs = product(range(len(starts(fixture(False)[0], False))), [False, True])
    else:
        raise ValueError('choose timeline or native')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = [pool.submit(native if mode == 'native' else timeline, *job) for job in jobs]
        total = Counter()
        for result in results:
            model, weighted, counts = result.result()
            total.update(counts)
            print(model, 'weighted' if weighted else 'unweighted', dict(counts), flush=True)
        print('total', dict(total))


if __name__ == '__main__':
    main()
