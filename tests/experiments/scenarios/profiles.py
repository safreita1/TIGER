"""Small labeled networks and independent checks for the extended profile study."""

from itertools import combinations, product
import math

import networkx as nx
import numpy as np
from scipy.linalg import sinhm

from graph_tiger.attacks import Attack, get_attack_methods, run_attack_method
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense, get_defense_methods, run_defense_method
from graph_tiger.diffusion import Diffusion
from graph_tiger.edge_manipulation import spectral_candidates
from graph_tiger.evaluation import evaluate
from graph_tiger.failures import nearby_groups, sample_failures
from graph_tiger.influence import Influence
from graph_tiger.optimization import optimize


# Node label, distance, strength, conductance, capacity and planning objective.
profiles = [
    ('station', 'minutes', 'trips', 'rails', 'seats', 'average_inverse_distance'),
    ('vertex', 'cost', 'ties', 'flow', 'limit', 'algebraic_connectivity'),
    ('index', 'length', 'affinity', 'coupling', 'bandwidth', 'effective_resistance'),
    ('site', 'latency', 'demand', 'redundancy', 'quota', 'number_spanning_trees'),
    ('junction', 'seconds', 'traffic', 'lanes', 'spaces', 'average_distance'),
    ('table', 'delay', 'reads', 'channel', 'volume', 'diameter'),
    ('ward', 'steps', 'contacts', 'proximity', 'rooms', 'spectral_radius'),
    ('author', 'hours', 'messages', 'trust', 'reach', 'natural_connectivity'),
    ('team', 'dispatch', 'calls', 'signal', 'shifts', 'average_inverse_distance'),
    ('substation', 'length', 'watts', 'conductance', 'rating', 'effective_resistance'),
    ('hub', 'time', 'visits', 'capacity_factor', 'throughput', 'spectral_gap'),
    ('host', 'ms', 'requests', 'bandwidth', 'slots', 'algebraic_connectivity')
]


def network(index):
    label, distance, strength, conductance, capacity, _ = profiles[index]
    fields = dict(distance=distance, strength=strength, conductance=conductance, capacity=capacity,
                  probability=label + '_risk', efficiency=label + '_efficiency', cost=label + '_cost')
    seed = 117 + 29 * index
    rng = np.random.default_rng(seed)
    # The ring survives any single edge removal. A triangle permits spectral scaling.
    graph = nx.cycle_graph(8 + index % 4)
    graph.add_edge(0, 2)
    choices = sorted(nx.non_edges(graph))
    graph.add_edges_from(choices[i] for i in rng.choice(len(choices), 3 + index // 4, replace=False))
    graph = nx.relabel_nodes(graph, {v: label + '-' + str(v) for v in graph})
    for i, (u, v) in enumerate(graph.edges):
        length = int(rng.integers(1, 7))
        graph[u][v].update({distance: length, strength: rng.random() + .4, conductance: rng.random() + .2,
                            capacity: int(rng.integers(3, 10)), fields['probability']: .2 + .05 * (i % 4),
                            fields['efficiency']: 1 / length, fields['cost']: 1 + i % 2})
    return graph, fields, seed


def reference(graph, fields):
    """Compute full scores for a connected fixture, including after edits."""
    n = len(graph)
    distance = fields.get('distance')
    strength = fields.get('strength')
    paths = nx.floyd_warshall_numpy(graph, weight=distance)[np.triu_indices(n, 1)]
    adjacency = nx.to_numpy_array(graph, weight=strength)
    matrix = nx.to_numpy_array(graph, weight=fields.get('conductance'))
    lap = np.diag(matrix.sum(axis=1)) - matrix
    values, vectors = np.linalg.eigh(adjacency)
    scaling = None
    if not nx.is_bipartite(graph):
        odd = np.diag(sinhm(adjacency))
        errors = np.log10(abs(vectors[:, -1]) / np.sqrt(odd / np.sinh(values[-1])))
        scaling = np.sqrt(np.mean(errors ** 2))
    nodes = nx.betweenness_centrality(graph, weight=distance, normalized=False)
    edges = nx.edge_betweenness_centrality(graph, weight=distance, normalized=False)
    return dict(node_connectivity=nx.node_connectivity(graph), edge_connectivity=nx.edge_connectivity(graph),
                diameter=max(paths), average_distance=np.mean(paths), average_inverse_distance=np.mean(1 / paths),
                largest_connected_component=n, average_vertex_betweenness=sum(nodes.values()) / n,
                average_edge_betweenness=sum(edges.values()) / graph.size(),
                average_clustering_coefficient=nx.average_clustering(graph, weight=strength),
                spectral_radius=values[-1], spectral_gap=values[-1] - values[-2],
                natural_connectivity=np.log(np.mean(np.exp(values))),
                spectral_scaling=scaling, generalized_robustness_index=scaling,
                algebraic_connectivity=np.linalg.eigvalsh(lap)[1],
                number_spanning_trees=np.linalg.det(lap[1:, 1:]),
                effective_resistance=n * np.trace(np.linalg.pinv(lap)))


def check_investment(graph, fields, seed, metric):
    """Check every feasible single change with a fresh matrix or path calculation."""
    remove = metric == 'spectral_radius'
    minimize = metric in ['average_distance', 'diameter', 'effective_resistance', 'spectral_radius']
    candidates = list(graph.edges) if remove else sorted(nx.non_edges(graph))
    attributes = dict(graph.edges[next(iter(graph.edges))])
    scores = []
    for u, v in candidates:
        current = graph.copy()
        if remove:
            current.remove_edge(u, v)
        else:
            current.add_edge(u, v, **attributes)
        scores.append(reference(current, fields)[metric])
    plan = optimize(graph, 'remove_edge' if remove else 'add_edge', 1, metric,
                    'minimize' if minimize else 'maximize', candidates=candidates, seed=seed,
                    edge_fields=fields, edge_attributes=attributes, spend='exact')
    best = min(scores) if minimize else max(scores)
    assert math.isclose(plan['after'], best, abs_tol=1e-8), (metric, plan['after'], best)


def check_policies(graph, fields, seed):
    attributes = dict(graph.edges[next(iter(graph.edges))])
    options = dict(k=1, seed=seed, edge_fields=fields)
    attacks, defenses = get_attack_methods(), get_defense_methods()
    for attack in attacks:
        assert len(run_attack_method(graph, attack, **options)) == 1
    for defense in defenses:
        assert run_defense_method(graph, defense, edge_attributes=attributes, **options)
    for attack, defense in product(attacks, defenses):
        events = [dict(defense=defense), dict(attack=attack)]
        report = evaluate(graph, scenarios=dict(timeline=events), edge_fields=fields,
                          edge_attributes=attributes, trace='graph', seed=seed,
                          metrics=['reachable_pairs', 'component_count', 'largest_connected_component'])
        trace = report['cases'][0]['trace']
        if attack == defense == 'id_node':
            assert len(trace[-1]['blocked']) == 1 and not trace[-1]['failed']
        final = trace[-1]['graph']
        sizes = [len(c) for c in nx.connected_components(final)]
        expected = dict(reachable_pairs=sum(n * (n - 1) // 2 for n in sizes),
                        component_count=len(sizes), largest_connected_component=max(sizes))
        assert report['scores'] == expected, (seed, defense, attack)
        assert not nx.number_of_selfloops(final)
        assert all(set(fields.values()) <= set(data) for _, _, data in final.edges(data=True))
    return len(attacks) * len(defenses)


def check_simulations(graph, source, target, seed):
    models = [
        (Attack, dict(attack='rnd_node', defense='id_node', k_d=1)),
        (Defense, dict(attack='rnd_node', defense='id_node', k_d=1, k_a=2)),
        (Influence, dict(model='independent_cascade', seeds=[source], probability=.32)),
        (Influence, dict(model='linear_threshold', seeds=[source], threshold=.4)),
        (Influence, dict(model='voter', initial_state={v: int(v == source) for v in graph})),
        (Influence, dict(model='competitive_cascade', message_seeds={1: [source], 2: [target]},
                         probability=.35))
    ]
    for model in ['SIS', 'SIR']:
        models.append((Diffusion, dict(model=model, b=.26, d=.16, c=.3)))
    for model in ['motter_lai', 'crucitti', 'legacy_redistribution']:
        models.append((Cascading, dict(model=model, attack='id_node', k_a=1)))
    for policy in ['degree', 'greedy', 'proportional', 'max_flow']:
        models.append((Cascading, dict(model='local_load_sharing', initial_failures=[source], allocation=policy)))

    prepared = Diffusion.prepare_graph(graph)
    for cls, params in models:
        options = dict(seed=seed, steps=4, runs=4, **params)
        baseline = cls(graph, **options).run_simulation()
        assert len(baseline) > 0 and np.isfinite(baseline).all()
        for workers in [1, 2]:
            result = cls(prepared, **options).run_simulation(n_jobs=workers)
            assert result == baseline, (seed, cls, params, workers)
    return len(models)


def check_searches(graph, seed):
    """Compare ranked, greedy and joint plans to all pairs in the same six-link pool."""
    pool = sorted(nx.non_edges(graph))[:6]

    def connectivity(edges):
        current = graph.copy()
        current.add_edges_from(edges)
        return np.linalg.eigvalsh(nx.laplacian_matrix(current).toarray())[1]

    best = max(connectivity(pair) for pair in combinations(pool, 2))
    for method in ['ranked', 'greedy', 'joint']:
        plan = optimize(graph, 'add_edge', 2, 'algebraic_connectivity', 'maximize',
                        method=method, candidates=pool, spend='exact', seed=seed)
        selected = [edge for action in plan['actions'] for edge in action['added']]
        assert len(set(selected)) == 2 and set(selected) <= set(pool)
        assert math.isclose(plan['after'], connectivity(selected), abs_tol=1e-8)
        assert plan['after'] <= best + 1e-8
        if method == 'joint':
            assert math.isclose(plan['after'], best, abs_tol=1e-8)

    options = dict(screen=dict(method='first_order', keep=3), verify='direct')
    plan = optimize(graph, 'add_edge', 1, 'algebraic_connectivity', 'maximize',
                    candidates=pool, spend='exact', numerics=options, seed=seed)
    assert math.isclose(plan['after'], connectivity(plan['actions'][0]['added']), abs_tol=1e-8)
    assert plan['after'] <= max(connectivity([edge]) for edge in pool) + 1e-8


def check_edits(graph, seed):
    for mode in ['fixed_endpoint', 'replacement', 'degree_preserving']:
        plan = optimize(graph, 'rewire_edge', 2, 'algebraic_connectivity', 'maximize',
                        mode=mode, spend='exact', connectivity='require', seed=seed)
        edited = graph.copy()
        for move in plan['actions']:
            if mode == 'fixed_endpoint':
                assert len(set(move['removed'][0]) & set(move['added'][0])) == 1
            edited.remove_edges_from(move['removed'])
            edited.add_edges_from(move['added'])
        assert edited.size() == graph.size() and nx.is_connected(edited) and plan['spent'] == 2
        if mode == 'degree_preserving':
            assert dict(edited.degree()) == dict(graph.degree())
        assert math.isclose(plan['after'], reference(edited, {})['algebraic_connectivity'], abs_tol=1e-8)

    edges = spectral_candidates(graph, modes=3, per_end=3, retirement_cap=3)['additions']
    probes = dict(screen=dict(method='probes', probes=30, keep=5), update='low_rank')
    for action, metric, direction, options in [
            ('add_edge', 'effective_resistance', 'minimize', dict(candidates=edges, numerics=probes)),
            ('add_edge', 'natural_connectivity', 'maximize', dict(method='miobi')),
            ('rewire_edge', 'algebraic_connectivity', 'maximize',
             dict(mode='degree_preserving', method='edgerewire', budget_unit='swaps', connectivity='require'))]:
        plan = optimize(graph, action, 1, metric, direction, seed=seed, **options)
        current = graph.copy()
        for move in plan['actions']:
            current.remove_edges_from(move.get('removed', []))
            current.add_edges_from(move['added'])
        if action == 'rewire_edge':
            assert dict(current.degree()) == dict(graph.degree())
        assert math.isclose(plan['after'], reference(current, {})[metric], abs_tol=1e-8)


def check_response(graph, fields, seed):
    def observe(current):
        return [edge for edge in graph.edges if not current.has_edge(*edge)]

    def repair(report):
        return [dict(repaired=report)] if report else []

    def fewest(history):
        return min(event['edges'] for event in history)

    # Efficiency uses surviving pairs, retention keeps the original population.
    closed = next(iter(graph))
    remaining = graph.copy()
    remaining.remove_node(closed)
    result = evaluate(graph, scenarios=dict(remove_nodes=[closed]),
                      metrics=['average_inverse_distance', 'reachable_pair_retention'])
    assert math.isclose(result['scores']['average_inverse_distance'], nx.global_efficiency(remaining))
    assert math.isclose(result['scores']['reachable_pair_retention'], (len(graph) - 2) / len(graph))

    outages = sample_failures(graph, asset='edge', count=1, trials=6, seed=seed)
    cases = [dict(timeline=[case, dict(observe=observe), dict(policy=repair, budget=1)]) for case in outages]
    report = evaluate(graph, edge_fields=fields, metrics=['diameter', 'retained_efficiency', 'minimum_links'],
                      scenarios=cases, aggregate='min', reducers={'minimum_links': fewest}, seed=seed)
    assert report['scores'] == dict(diameter=reference(graph, fields)['diameter'],
                                    retained_efficiency=1, minimum_links=graph.size() - 1)

    line = nx.path_graph(list(graph))
    cuts = [dict(remove_edges=[edge]) for edge in line.edges]
    plan = optimize(line, 'protect_edge', 1, 'reachable_pair_retention', 'maximize',
                    scenarios=cuts, aggregate='min', seed=seed)
    training = evaluate(line, plan, metrics='reachable_pair_retention', scenarios=cuts, aggregate='min')
    assert training['scores']['reachable_pair_retention'] == plan['after']
    groups = nearby_groups(line, 2)
    cases = sample_failures(line, groups=groups, probability=.2, trials=16, seed=seed)
    report = evaluate(line, plan, metrics='reachable_pair_retention', scenarios=cases, aggregate='mean')
    # Edge protection cannot prevent loss of either endpoint.
    retained = []
    for case in cases:
        current = line.copy()
        current.remove_nodes_from(case['remove_nodes'])
        pairs = sum(len(c) * (len(c) - 1) for c in nx.connected_components(current))
        retained.append(pairs / (len(line) * (len(line) - 1)))
    assert math.isclose(report['scores']['reachable_pair_retention'], np.mean(retained))


def check_processes(graph, fields, seed, source, target):
    for model, add in product(['SIS', 'SIR'], [False, True]):
        events = [dict(start=model, infected=[source], d=.2), dict(advance=2)]
        if add:
            events.append(dict(defense='add_edge_preferential'))
        events.append(dict(advance=4))
        key = fields['probability']
        options = dict(metrics=['prevalence', 'peak_infected'], scenarios=dict(timeline=events),
                       edge_fields={'probability': key}, edge_attributes={key: .06}, trials=6, seed=seed)
        serial = evaluate(graph, **options)
        assert serial == evaluate(graph, n_jobs=2, **options)

    cases = [dict(timeline=[dict(decision='install'), dict(start='SIR', infected=[node], b=1, d=0),
                            dict(advance=len(graph))]) for node in [source, target]]
    plan = optimize(graph, 'portfolio', 1, 'detection_delay', 'minimize', method='joint',
                    candidates=[dict(monitors=[v]) for v in graph], scenarios=cases, aggregate='max',
                    measure_options={'detection_delay': dict(miss=len(graph) + 1)}, seed=seed)
    assert plan['after'] == math.ceil(nx.shortest_path_length(graph, source, target) / 2)

    # Compare delayed bypasses at the same horizon on a two-route bottleneck.
    s, a, b, c, d, t = list(graph)[:6]
    routes = nx.Graph([(s, a), (a, t), (s, b), (b, t), (s, c), (c, d), (d, t)])
    for delay, pairs in enumerate([10, 6, 1]):
        events = [dict(start='motter_lai', r=.2), dict(remove_nodes=[a]),
                  dict(advance=delay), dict(decision='build'), dict(advance=5 - delay)]
        report = evaluate(routes, dict(actions=[dict(added=[(s, t)])]), metrics='reachable_pairs',
                          scenarios=dict(timeline=events), seed=seed)
        assert report['scores']['reachable_pairs'] == pairs


def check_capacity(graph, fields, seed):
    a, b, c, d = list(graph)[:4]
    path = nx.path_graph([a, b, c, d])
    distance, capacity = fields['distance'], fields['capacity']
    seats = len(graph)
    nx.set_edge_attributes(path, 2, distance)
    nx.set_edge_attributes(path, seats, capacity)
    trips = [(a, c, 2 * seats), (b, d, 2 * seats)]
    choices = [dict(capacity=[(a, b, seats)], cost=1), dict(capacity=[(b, c, seats)], cost=2),
               dict(added=[(a, c)], attributes=[{distance: 1, capacity: 2 * seats}], cost=3)]
    for solver in ['enumerate', 'beam']:
        plan = optimize(path, 'portfolio', 3, 'delivered', 'maximize', method='joint', solver=solver,
                        candidates=choices, edge_fields=dict(distance=distance, capacity=capacity),
                        **({'beam_width': 2} if solver == 'beam' else {}),
                        measure_options={'delivered': dict(trips=trips)}, seed=seed)
        assert (plan['before'], plan['after']) == (seats, 3 * seats)
        assert plan['metadata']['optimal'] == (solver == 'enumerate')


def check_profile(index):
    graph, fields, seed = network(index)
    original = graph.copy()
    nodes = list(graph)
    source = nodes[index % len(nodes)]
    target = nodes[(index + len(nodes) // 2) % len(nodes)]
    metric = profiles[index][-1]
    print(profiles[index][0], 'seed', seed, 'objective', metric, flush=True)
    check_investment(graph, fields, seed, metric)
    check_searches(graph, seed)
    check_edits(graph, seed)
    check_response(graph, fields, seed)
    check_processes(graph, fields, seed, source, target)
    check_capacity(graph, fields, seed)
    pairs = check_policies(graph, fields, seed)
    simulations = check_simulations(graph, source, target, seed)
    assert nx.utils.graphs_equal(graph, original)
    return pairs, simulations


def main():
    pairs = simulations = 0
    for index in range(len(profiles)):
        count, models = check_profile(index)
        pairs += count
        simulations += models
    print(len(profiles), 'profiles,', pairs, 'weighted policy pairs and', simulations, 'simulation comparisons')


if __name__ == '__main__':
    main()
