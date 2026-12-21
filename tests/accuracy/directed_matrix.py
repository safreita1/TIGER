"""Extended CPU checks for directed scores, interventions and plan replay.

Run this file explicitly on the scientific job's pinned dependencies.
"""

from copy import deepcopy
from itertools import combinations, product
from math import isclose

import networkx as nx
import numpy as np

from graph_tiger.attacks import Attack, get_attack_methods, run_attack_method
from graph_tiger.defenses import Defense, get_defense_methods, run_defense_method
from graph_tiger.evaluation import evaluate
from graph_tiger.measures import run_measure
from graph_tiger.optimization import optimize


FIELDS = dict(strength='s', distance='d', conductance='g', probability='b', capacity='c', efficiency='e', cost='t')
SHAPES = ('strong', 'weak', 'dag', 'isolates')
DIRECTIONS = ('in', 'out', 'total')
KINDS = ('weak', 'strong')


def attributes(u, v):
    # Some paths and degrees exceed 255. The unmapped weight must have no effect.
    i = 7 * u + v
    return dict(s=np.uint8(111 + i % 97), d=np.uint8(110 + i % 61), g=3 + i % 6, b=i % 2,
                c=i % 4, e=(1 + i % 10) / 10, t=1 + i % 6, weight=.05)


def network(shape):
    g = nx.DiGraph()
    g.add_nodes_from(range(6))
    edges = [(0, 1), (1, 0), (0, 2), (1, 2), (2, 3), (3, 2), (2, 4), (4, 3), (4, 5)]
    if shape in ('strong', 'zero'):
        edges.extend([(5, 1), (2, 0), (3, 0), (5, 0)])
    elif shape == 'isolates':
        edges = [(0, 1), (1, 0), (2, 3), (3, 2)]
    elif shape == 'dag':
        edges = [(u, v) for u, v in edges if u < v]
    elif shape == 'empty':
        edges = []
    g.add_edges_from((u, v, attributes(u, v)) for u, v in edges)
    if shape == 'zero':
        for v in g[5]:
            g[5][v]['s'] = 0
    return g


def same(x, y):
    if x is None or y is None:
        return x is y
    return isclose(x, y, rel_tol=2e-6, abs_tol=2e-7)


def groups(g, kind):
    if kind == 'weak':
        return list(nx.connected_components(g.to_undirected()))
    # Mutual reachability defines the strong components.
    reach = {u: nx.descendants(g, u) | {u} for u in g}
    return {frozenset(v for v in reach[u] if u in reach[v]) for u in g}


def group_metrics(names):
    metrics = {name: {} for name in names}
    metrics['component_share'] = dict(measure='largest_connected_component', normalized=True)
    return metrics


def group_scores(g, kind):
    parts = groups(g, kind)
    largest = max(map(len, parts), default=0)
    return dict(largest_connected_component=largest, component_count=len(parts),
                binary_connectivity=int(len(parts) == 1), component_share=largest / len(g) if g else 0,
                reachable_pairs=sum(len(nx.descendants(g, u)) for u in g))


def oriented(matrix, direction):
    if direction == 'total':
        return matrix + matrix.T
    return matrix.T if direction == 'in' else matrix


def references(g, fields, direction, weights, distances, conductance):
    counts = oriented(nx.to_numpy_array(g, weight=None), direction).sum(axis=1)
    degree = oriented(weights, direction).sum(axis=1)
    factor = 2 if direction == 'total' else 1
    limit = (len(g) - 1) * factor
    bound = {'weight_bound': 220} if 'strength' in fields else {}
    if direction != 'total':
        paths = oriented(distances, direction)
        radii = paths.max(axis=1)
        yield 'radius', {}, min(radii) if np.isfinite(min(radii)) else None
        # The cofactor of the incoming Laplacian counts trees pointing away from the root.
        arcs = oriented(conductance, direction)
        laplacian = np.diag(arcs.sum(axis=0)) - arcs

    for v in g:
        yield 'vertex_score', dict(node=v, kind='degree'), degree[v] / limit
        yield 'vertex_score', dict(node=v, kind='strength'), degree[v]
        scaled = degree[v] / (limit * bound.get('weight_bound', 1))
        yield 'vertex_score', dict(node=v, kind='strength', normalized=True, **bound), scaled
        yield 'degree', dict(node=v), counts[v]
        yield 'weighted_degree', dict(node=v), degree[v]
        yield 'weighted_degree', dict(node=v, normalized=True, **bound), scaled
        if direction != 'total':
            harmonic = sum(1 / paths[v, i] for i in g if i != v)
            yield 'vertex_score', dict(node=v, kind='harmonic'), harmonic
            yield 'harmonic', dict(node=v), harmonic
            yield 'eccentricity', dict(node=v), radii[v] if np.isfinite(radii[v]) else None
            minor = np.delete(np.delete(laplacian, v, axis=0), v, axis=1)
            yield 'number_spanning_trees', dict(root=v), round(np.linalg.det(minor))
    for u, v in g.edges:
        score = degree[u] + degree[v] - factor * weights[u, v]
        yield 'edge_score', dict(edge=(u, v), kind='degree'), score
        yield 'edge_degree', dict(edge=(u, v)), counts[u] + counts[v] - factor
        yield 'weighted_edge_degree', dict(edge=(u, v)), score
        maximum = (2 * limit - factor) * bound.get('weight_bound', 1)
        yield 'weighted_edge_degree', dict(edge=(u, v), normalized=True, **bound), score / maximum


def check_rankings(g, fields, direction, weights):
    options = dict(edge_fields=fields, direction=direction)
    matrix = oriented(weights, direction)
    count = 0
    for method in ('id_node', 'rd_node'):
        ranked = run_attack_method(g, method, 4, **options)
        assert ranked == run_defense_method(g, method, 4, **options)
        count += 1
        remaining = list(g)
        for v in ranked:
            degree = (matrix[:, remaining] if method == 'rd_node' else matrix).sum(axis=1)
            assert degree[v] == max(degree[j] for j in remaining), (method, direction, fields, v)
            remaining.remove(v)
            count += 1

    if g.size():
        for method in ('id_edge', 'rd_edge'):
            remaining = list(g.edges)
            current = weights.copy()
            for u, v in run_attack_method(g, method, min(3, g.size()), **options):
                degree = oriented(current, direction).sum(axis=1)
                expected = max(degree[i] * degree[j] for i, j in remaining)
                assert degree[u] * degree[v] == expected, (method, direction, fields, u, v)
                if method == 'rd_edge':
                    current[u, v] = 0
                remaining.remove((u, v))
                count += 1
    return count


def test_measures_and_rankings():
    count = 0
    for shape in (*SHAPES, 'empty'):
        g = network(shape)
        original = deepcopy(g)
        for mask in range(2 ** len(FIELDS)):
            fields = {k: v for i, (k, v) in enumerate(FIELDS.items()) if mask & (1 << i)}
            weights = nx.to_numpy_array(g, weight=fields.get('strength'))
            distances = nx.floyd_warshall_numpy(g, weight=fields.get('distance'))
            conductance = nx.to_numpy_array(g, weight=fields.get('conductance'))
            for kind in KINDS:
                expected = group_scores(g, kind)
                options = dict(metrics=group_metrics(expected), edge_fields=fields, connectivity_kind=kind)
                assert evaluate(g, **options)['scores'] == expected, (shape, fields, kind)
                largest = min(groups(g, kind), key=lambda part: (-len(part), min(part)))
                report = evaluate(g, disconnected='largest_component', **options)
                assert report['scores'] == group_scores(g.subgraph(largest), kind), (shape, fields, kind)
                count += 2
            for direction in DIRECTIONS:
                for name, args, expected in references(g, fields, direction, weights, distances, conductance):
                    value = run_measure(g, name, direction=direction, edge_fields=fields, raw=True, **args)
                    assert same(value, expected), (shape, fields, name, direction, args, value, expected)
                    count += 1
                count += check_rankings(g, fields, direction, weights)
            assert nx.utils.graphs_equal(g, original)
            count += 1
    assert count >= 181888


def check_cuts(g, fields, direction, matrix):
    ratios, expansion = [], []
    options = dict(edge_fields=fields, direction=direction, raw=True)
    n = len(g)
    count = 0
    for size in range(n + 1):
        for group in combinations(g, size):
            left = list(group)
            right = [v for v in g if v not in group]
            cut = matrix[np.ix_(left, right)].sum()
            volume = matrix[left].sum()
            if direction == 'total':
                volume = min(volume, matrix[right].sum())
            ratio = cut / volume if left and right and volume else None
            if ratio is not None:
                ratios.append(ratio)
            if 0 < size <= n // 2:
                expansion.append(cut / size)
            for name, expected in [('boundary_size', cut), ('conductance', ratio)]:
                actual = run_measure(g, name, group=left, **options)
                assert same(actual, expected), (name, group, direction, fields, actual, expected)
                count += 1
    for name, scores in [('edge_expansion', expansion), ('conductance', ratios)]:
        assert same(run_measure(g, name, **options), min(scores, default=None)), (name, direction, fields)
        count += 1
    return count


def centralities(matrix, connected):
    # Columns represent the scores passed on by each node. Dangling nodes split their vote equally.
    n = len(matrix)
    totals = matrix.sum(axis=0)
    walk = np.divide(matrix, totals, out=np.full_like(matrix, 1 / n), where=totals > 0)
    rank = np.linalg.solve(np.eye(n) - .85 * walk, np.full(n, .15 / n))
    katz = np.linalg.solve(np.eye(n) - .00075 * matrix, np.ones(n))
    options = dict(tol=1e-11, max_iter=800)
    yield 'pagerank', rank, options
    yield 'katz', katz / np.linalg.norm(katz), dict(alpha=.00075, **options)
    if connected:
        values, vectors = np.linalg.eig(matrix)
        vector = np.abs(vectors[:, np.argmax(values.real)])
        yield 'eigenvector', vector / np.linalg.norm(vector), {}


def test_centrality_and_cuts():
    count = 0
    for shape in (*SHAPES, 'empty', 'zero'):
        g = network(shape)
        for fields in [{}, FIELDS, {'strength': 's'}, {'distance': 'd'}]:
            weights = nx.to_numpy_array(g, weight=fields.get('strength'))
            connected = shape == 'strong' or (shape == 'zero' and 'strength' not in fields)
            for direction in DIRECTIONS:
                matrix = oriented(weights, direction)
                count += check_cuts(g, fields, direction, matrix)
                if direction == 'total':
                    continue
                for name, expected, options in centralities(matrix, connected):
                    for node, score in enumerate(expected):
                        value = run_measure(g, 'vertex_score', kind=name, node=node, direction=direction,
                                            edge_fields=fields, raw=True, **options)
                        assert same(value, score), (name, node, direction, fields, value, score)
                        direct = run_measure(g, name, node=node, direction=direction,
                                             edge_fields=fields, raw=True, **options)
                        assert same(direct, score), (name, node, direction, fields, direct, score)
                        count += 2
                    if name == 'katz':
                        continue
                    method = 'pr_node' if name == 'pagerank' else 'eig_node'
                    for selector in (run_attack_method, run_defense_method):
                        order = selector(g, method, len(g), edge_fields=fields, direction=direction)
                        assert len(order) == len(set(order)) == len(g)
                        assert np.allclose(expected[order], np.sort(expected)[::-1], atol=1e-7)
                        count += 1
    assert count >= 10776


def policy_result(g, steps, fields):
    """Apply each selector directly and check its domain again after the first edit."""
    current = g.copy()
    protected, removed = [], []
    for step in steps:
        method = step.get('attack', step.get('defense'))
        if method in ('eig_node', 'add_edge_eig') and not nx.is_strongly_connected(current):
            return None
        if method == 'eig_line_edge' and (not current.size() or not nx.is_strongly_connected(nx.line_graph(current))):
            return None
        options = dict(edge_fields=fields, direction=step['direction'])
        if 'attack' in step:
            hit = run_attack_method(current, method, 1, **options)
            if method.endswith('node'):
                current.remove_nodes_from(set(hit) - set(protected))
            else:
                removed = hit
                current.remove_edges_from(hit)
        else:
            changes = run_defense_method(current, method, 1, excluded=removed, edge_attributes=attributes, **options)
            if method.endswith('node'):
                protected = changes
            else:
                for (u, v), data in zip(changes['added'], changes['attributes']):
                    current.add_edge(u, v, **data)
    return current


def test_directional_policies():
    pairs = simulations = 0
    mappings = [{}, FIELDS, {'strength': 's'}, {'probability': 'b', 'distance': 'd'}]
    for shape, fields, kind, direction in product(SHAPES, mappings, KINDS, DIRECTIONS):
        g = network(shape)
        options = dict(edge_fields=fields, connectivity_kind=kind, seed=17)
        attacks = ['id_node', 'rd_node', 'id_edge', 'rd_edge', 'deg_line_edge']
        defenses = ['id_node', 'rd_node', 'add_edge_deg', 'add_edge_preferential',
                    'rewire_edge_preferential', 'rewire_edge_preferential_random']
        if direction != 'total':
            attacks.extend(['pr_node', 'pr_line_edge', 'eig_node', 'eig_line_edge'])
            defenses.extend(['pr_node', 'eig_node', 'add_edge_pr', 'add_edge_eig'])
        available_attacks = get_attack_methods(graph=g, edge_fields=fields)
        available_defenses = get_defense_methods(graph=g, edge_fields=fields)
        attacks = [a for a in attacks if a in available_attacks]
        defenses = [b for b in defenses if b in available_defenses]
        context = shape, fields, kind, direction

        # Random rewiring is checked separately with identical trial seeds.
        for attack, defense, reverse in product(attacks, defenses, [False, True]):
            if defense.startswith('rewire'):
                continue
            steps = [dict(attack=attack, direction=direction), dict(defense=defense, direction=direction)]
            if reverse:
                steps.reverse()
            current = policy_result(g, steps, fields)
            if current is None:
                continue
            expected = group_scores(current, kind)
            report = evaluate(g, metrics=group_metrics(expected), scenarios=dict(timeline=steps),
                              trace='graph', edge_attributes=attributes, **options)
            end = report['cases'][0]['trace'][-1]['graph']
            assert nx.utils.graphs_equal(current, end), (context, steps)
            assert report['scores'] == expected, (context, steps)
            pairs += 1

        for cls, methods in [(Attack, attacks), (Defense, defenses)]:
            for method in methods:
                params = dict(attack=method) if cls is Attack else dict(defense=method, attack=None, k_d=1)
                if method.startswith(('add_edge', 'rewire_edge')):
                    params['edge_attributes'] = attributes
                sim = cls(g, runs=1, steps=1, direction=direction, **params, **options)
                curve = sim.run_single_sim()
                assert curve[-1] == group_scores(sim.graph_, kind)['largest_connected_component'], (context, method)
                simulations += 1
    assert pairs >= 7504 and simulations >= 1376


def moves(g, action):
    if action == 'remove_node':
        for v in g:
            h = g.copy()
            h.remove_node(v)
            yield h
    elif action in ('add_edge', 'remove_edge'):
        for u, v in nx.non_edges(g) if action == 'add_edge' else g.edges:
            h = g.copy()
            if action == 'add_edge':
                h.add_edge(u, v, **attributes(u, v))
            else:
                h.remove_edge(u, v)
            yield h
    elif action == 'degree_preserving':
        for (u, v), (a, b) in combinations(g.edges, 2):
            if len({u, v, a, b}) < 4 or g.has_edge(u, b) or g.has_edge(a, v):
                continue
            h = g.copy()
            h.remove_edges_from([(u, v), (a, b)])
            h.add_edge(u, b, **attributes(u, b))
            h.add_edge(a, v, **attributes(a, v))
            yield h
    else:
        # Bound the replacement pool and preserve the source or target role for fixed endpoints.
        for (u, v), (a, b) in product(list(g.edges)[:2], list(nx.non_edges(g))[:7]):
            if action == 'fixed_endpoint' and a != u and b != v:
                continue
            h = g.copy()
            h.remove_edge(u, v)
            h.add_edge(a, b, **attributes(a, b))
            yield h


def feasible(g, h, kind, rule):
    if rule == 'allow':
        return True
    after = groups(h, kind)
    if rule == 'require':
        return len(after) == 1
    return all(any(part.intersection(h) <= current for current in after) for part in groups(g, kind))


def objective(g, mode, kind, fields):
    if mode == 'components':
        return len(groups(g, kind))
    if 1 not in g:
        return None
    return sum(int(data[fields['strength']]) if 'strength' in fields else 1
               for u, v, data in g.edges(data=True)
               if (u == 1 and mode != 'in') or (v == 1 and mode != 'out'))


def check_search(g, graphs, action, budget, methods, **options):
    count = 0
    for mode in (*DIRECTIONS, 'components'):
        name = 'component_count' if mode == 'components' else 'vertex_score'
        settings = {} if mode == 'components' else {name: dict(node=1, kind='strength', direction=mode)}
        scores = [objective(h, mode, options['connectivity_kind'], options['edge_fields']) for h in graphs]
        for sense, best in [('maximize', max), ('minimize', min)]:
            expected = best((x for x in scores if x is not None), default=None)
            for method in methods:
                plan = optimize(g, action, budget, name, sense, method=method, measure_options=settings,
                                edge_attributes=attributes, seed=52, **options)
                context = action, mode, sense, method, options, list(g.edges)
                count += 1
                if expected is None:
                    assert plan['after'] is None and not plan['metadata']['optimal'], context
                    # Removing an edge cannot join components. Each added arc can join
                    # at most two weak components, even when strong connectivity is required.
                    too_few = action == 'add_edge' and budget < len(groups(g, 'weak')) - 1
                    proven = not graphs and (method == 'joint' or action == 'remove_edge' or too_few)
                    assert plan['feasible'] is (False if proven else None), context
                    continue
                value = evaluate(g, plan, metrics=name)['scores'][name]
                assert plan['feasible'], context
                assert same(plan['after'], expected), (context, plan['after'], expected)
                assert same(value, expected), (context, value, expected)
    return count


def test_single_edits():
    searches = 0
    actions = ['remove_node', 'remove_edge', 'add_edge', 'fixed_endpoint', 'replacement', 'degree_preserving']
    for shape, action in product(['strong', 'weak', 'isolates'], actions):
        g = network(shape)
        candidates = list(moves(g, action))
        if not candidates:
            continue
        options = dict(edge_fields=FIELDS)
        if action in ('replacement', 'fixed_endpoint', 'degree_preserving'):
            options.update(mode=action, candidates=[dict(removed=list(g.edges - h.edges), added=list(h.edges - g.edges))
                                                   for h in candidates])
            if action == 'degree_preserving':
                options['budget_unit'] = 'swaps'
            action = 'rewire_edge'
        for kind, rule in product(KINDS, ['preserve', 'allow', 'require']):
            graphs = [h for h in [g, *candidates] if feasible(g, h, kind, rule)]
            searches += check_search(g, graphs, action, 1, ['joint', 'greedy', 'ranked'],
                                     connectivity_kind=kind, connectivity=rule, **options)
    assert searches >= 2592


def test_joint_budgets():
    searches = 0
    mappings = [{}, FIELDS, {'cost': 't', 'strength': 's'}]
    for shape, kind, action in product(SHAPES, KINDS, ['add_edge', 'remove_edge']):
        g = network(shape)
        edges = nx.non_edges(g) if action == 'add_edge' else g.edges
        pool = sorted(edges, key=lambda edge: (1 not in edge, attributes(*edge)['t']))[:6]
        for fields, rule in product(mappings, ['preserve', 'allow']):
            priced = 'cost' in fields
            budget = 6 if priced else 2
            graphs = []
            for size in range(min(len(pool), budget) + 1):
                for edits in combinations(pool, size):
                    if priced and sum(attributes(*edge)['t'] for edge in edits) > budget:
                        continue
                    h = g.copy()
                    if action == 'add_edge':
                        h.add_edges_from((u, v, attributes(u, v)) for u, v in edits)
                    else:
                        h.remove_edges_from(edits)
                    if feasible(g, h, kind, rule):
                        graphs.append(h)
            searches += check_search(g, graphs, action, budget, ['joint'], candidates=pool, edge_fields=fields,
                                     connectivity_kind=kind, connectivity=rule,
                                     budget_unit='cost' if priced else 'replacements')
    assert searches >= 768


def processes(g, fields, direction):
    rate = {} if 'probability' in fields else {'b': 1}
    for model in ('SIR', 'SIS'):
        yield dict(start=model, infected=[0], d=0, **rate), ['infected_count']
    contact = {} if 'probability' in fields else {'probability': 1}
    yield dict(start='independent_cascade', seeds=[0], **contact), ['active_count']
    yield dict(start='linear_threshold', seeds=[0], threshold=.4), ['active_count']
    yield dict(start='competitive_cascade', message_seeds={1: [0], 2: [3]}), ['active_count']
    yield dict(start='voter', initial_state={v: v % 2 for v in g}), ['active_count']
    yield dict(start='local_load_sharing', direction=direction, beta=1), ['lost_load', 'served_load', 'pending_load']
    yield dict(start='motter_lai'), []
    yield dict(start='crucitti'), ['network_efficiency']


def test_process_timelines():
    cases = propagation = conservation = 0
    mappings = [FIELDS, {'probability': 'b'}, {'strength': 's', 'capacity': 'c'}, {}]
    for shape, kind, direction, fields in product(SHAPES, KINDS, DIRECTIONS, mappings):
        g = network(shape)
        original = deepcopy(g)
        options = dict(seed=17, edge_fields=fields, edge_attributes=attributes, connectivity_kind=kind)
        for start, outputs in processes(g, fields, direction):
            model = start['start']
            steps = [start, dict(decision='one'), dict(defense='id_node', direction=direction),
                     dict(attack='rd_node', budget=2, direction=direction),
                     dict(defense='add_edge_deg', direction=direction), dict(advance=1), dict(advance=1)]
            scenario = dict(timeline=steps)
            context = shape, kind, direction, fields, model
            metrics = group_metrics(list(group_scores(g, kind)) + outputs)
            report = evaluate(g, metrics=metrics, trace='graph', scenarios=scenario, **options)
            end = report['cases'][0]['trace'][-1]['graph']
            scores = report['scores']
            assert all(same(value, scores[key]) for key, value in group_scores(end, kind).items()), context
            if model in ('SIR', 'SIS', 'independent_cascade', 'linear_threshold'):
                # With deterministic contacts each round reaches the next layer of the surviving graph.
                contact = end.copy()
                if 'probability' in fields and model != 'linear_threshold':
                    contact.remove_edges_from([(u, v) for u, v, p in contact.edges.data('b') if not p])
                reached = nx.single_source_shortest_path_length(contact, 0, cutoff=2) if 0 in contact else {}
                assert scores[outputs[0]] == len(reached), context
                propagation += 1
            if model == 'local_load_sharing':
                load = sum(int(w) for _, _, w in g.edges.data('s')) if 'strength' in fields else g.size()
                if direction == 'total':
                    load *= 2
                assert same(sum(scores[key] for key in outputs), load), context
                conservation += 1
            plan = optimize(g, 'protect_node', 1, 'reachable_pairs', 'maximize', method='joint',
                            scenarios=scenario, **options)
            replay = evaluate(g, plan, metrics=metrics, scenarios=scenario, trace='graph')
            assert same(plan['after'], replay['scores']['reachable_pairs']), context
            assert nx.utils.graphs_equal(g, original), context
            cases += 1
    assert cases >= 864 and propagation >= 384 and conservation >= 96


def test_worker_replay():
    plans = trials = 0
    mappings = [{}, FIELDS, {'strength': 's', 'probability': 'b'}]
    for shape, kind, direction, fields in product(SHAPES, KINDS, DIRECTIONS, mappings):
        g = network(shape)
        original = deepcopy(g)
        context = shape, kind, direction, fields
        settings = {'weighted_degree': dict(node=3, direction=direction),
                    'vertex_score': dict(kind='strength', node=3, direction=direction),
                    'edge_degree': dict(edge=(0, 1), direction=direction)}
        options = dict(seed=217, edge_fields=fields, edge_attributes=attributes, connectivity_kind=kind,
                       measure_options=settings, trials=3, aggregate='mean')
        metrics = group_metrics(list(group_scores(g, kind)) + ['infected_count'])
        metrics.update(settings)
        scenarios = []
        for method in ('rewire_edge_preferential_random', 'rewire_edge_preferential'):
            start = dict(start='SIS', infected=[0], d=.1)
            if 'probability' not in fields:
                start['b'] = .5
            steps = [start, dict(decision='slot'), dict(defense=method, direction=direction),
                     dict(attack='rd_edge', direction=direction), dict(advance=2)]
            scenarios.append(dict(timeline=steps))

        serial, parallel = [optimize(g, 'add_edge', 1, 'weighted_degree', 'maximize', method='joint',
                                     scenarios=scenarios, candidates=list(nx.non_edges(g))[:5],
                                     n_jobs=n, **options) for n in (1, 2)]
        assert serial['actions'] == parallel['actions'] and same(serial['after'], parallel['after']), context
        first, second = [evaluate(g, serial, metrics=metrics, scenarios=scenarios, n_jobs=n, trace='graph')
                         for n in (1, 2)]
        assert first['scores'] == second['scores'] and same(first['scores']['vertex_score'], serial['after']), context
        assert first['scores']['weighted_degree'] == first['scores']['vertex_score'], context
        assert len(first['cases']) == len(second['cases']) == len(scenarios)
        for a, b in zip(first['cases'], second['cases']):
            assert len(a['trials']) == len(b['trials']) == options['trials']
            for x, y in zip(a['trials'], b['trials']):
                end = x['trace'][-1]['graph']
                assert x['seed'] == y['seed'] and x['scores'] == y['scores'], context
                assert nx.utils.graphs_equal(end, y['trace'][-1]['graph']), context
                assert all(data == attributes(u, v) for u, v, data in end.edges(data=True)), context
                assert all(x['scores'][k] == v for k, v in group_scores(end, kind).items()), context
                trials += 1
        assert nx.utils.graphs_equal(g, original), context
        plans += 1
    assert plans >= 72 and trials >= 432


def main():
    test_measures_and_rankings()
    test_centrality_and_cuts()
    test_directional_policies()
    test_single_edits()
    test_joint_budgets()
    test_process_timelines()
    test_worker_replay()


if __name__ == '__main__':
    main()
