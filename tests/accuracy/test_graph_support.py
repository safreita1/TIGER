"""Exercise graph inputs across the public CPU entry points on small, labelled graphs."""

from functools import lru_cache
from itertools import combinations, product

import networkx as nx
import numpy as np

from graph_tiger import attacks, defenses, graphs, measures, service, structure, indices, utils
from graph_tiger.cascading import Cascading
from graph_tiger.diffusion import Diffusion
from graph_tiger.edge_manipulation import leading_eigenpair, get_edge_spectral_scores, spectral_candidates
from graph_tiger.evaluation import evaluate
from graph_tiger.failures import nearby_groups, sample_failures
from graph_tiger.influence import Influence
from graph_tiger.optimization import optimize
from .test_weighted import matrix_scores


DIRECTED = {'spectral_radius', 'average_distance', 'diameter', 'average_inverse_distance',
            'average_vertex_betweenness', 'average_edge_betweenness', 'node_connectivity',
            'edge_connectivity', 'largest_connected_component', 'average_clustering_coefficient'}
UNDIRECTED_METRICS = (set(measures.measures) - DIRECTED - {'number_spanning_trees'}) | {
    'triangle_support', 'weighted_transitivity', 'scaled_laplacian', 'transitivity',
    'toughness', 'vertex_integrity', 'scattering_number',
    'vertex_tenacity', 'link_resistance', 'resistance_decrease', 'bridges',
    'articulation_points', 'relative_gap', 'relative_conductance',
    'k_truss_size', 'k_vertex_connected_size', 'k_edge_connected_size'
}
NAMED_POLICIES = dict(degree='id_node', weighted_degree='id_node', betweenness='ib_node',
                      pagerank='pr_node', eigenvector='eig_node', netshield='ns_node', random_node='rnd_node',
                      edge_degree_product='id_edge', weighted_edge_degree_product='id_edge',
                      edge_betweenness='ib_edge', netmelt='netmelt_edge', random_edge='rnd_edge',
                      line_degree='deg_line_edge', line_eigenvector='eig_line_edge', line_pagerank='pr_line_edge',
                      line_netshield='ns_line_edge', netgel='add_edge_netgel', add_edge_pagerank='add_edge_pr',
                      add_edge_eigenvector='add_edge_eig', add_edge_degree='add_edge_deg')
ROLES = dict(distance='length', strength='traffic', conductance='wire', probability='chance',
             efficiency='rate', cost='price', capacity='seats')
SHAPES = ('connected', 'split', 'strong', 'weak', 'separate', 'fragmented', 'dag', 'disjoint')
WEIGHTS = ('plain', 'unmapped', 'unit', *ROLES, 'combined')


def network(shape, weight):
    g = nx.Graph() if shape in ('connected', 'split', 'fragmented') else nx.DiGraph()
    g.add_nodes_from(range(7))
    g.add_edges_from([(0, 1), (1, 2), (2, 0), (1, 3), (3, 4), (4, 1)])
    if shape in ('strong', 'connected', 'weak'):
        g.add_edges_from([(4, 5), (5, 6)])
    if shape == 'strong':
        g.add_edge(6, 0)
    if shape == 'dag':
        g.remove_edges_from([(2, 0), (4, 1)])
        g.add_edges_from([(0, 2), (1, 4), (4, 5), (5, 6)])
    if shape in ('fragmented', 'disjoint'):
        g.remove_edges_from(list(g.edges))
        g.add_edges_from([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
    fields = ROLES if weight in ('unit', 'combined') else {weight: ROLES[weight]} if weight in ROLES else {}
    if isinstance(weight, tuple):
        fields = {role: ROLES[role] for role in weight}
    for i, (_, _, data) in enumerate(g.edges(data=True)):
        if weight != 'plain':
            data['weight'] = 12 + i
        for role, key in fields.items():
            data[key] = 1 if weight == 'unit' else (i % 3) / 2 if role == 'probability' else 1 + (i % 3)
    return g, fields, dict.fromkeys(fields.values(), 1)


def policy_error(graph, name):
    name = NAMED_POLICIES.get(name, name)
    if graph.is_directed():
        if name in ('ns_node', 'ns_line_edge'):
            return 'undirected'
        if name == 'eig_line_edge':
            return None if graph.size() and nx.is_strongly_connected(nx.line_graph(graph)) else 'connected'
        if name in ('netmelt_edge', 'add_edge_netgel', 'eig_node', 'add_edge_eig'):
            if not nx.is_strongly_connected(graph):
                return 'connected'
    elif name in ('netmelt_edge', 'add_edge_netgel') and not nx.is_connected(graph):
        return 'connected'


def reachable(graph):
    count = sum(len(row) - 1 for _, row in nx.all_pairs_shortest_path_length(graph))
    return count if graph.is_directed() else count // 2


def test_direction_checked_at_entry():
    g, _, _ = network('strong', 'plain')
    for name in set(measures.measures) - DIRECTED:
        with np.testing.assert_raises_regex(ValueError, 'root' if name == 'number_spanning_trees' else 'undirected'):
            measures.measures[name](g)
    for names, registry, run in [(['ns_node', 'ns_line_edge'], attacks.methods, attacks.run_attack_method),
                                 (['ns_node'], defenses.methods, defenses.run_defense_method)]:
        for name in names:
            for k in (0, 1):
                with np.testing.assert_raises_regex(ValueError, 'undirected'):
                    run(g, name, k=k)
            with np.testing.assert_raises_regex(ValueError, 'undirected'):
                registry[name](g, k=1)
    for cls in (attacks.Attack, defenses.Defense, Cascading):
        with np.testing.assert_raises_regex(ValueError, 'undirected'):
            cls(g, runs=1, steps=0, robust_measure='spectral_gap')


def test_no_implicit_unit_weights():
    g = nx.path_graph(3)
    with np.testing.assert_raises_regex(ValueError, 'distance'):
        service.delivery(g, [(0, 1, 1)], blocked_edges=list(g.edges), edge_fields={'distance': 'missing'})
    with np.testing.assert_raises_regex(ValueError, 'strength'):
        structure.vertex_score(g, 'absent', 'degree', edge_fields={'strength': 'missing'})
    for fn in (measures.spectral_radius, measures.avg_distance, attacks.get_node_id, defenses.add_edge_degree):
        with np.testing.assert_raises_regex(ValueError, 'strength|distance'):
            fn(g, edge_fields={'strength': 'w', 'distance': 'd'})


def test_positive_strength_support():
    for shape in ('connected', 'strong'):
        g, fields, attrs = network(shape, 'strength')
        g[4][5]['traffic'] = 0
        for k in [0, 1]:
            with np.testing.assert_raises_regex(ValueError, 'connected'):
                attacks.run_attack_method(g, 'netmelt_edge', k=k, edge_fields=fields)
            with np.testing.assert_raises_regex(ValueError, 'connected'):
                defenses.run_defense_method(g, 'add_edge_netgel', k=k, edge_fields=fields, edge_attributes=attrs)


def checks(g, fields, attrs):
    """Yield family, operation, expected rejection (if any), and a fresh invocation."""
    directed = g.is_directed()
    undirected = 'undirected' if directed else None
    connected = nx.is_strongly_connected(g) if directed else nx.is_connected(g)
    split = not nx.is_weakly_connected(g) if directed else not connected
    perron = None if connected else 'connected'
    trips = [(0, 6, 3), (1, 2, 1)]
    opts = dict(edge_fields=fields)
    fresh = dict(edge_fields=fields, edge_attributes=attrs or None)
    yield 'generator', 'rewired_graph', None, lambda: graphs.rewired_graph(
        g, seed=4, edge_fields=fields, edge_attributes=attrs)
    for name in measures.measures:
        tree = directed and name == 'number_spanning_trees'
        reject = undirected if name not in DIRECTED and not tree else None
        params = {'root': 0} if tree else {}
        yield 'measure', name, reject, lambda: measures.run_measure(g, name, **params, **opts)
        scale = dict(normalized=True, **params)
        if name == 'average_inverse_distance':
            scale['ideal_efficiency'] = 1.
        role = {'average_distance': 'distance', 'diameter': 'distance', 'spectral_radius': 'strength',
                'natural_connectivity': 'strength', 'average_clustering_coefficient': 'strength',
                'algebraic_connectivity': 'conductance'}.get(name)
        if role in fields:
            scale['weight_bound'] = 3
        if name in ('spectral_scaling', 'generalized_robustness_index', 'number_spanning_trees'):
            reject = reject or 'normalized'
        if name == 'average_clustering_coefficient' and 'strength' not in fields:
            reject = reject or 'weight_bound'
        yield 'normalized', name, reject, lambda: measures.run_measure(g, name, **scale, **opts)
    for name in [*attacks.methods, *(k for k, original in NAMED_POLICIES.items() if original in attacks.methods)]:
        reject = policy_error(g, name)
        yield 'attack', name, reject, lambda: attacks.run_attack_method(g, name, 1, seed=4, **opts)
    for name in [*defenses.methods, *(k for k, original in NAMED_POLICIES.items() if original in defenses.methods)]:
        reject = policy_error(g, name)
        yield 'defense', name, reject, lambda: defenses.run_defense_method(g, name, 1, seed=4, **fresh)
    run = dict(runs=1, steps=2, seed=4, **opts)
    for name in ('SIS', 'SIR'):
        yield 'simulation', name, None, lambda: Diffusion(g, name, c=.3, **run).run_simulation()
    settings = dict(independent_cascade=dict(seeds=[0]), linear_threshold=dict(seeds=[0], threshold=.5),
                    competitive_cascade=dict(message_seeds={1: [0], 2: [2]}),
                    voter=dict(initial_state={i: i % 2 for i in g}))
    assert set(settings) == Influence.models
    for name, params in settings.items():
        yield 'simulation', name, None, lambda: Influence(
            g, name, **params, **run).run_simulation()
    for name in ('motter_lai', 'crucitti', 'legacy_redistribution'):
        yield 'simulation', name, None, lambda: Cascading(g, name, k_a=1, **run).run_simulation()
    for allocation in ('degree', 'greedy', 'proportional', 'max_flow'):
        yield 'simulation', 'local_load_sharing.' + allocation, None, lambda: Cascading(
            g, 'local_load_sharing', allocation=allocation, k_a=1, **run).run_simulation()
    yield 'simulation', 'Attack', None, lambda: attacks.Attack(g, **run).run_simulation()
    yield 'simulation', 'Defense', None, lambda: defenses.Defense(
        g, defense='add_edge_random', k_d=1, edge_attributes=attrs or None, **run).run_simulation()
    yield 'service', 'delivery', None, lambda: service.delivery(g, trips, **opts)
    yield 'service', 'alternative_paths', None, lambda: service.alternative_paths(g, 0, 6, **opts)
    yield 'service', 'pair_service', None, lambda: service.pair_service(g, g, **opts)
    yield 'structure', 'specified_pair_reachability', None, lambda: structure.specified_pair_reachability(g, trips)
    for kind in ('edge', 'vertex'):
        yield 'structure', 'disjoint_paths.' + kind, None, lambda: structure.disjoint_paths(g, 0, 6, kind)
    for kind in ('degree', 'strength', 'eigenvector', 'katz', 'pagerank', 'harmonic', 'betweenness', 'core'):
        reject = perron if directed and kind == 'eigenvector' else None
        yield 'vertex_score', kind, reject, lambda: structure.vertex_score(g, 1, kind, **opts)
    for kind in ('degree', 'product', 'sum', 'min', 'max', 'betweenness'):
        yield 'edge_score', kind, None, lambda: structure.edge_score(g, (0, 1), kind, **opts)
    for kind in ('core', 'shell', 'truss', 'vertex', 'edge'):
        yield 'subgraph_size', kind, None if kind in ('core', 'shell') else undirected, lambda: structure.subgraph_size(g, kind, 2)
    yield 'structure', 'modularity', None, lambda: structure.modularity(g, [{0, 1, 2}, {3, 4, 5, 6}], **opts)
    yield 'structure', 'conductance', None, lambda: structure.conductance(g, [0, 1], **opts)
    yield 'structure', 'alternative_betweenness', None, lambda: structure.alternative_betweenness(
        g, k=2, node=1, **opts)
    yield 'structure', 'fault_tolerant_routes', None, lambda: structure.fault_tolerant_routes(g, 7, 1)
    yield 'helper', 'get_sparse_graph', None, lambda: utils.get_sparse_graph(g, **opts)
    yield 'helper', 'get_shortest_path_statistics', None, lambda: utils.get_shortest_path_statistics(g, **opts)
    yield 'helper', 'get_largest_component_size', None, lambda: utils.get_largest_component_size(g)
    yield 'helper', 'get_adjacency_spectrum', undirected, lambda: utils.get_adjacency_spectrum(g, k=2, **opts)
    yield 'helper', 'get_laplacian_spectrum', undirected, lambda: utils.get_laplacian_spectrum(g, k=2, **opts)
    yield 'helper', 'get_laplacian', undirected, lambda: utils.get_laplacian(g, **opts)
    yield 'helper', 'leading_eigenpair', perron, lambda: leading_eigenpair(g, **opts)
    yield 'helper', 'get_edge_spectral_scores', perron, lambda: get_edge_spectral_scores(g, **opts)
    yield 'helper', 'spectral_candidates', 'connected' if directed or perron else None, lambda: spectral_candidates(
        g, modes=1, **fresh)
    yield 'helper', 'cut_indices', undirected, lambda: indices.cut_indices(g, **opts)
    yield 'helper', 'natural_bounds', undirected, lambda: indices.natural_bounds(g, 2, **opts)
    reject = 'connected' if directed or perron else None
    yield 'helper', 'resistance_bounds', reject, lambda: indices.resistance_bounds(g, 2, **opts)
    yield 'helper', 'resistance_estimates', reject, lambda: indices.resistance_estimates(
        g, [(0, 3)], probes=4, seed=4, **fresh)
    yield 'failures', 'nearby_groups', None, lambda: nearby_groups(g, 2)
    for kind in ('node', 'edge', 'both'):
        yield 'failures', 'count.' + kind, None, lambda: sample_failures(g, asset=kind, count=1, seed=4, **opts)
        p = None if kind == 'edge' and 'probability' in fields else .5
        yield 'failures', 'probability.' + kind, None, lambda: sample_failures(
            g, asset=kind, probability=p, seed=4, **opts)
    for name, options in (
            ('groups', dict(groups=[[0, 1], [5, 6]], count=1)),
            ('regimes', dict(regimes=[(.7, 0.), (.3, 1.)])),
            ('radius', dict(positions={i: (i, 0) for i in g}, centers=[(0, 0)], radius=1.5)),
            ('polygon', dict(positions={i: (i, 0) for i in g}, polygon=[(-1, -1), (2, -1), (2, 1), (-1, 1)])),
            ('hazard', dict(positions={i: (i, 0) for i in g}, centers=[(0, 0)], hazard=lambda d: int(d < 2)))):
        yield 'failures', name, None, lambda: sample_failures(g, seed=4, **options, **opts)
    starts = dict(settings, SIS=dict(infected=[0]), SIR=dict(infected=[0]), motter_lai={}, crucitti={},
                  local_load_sharing={})
    outputs = dict(motter_lai=['reachable_pairs'], crucitti=['network_efficiency'],
                   local_load_sharing=['served_load', 'lost_load', 'pending_load'])
    for name, params in starts.items():
        metrics = outputs.get(name, ['active_count'] if name in settings else [
            'infected_count', 'peak_infected', 'prevalence', 'recovered_count'])
        case = {'timeline': [{'start': name, **params}, {'advance': 1}]}
        yield 'timeline', name, None, lambda: evaluate(g, metrics=metrics, scenarios=case, seed=4, **opts)
    cases = [{'remove_edges': [(0, 1)], 'weight': .25}, {'remove_nodes': [6], 'weight': .75}]
    for aggregate in ['mean', 'min', 'max']:
        yield 'aggregate', aggregate, None, lambda: evaluate(
            g, metrics='reachable_pairs', scenarios=cases, aggregate=aggregate, **opts)
    for key in ('by_measure', 'largest_component', 'raise'):
        reject = 'connected' if key == 'raise' and split else None
        yield 'evaluation', key, reject, lambda: evaluate(g, metrics='component_count', disconnected=key, **opts)
    for method, solver in [('ranked', None), ('greedy', None), ('joint', 'enumerate'), ('joint', 'beam')]:
        for action in ('remove_node', 'remove_edge', 'add_edge', 'protect_node', 'protect_edge', 'portfolio',
                       'replacement', 'fixed_endpoint', 'degree_preserving'):
            rewire = action in ('replacement', 'fixed_endpoint', 'degree_preserving')
            options = dict(method=method, solver=solver, seed=4, **fresh)
            if action == 'portfolio':
                options['candidates'] = [{'protected_nodes': [0]}, {'protected_nodes': [3]}]
            if rewire:
                options.update(mode=action, budget_unit='swaps' if action == 'degree_preserving' else 'replacements')
            yield solver or method, action, None, lambda: optimize(
                g, 'rewire_edge' if rewire else action, 1, 'reachable_pairs', 'maximize', **options)
    for action in ('add_edge', 'remove_edge'):
        yield 'miobi', action, undirected, lambda: optimize(
            g, action, 1, 'natural_connectivity', 'maximize', method='miobi', **fresh)
    yield 'edgerewire', 'degree_preserving', undirected or perron, lambda: optimize(
        g, 'rewire_edge', 1, 'algebraic_connectivity', 'maximize', method='edgerewire',
        mode='degree_preserving', budget_unit='swaps', **fresh)
    for key in ('first_order', 'probes', 'low_rank'):
        flags = {'update': 'low_rank'} if key == 'low_rank' else {'screen': {'method': key, 'keep': 2}}
        metric = 'spectral_radius' if key == 'first_order' else 'number_spanning_trees'
        yield 'numerics', key, undirected or (perron if key == 'probes' else None), lambda: optimize(
            g, 'add_edge', 1, metric, 'maximize', seed=4, numerics=flags, **fresh)
    yield 'budget', 'cost', None if 'cost' in fields else 'cost', lambda: optimize(
        g, 'add_edge', 1, 'reachable_pairs', 'maximize', budget_unit='cost', **fresh)
    for key in ('allow', 'preserve', 'require'):
        yield 'feasibility', key, 'connect' if key == 'require' and split else None, lambda: evaluate(
            g, plan={'actions': [{'added': [(0, 3)], 'attributes': [attrs]}]},
            metrics='component_count', connectivity=key, **opts)
    args = dict(vertex_score=dict(node=1, kind='degree'), edge_score=dict(edge=(0, 1), kind='degree'),
                eccentricity=dict(node=1), specified_pair_reachability=dict(pairs=trips),
                disjoint_paths=dict(source=0, target=6), alternative_betweenness=dict(node=1, k=2),
                triangle_support=dict(edge=(0, 1)), delivered=dict(trips=trips), detection_delay=dict(miss=10),
                fault_tolerant_routes=dict(hops=7, failures=1), subgraph_size=dict(kind='core', k=2),
                boundary_size=dict(group=[0, 1]), modularity=dict(communities=[[0, 1, 2], [3, 4, 5, 6]]),
                link_resistance=dict(measure='effective_resistance', source=0, target=6),
                log_count=dict(measure='number_spanning_trees', log=True),
                relative_gap=dict(measure='spectral_gap', relative=True),
                scaled_laplacian=dict(measure='algebraic_connectivity', laplacian='normalized'),
                pair_share=dict(measure='reachable_pairs', normalized=True),
                component_share=dict(measure='largest_connected_component', normalized=True))
    if 'conductance' in fields:
        args['relative_conductance'] = dict(weight_bound=3)
    if directed:
        args['number_spanning_trees'] = dict(root=0)
        args['log_count']['root'] = 0
    nodes = ('degree', 'weighted_degree', 'eigenvector', 'katz', 'pagerank', 'harmonic', 'betweenness', 'core_number')
    edges = ['edge_betweenness']
    for prefix in ('edge_degree', 'weighted_edge_degree'):
        edges.extend(prefix + suffix for suffix in ('', '_product', '_sum', '_min', '_max'))
    for name in nodes:
        args[name] = dict(node=1)
    for name in edges:
        args[name] = dict(edge=(0, 1))
    sizes = ('k_core_size', 'k_shell_size', 'k_truss_size', 'k_vertex_connected_size', 'k_edge_connected_size')
    paths = ('node_disjoint_paths', 'edge_disjoint_paths')
    for name in sizes:
        args[name] = dict(k=2)
    for name in paths:
        args[name] = dict(source=0, target=6)
    extra = ('reachable_pair_retention reachable_pairs operating_fraction component_count requested delivered lost_demand '
             'reachable_demand delivery_fraction retained_efficiency detour_fraction detection_delay edge_expansion '
             'toughness vertex_integrity scattering_number vertex_tenacity link_resistance log_count '
             'resistance_decrease bridges articulation_points relative_gap relative_conductance '
             'operating_edge_fraction available_capacity_fraction reference_pair_fraction pair_share '
             'reference_efficiency_ratio scaled_laplacian component_share').split()
    for name in [*measures.measures, *structure.structural_scores, *extra, *nodes, *edges, *sizes, *paths]:
        reject = undirected if name in UNDIRECTED_METRICS else None
        if name == 'eigenvector' and directed:
            reject = perron
        if name == 'available_capacity_fraction' and 'capacity' not in fields:
            reject = reject or 'capacity'
        options = {name: args[name]} if name in args else {}
        if name in ('requested', 'lost_demand', 'reachable_demand', 'delivery_fraction'):
            options[name] = args['delivered']
        yield 'metric', name, reject, lambda: evaluate(g, metrics=options or name, seed=4, **opts)


@lru_cache(maxsize=128)
def best_reachability(directed, nodes, edges, action):
    """Independent one-edit optimum. The support matrix varies weights on the same topologies."""
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    best = reachable(graph)
    # With no outage, removal and protection cannot improve on doing nothing.
    if action not in ('add_edge', 'replacement', 'fixed_endpoint', 'degree_preserving'):
        return best
    size = 2 if action == 'degree_preserving' else 1
    missing = list(nx.non_edges(graph))
    for old in combinations(edges, 0 if action == 'add_edge' else size):
        for new in combinations(missing, size):
            if size == 2:
                endpoints = {v for edge in old for v in edge}
                if len(endpoints) != 4 or endpoints != {v for edge in new for v in edge}:
                    continue
            if action == 'fixed_endpoint':
                shared = any(u == v for u, v in zip(old[0], new[0])) if directed else set(old[0]) & set(new[0])
                if not shared:
                    continue
            candidate = graph.copy()
            candidate.remove_edges_from(old)
            candidate.add_edges_from(new)
            if directed and size == 2 and dict(candidate.in_degree()) != dict(graph.in_degree()):
                continue
            best = max(best, reachable(candidate))
    return best


def check_search(graph, final, family, name, result):
    """Check the allowed edit and independently verify an exact search's claim."""
    assert result['feasible'] and result['before'] == reachable(graph)
    assert len(result['actions']) == result['spent'] == 1 - result['remaining']
    if result['spent']:
        change = result['actions'][0]
        assert change['cost'] == 1
        removed = list(change.get('removed', []))
        added = list(change.get('added', []))
        if name in ('replacement', 'fixed_endpoint', 'degree_preserving'):
            assert len(removed) == len(added) == (2 if name == 'degree_preserving' else 1)
            if name == 'fixed_endpoint':
                if graph.is_directed():
                    assert any(u == v for u, v in zip(removed[0], added[0]))
                else:
                    assert set(removed[0]) & set(added[0])
            if name == 'degree_preserving':
                assert dict(graph.degree()) == dict(final.degree())
                if graph.is_directed():
                    assert dict(graph.in_degree()) == dict(final.in_degree())
        else:
            key = dict(add_edge='added', cost='added', remove_edge='removed', remove_node='removed_nodes',
                       portfolio='protected_nodes', protect_node='protected_nodes', protect_edge='protected_edges')
            assert len(change[key[name]]) == 1
    if family == 'enumerate':
        assert result['metadata']['optimal']
        assert result['after'] == best_reachability(graph.is_directed(), tuple(graph), tuple(graph.edges), name)


def reference_scores(g, fields):
    """Compute each answer once for the graph and reuse it across interfaces."""
    n = len(g)
    directed = g.is_directed()
    scores = matrix_scores(g, fields)
    sizes = [len(group) for group in nx.connected_components(g.to_undirected())]
    scores.update(component_count=len(sizes), largest_connected_component=max(sizes),
                  component_share=max(sizes) / n, binary_connectivity=int(len(sizes) == 1),
                  reachable_pairs=reachable(g), requested=4, reachable_demand=1 + 3 * nx.has_path(g, 0, 6))
    scores['specified_pair_reachability'] = scores['reachable_demand'] / scores['requested']
    scores['pair_share'] = scores['reachable_pairs'] / (n * (n - 1) // (1 if directed else 2))
    scores['reference_pair_fraction'] = scores['pair_share']

    # Node 1 and edge (0, 1) are the targets in checks(). Exclude the link from both endpoint sums.
    for prefix, key in [('', None), ('weighted_', fields.get('strength'))]:
        a, b = (g.degree(node, weight=key) for node in (0, 1))
        weight = g[0][1][key] if key else 1
        scores[prefix + 'degree'] = b
        scores[prefix + 'edge_degree'] = a + b - 2 * weight
        for kind, value in [('product', a * b), ('sum', a + b), ('min', min(a, b)), ('max', max(a, b))]:
            scores[prefix + 'edge_degree_' + kind] = value
    scores['vertex_score'] = scores['weighted_degree'] / ((n - 1) * (2 if directed else 1))
    scores['edge_score'] = scores['weighted_edge_degree']
    vertex = dict(degree=scores['vertex_score'], strength=scores['weighted_degree'])
    edge = {kind: scores['weighted_edge_degree_' + kind] for kind in ('product', 'sum', 'min', 'max')}
    edge['degree'] = scores['edge_score']

    # The normalized calls in checks() use a bound of three for mapped weights.
    length = 3 if 'distance' in fields else 1
    strength = 3 if 'strength' in fields else 1
    wire = 3 if 'conductance' in fields else 1
    mean = n / 2 if directed else (n + 1) / 3
    scales = dict(largest_connected_component=n, average_inverse_distance=1,
                  average_distance=mean * length, diameter=(n - 1) * length, spectral_radius=(n - 1) * strength)
    if not directed:
        complete = np.r_[(n - 1) * strength, np.full(n - 1, -strength)]
        scores['relative_gap'] = scores['spectral_gap'] / scores['spectral_radius']
        scales.update(spectral_gap=scores['spectral_radius'] * n / (n - 1),
                      natural_connectivity=np.log(np.mean(np.exp(complete))),
                      algebraic_connectivity=n * wire, effective_resistance=n * (n - 1) / 2)
    normalized = {name: scores[name] / scale if scores[name] is not None else None
                  for name, scale in scales.items()}
    return dict(measure=scores, metric=scores, normalized=normalized, vertex_score=vertex, edge_score=edge,
                structure=dict(specified_pair_reachability=scores['specified_pair_reachability']))


def check_answer(g, fields, family, name, result, answers):
    """Record which successful calls have an independent answer or a replay check."""
    if name in answers.get(family, {}):
        expected = answers[family][name]
        value = result['scores'][name] if family == 'metric' else result
        exact = isinstance(expected, int) or name in ('specified_pair_reachability', 'pair_share')
        if expected is None or value is None or exact:
            assert value == expected, (value, expected)
        else:
            # Direct measures round to two decimal places. Evaluation retains full precision.
            tolerance = .00501 if family in ('measure', 'normalized') else 1e-9
            assert np.isclose(value, expected, atol=tolerance, rtol=1e-8), (value, expected)
        return 'reference'
    if family in ('evaluation', 'feasibility'):
        count = answers['metric']['component_count']
        if family == 'feasibility' and not nx.has_path(g.to_undirected(), 0, 3):
            count -= 1
        assert result['scores']['component_count'] == (1 if name == 'largest_component' else count)
        return 'reference'
    if family == 'aggregate':
        outage = g.copy()
        outage.remove_edge(0, 1)
        a, b = reachable(outage), reachable(g.subgraph(set(g) - {6}))
        assert [case['scores']['reachable_pairs'] for case in result['cases']] == [a, b]
        expected = dict(mean=.25*a + .75*b, min=min(a, b), max=max(a, b))
        assert result['scores']['reachable_pairs'] == expected[name]
        return 'reference'
    if family in ('attack', 'defense'):
        method = NAMED_POLICIES.get(name, name)
        if method in ('id_node', 'rd_node', 'id_edge', 'rd_edge'):
            key = None if name in ('degree', 'edge_degree_product') else fields.get('strength')
            degree = dict(g.degree(weight=key))
            if method.endswith('_node'):
                expected = max(g, key=degree.get)
            else:
                expected = max(g.edges, key=lambda e: degree[e[0]] * degree[e[1]])
            assert result == [expected]
            return 'reference'
    if family == 'simulation' and name == 'linear_threshold':
        # Every strength on these graphs is at least one. The threshold is one half.
        distances = nx.single_source_shortest_path_length(g, 0)
        assert result == [sum(d <= step for d in distances.values()) for step in range(3)]
        return 'reference'
    if family in ('ranked', 'greedy', 'enumerate', 'beam', 'budget'):
        replay = evaluate(g, result, trace='graph')
        final = replay['cases'][0]['trace'][-1]['graph']
        assert result['after'] == replay['scores']['reachable_pairs'] == reachable(final)
        check_search(g, final, family, name, result)
        return 'reference+equivalence'
    if family in ('miobi', 'edgerewire', 'numerics'):
        objective = result['metadata']['objective']
        replay = evaluate(g, result, trace='graph')
        final = replay['cases'][0]['trace'][-1]['graph']
        assert np.isclose(replay['scores'][objective], result['after'])
        assert np.isclose(result['before'], answers['metric'][objective], rtol=1e-8)
        assert np.isclose(result['after'], matrix_scores(final, fields)[objective], rtol=1e-8)
        return 'reference+equivalence'
    return 'support'


def check_value(g, fields, family, name, result, answers=None):
    status = check_support(g, fields, family, name, result)
    if answers is None:
        answers = reference_scores(g, fields)
    return status, check_answer(g, fields, family, name, result, answers)


def check_support(g, fields, family, name, result):
    connected = nx.is_strongly_connected(g) if g.is_directed() else nx.is_connected(g)
    if family == 'metric':
        value = result['scores'][name]
        status = result['cases'][0]['status'][name]
        assert status == ('undefined' if value is None else 'infinite' if np.isinf(value) else 'ok')
        if not connected:
            if name in ('radius', 'eccentricity'):
                sources = g if name == 'radius' else [1]
                assert (value is not None) == any(len(nx.descendants(g, u)) == len(g) - 1 for u in sources)
            if name in ('relative_conductance', 'resistance_decrease'):
                assert value is None
            if name == 'log_count' and len(nx.descendants(g, 0)) < len(g) - 1:
                assert value == -np.inf
            if name == 'link_resistance':
                assert value == np.inf
        if name not in measures.measures:
            return status
        result = value
    if family in ('measure', 'normalized', 'metric'):
        if not connected:
            if name in ('average_distance', 'diameter', 'spectral_scaling', 'generalized_robustness_index'):
                assert result is None
                return 'undefined'
            if name == 'number_spanning_trees':
                assert (result > 0) == (len(nx.descendants(g, 0)) == len(g) - 1)
            if name in ('algebraic_connectivity', 'node_connectivity', 'edge_connectivity'):
                assert result == 0
            if name == 'effective_resistance':
                assert result == np.inf
                return 'infinite'
        assert np.isfinite(result)
    elif family == 'attack':
        assert len(result) == 1
        assert result[0] in (g.nodes if NAMED_POLICIES.get(name, name).endswith('_node') else g.edges)
    elif family == 'defense':
        if NAMED_POLICIES.get(name, name).endswith('_node'):
            assert len(result) == 1 and result[0] in g
        else:
            assert len(result['added']) == 1 and not g.has_edge(*result['added'][0])
            if name.startswith('rewire'):
                assert len(result['removed']) == 1 and g.has_edge(*result['removed'][0])
            if fields:
                assert result['attributes'] == [dict.fromkeys(fields.values(), 1)]
    elif family == 'simulation':
        assert len(result) == 3 and np.all(np.isfinite(result))
        if name != 'crucitti':
            assert all(0 <= v <= len(g) and int(v) == v for v in result)
        if name in ('SIR', 'independent_cascade', 'linear_threshold', 'competitive_cascade'):
            assert result == sorted(result)
        if name == 'SIR':
            assert result[0] == 0
    elif family in ('ranked', 'greedy', 'enumerate', 'beam', 'miobi', 'edgerewire', 'numerics', 'budget'):
        assert 0 <= result['spent'] <= 1 and np.isfinite(result['after'])
        assert result['after'] >= result['before'] - 1e-10
    elif family == 'timeline':
        scores = result['scores']
        assert all(np.isfinite(v) for v in scores.values())
        assert all(0 <= v <= len(g) for key, v in scores.items() if key.endswith('_count'))
        if name in ('SIR', 'SIS'):
            assert scores['infected_count'] + scores['recovered_count'] <= len(g)
            assert scores['prevalence'] == scores['infected_count'] / len(g)
            assert scores['infected_count'] <= scores['peak_infected'] <= len(g)
        if name == 'local_load_sharing':
            initial = sum(d for _, d in g.degree(weight=fields.get('strength')))
            assert np.isclose(sum(scores.values()), initial)
    elif family == 'failures' and name == 'nearby_groups':
        assert sorted(v for group in result for v in group) == sorted(g)
        assert all(1 <= len(group) <= 2 for group in result)
    elif family == 'failures':
        assert len(result) == 1 and set(result[0]) <= {'remove_nodes', 'remove_edges'}
    elif family == 'generator':
        assert dict(g.degree()) == dict(result.degree())
        if g.is_directed():
            assert dict(g.in_degree()) == dict(result.in_degree())
            assert dict(g.out_degree()) == dict(result.out_degree())
    elif family == 'service':
        if name == 'pair_service':
            assert all(np.isclose(v, 1) for v in result.values())
        if name == 'delivery':
            assert result['reachable_demand'] == 1 + 3 * nx.has_path(g, 0, 6)
        if name == 'alternative_paths':
            assert bool(result) == nx.has_path(g, 0, 6)
    elif family == 'structure' and name.startswith('disjoint_paths'):
        assert (result > 0) == nx.has_path(g, 0, 6)
    elif family == 'helper' and name == 'get_sparse_graph':
        assert np.array_equal(result.toarray(), nx.to_numpy_array(g, weight=fields.get('strength')))
    elif family in ('vertex_score', 'edge_score', 'structure', 'subgraph_size'):
        assert np.isfinite(result)
    else:
        assert result is not None
    return 'ok'


def required_operations():
    """Keep the expected calls independent of the loops that produce them."""
    from .test_contracts import EXPECTED

    measures = ('node_connectivity edge_connectivity diameter average_distance average_inverse_distance '
                'average_vertex_betweenness average_edge_betweenness average_clustering_coefficient '
                'largest_connected_component spectral_radius spectral_gap natural_connectivity spectral_scaling '
                'generalized_robustness_index algebraic_connectivity number_spanning_trees effective_resistance')
    nodes = ' ns_node pr_node eig_node id_node rd_node ib_node rb_node rnd_node '
    processes = 'SIS SIR independent_cascade linear_threshold competitive_cascade voter motter_lai crucitti '
    actions = 'remove_node remove_edge add_edge protect_node protect_edge portfolio replacement fixed_endpoint degree_preserving'
    groups = dict(
        generator='rewired_graph', measure=measures, normalized=measures,
        metric=EXPECTED['metric'] + ' disjoint_paths vertex_score edge_score subgraph_size detection_delay '
                                    'link_resistance log_count relative_gap pair_share scaled_laplacian component_share',
        attack=EXPECTED['attack'] + nodes + 'netmelt_edge ns_line_edge pr_line_edge eig_line_edge deg_line_edge '
                                            'id_edge rd_edge ib_edge rb_edge rnd_edge',
        defense=EXPECTED['defense'] + nodes + 'add_edge_netgel add_edge_pr add_edge_eig add_edge_deg',
        simulation=processes + 'legacy_redistribution Attack Defense local_load_sharing.degree '
                               'local_load_sharing.greedy local_load_sharing.proportional local_load_sharing.max_flow',
        service='delivery alternative_paths pair_service',
        structure='specified_pair_reachability disjoint_paths.edge disjoint_paths.vertex modularity conductance '
                  'alternative_betweenness fault_tolerant_routes',
        vertex_score='degree strength eigenvector katz pagerank harmonic betweenness core',
        edge_score='degree product sum min max betweenness', subgraph_size='core shell truss vertex edge',
        helper='get_sparse_graph get_shortest_path_statistics get_largest_component_size get_adjacency_spectrum '
               'get_laplacian_spectrum get_laplacian leading_eigenpair get_edge_spectral_scores spectral_candidates '
               'cut_indices natural_bounds resistance_bounds resistance_estimates',
        failures='nearby_groups count.node probability.node count.edge probability.edge count.both probability.both '
                 'groups regimes radius polygon hazard',
        timeline=processes + 'local_load_sharing', aggregate='mean min max', evaluation='by_measure largest_component raise',
        ranked=actions, greedy=actions, enumerate=actions, beam=actions, miobi='add_edge remove_edge',
        edgerewire='degree_preserving', numerics='first_order probes low_rank', budget='cost',
        feasibility='allow preserve require')
    return {(family, name) for family, names in groups.items() for name in names.split()}


# Keep evidence requirements separate from the functions computing the answers.
_SCORES = set(('diameter average_distance average_inverse_distance largest_connected_component spectral_radius '
               'spectral_gap natural_connectivity algebraic_connectivity effective_resistance').split())
_REFERENCES = {
    'measure': _SCORES | {'number_spanning_trees'},
    'normalized': _SCORES,
    'metric': _SCORES | set(('number_spanning_trees component_count component_share binary_connectivity reachable_pairs '
                             'requested reachable_demand specified_pair_reachability reference_pair_fraction pair_share '
                             'degree weighted_degree vertex_score edge_score relative_gap').split()) |
              {prefix + suffix for prefix in ('edge_degree', 'weighted_edge_degree')
               for suffix in ('', '_min', '_max', '_product', '_sum')},
    'structure': {'specified_pair_reachability'},
    'vertex_score': {'degree', 'strength'},
    'edge_score': {'degree', 'min', 'max', 'product', 'sum'},
    'simulation': {'linear_threshold'},
}


def required_check(family, name):
    if family in ('ranked', 'greedy', 'enumerate', 'beam', 'budget', 'miobi', 'edgerewire', 'numerics'):
        return 'reference+equivalence'
    if family in ('evaluation', 'feasibility', 'aggregate') or name in _REFERENCES.get(family, ()):
        return 'reference'
    if family in ('attack', 'defense') and NAMED_POLICIES.get(name, name) in ('id_node', 'rd_node', 'id_edge', 'rd_edge'):
        return 'reference'
    return 'support'


def audit(weights=WEIGHTS):
    required = required_operations()
    for shape, weight in product(SHAPES, weights):
        g, fields, attrs = network(shape, weight)
        original = g.copy()
        for registry in (attacks.get_attack_methods, defenses.get_defense_methods):
            expected = [key for key in registry() if not policy_error(g, key)]
            assert list(registry(graph=g, edge_fields=fields)) == expected
        answers = reference_scores(g, fields)
        operations = set()
        for family, name, reject, call in checks(g, fields, attrs):
            key = family, name, shape, weight
            assert (family, name) not in operations, key
            operations.add((family, name))
            if reject:
                with np.testing.assert_raises_regex(ValueError, reject, msg=str(key)):
                    call()
                status, check = 'rejected', 'support'
            else:
                try:
                    status, check = check_value(g, fields, family, name, call(), answers)
                    assert check == required_check(family, name), (key, check)
                except Exception as error:
                    raise AssertionError(key) from error
            assert nx.utils.graphs_equal(g, original), key
            yield (*key, status, check)
        assert operations == required, (shape, weight, required ^ operations)


def test_incorrect_results():
    # Plausible shapes alone cannot establish correctness.
    graph, fields, _ = network('connected', 'plain')
    wrong = dict(scores={'reachable_pairs': -77}, cases=[dict(status={'reachable_pairs': 'ok'})])
    for family, name, result in [('attack', 'degree', [5]), ('defense', 'degree', [5]),
                                 ('simulation', 'SIR', [90, 95, 100]), ('simulation', 'SIR', [0, 2, 1]),
                                 ('metric', 'reachable_pairs', wrong)]:
        with np.testing.assert_raises(AssertionError):
            check_value(graph, fields, family, name, result)


def test_incorrect_scores():
    graph, fields, _ = network('connected', 'combined')
    # These wrong answers have the right type, range and status.
    for family, name in [('measure', 'number_spanning_trees'), ('normalized', 'spectral_radius'),
                         ('metric', 'effective_resistance'), ('metric', 'weighted_edge_degree'),
                         ('edge_score', 'product'), ('vertex_score', 'strength')]:
        result = dict(scores={name: 1}, cases=[dict(status={name: 'ok'})]) if family == 'metric' else 1
        with np.testing.assert_raises(AssertionError):
            check_value(graph, fields, family, name, result)


def test_false_optimum():
    graph, fields, _ = network('fragmented', 'plain')
    plan = optimize(graph, 'add_edge', 1, 'reachable_pairs', 'maximize', method='joint')
    assert plan['metadata']['optimal'] and plan['after'] == 15
    # Joining an isolate to a triangle is legal and replays correctly, but is suboptimal.
    plan['actions'][0]['added'] = [(0, 6)]
    plan['after'] = 9
    with np.testing.assert_raises(AssertionError):
        check_value(graph, fields, 'enumerate', 'add_edge', plan)


def test_matrix_controls():
    from unittest.mock import patch

    original, answers, references = checks, check_answer, reference_scores

    def omit(g, fields, attrs):
        for row in original(g, fields, attrs):
            if row[0] != 'numerics':
                yield row

    def downgrade(g, fields, family, name, result, references):
        if family == 'numerics':
            return 'support'
        return answers(g, fields, family, name, result, references)

    def missing(g, fields):
        scores = references(g, fields)
        scores['metric'].pop('effective_resistance')
        return scores

    for key, changed, reason in [('checks', omit, 'numerics'), ('check_answer', downgrade, 'numerics'),
                                 ('reference_scores', missing, 'effective_resistance')]:
        with patch(__name__ + '.' + key, changed):
            with np.testing.assert_raises_regex(AssertionError, reason):
                list(audit(['plain']))


def test_capability_matrix():
    for _ in audit():
        pass


def test_policy_orders():
    # The first edit can change whether a spectral selector is admissible.
    metrics = ['component_count', 'largest_connected_component', 'reachable_pairs']
    for shape, weight in product(SHAPES, ('plain', 'combined')):
        graph, fields, attrs = network(shape, weight)
        original = graph.copy()

        def replay(steps):
            return evaluate(graph, scenarios=dict(timeline=steps), edge_fields=fields,
                            edge_attributes=attrs or None, trace='graph', seed=11, metrics=metrics)

        for attack, defense, reverse in product(attacks.methods, defenses.methods, [False, True]):
            steps = [dict(attack=attack), dict(defense=defense)]
            first, second = attack, defense
            if reverse:
                steps.reverse()
                first, second = second, first
            error = policy_error(graph, first)
            if not error:
                after = replay(steps[:1])['cases'][0]['trace'][-1]['graph']
                error = policy_error(after, second)
            key = shape, weight, steps
            if error:
                with np.testing.assert_raises_regex(ValueError, error, msg=str(key)):
                    replay(steps)
            else:
                report = replay(steps)
                final = report['cases'][0]['trace'][-1]['graph']
                sizes = [len(group) for group in nx.connected_components(final.to_undirected())]
                assert report['scores'] == dict(component_count=len(sizes), largest_connected_component=max(sizes),
                                                reachable_pairs=reachable(final)), key
                assert not nx.number_of_selfloops(final), key
                assert all(set(fields.values()) <= data.keys() for u, v, data in final.edges(data=True)), key
            assert nx.utils.graphs_equal(graph, original), key


def write_audit(filename):
    """Save the tested contract, including all 128 subsets of the seven mapped roles."""
    import csv
    from collections import Counter

    combos = [roles for k in range(2, len(ROLES)) for roles in combinations(ROLES, k)]
    counts, checks = Counter(), Counter()
    with open(filename, 'w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['family', 'operation', 'graph', 'weights', 'outcome', 'check'])
        for family, name, shape, weight, status, check in audit([*WEIGHTS, *combos]):
            label = '+'.join(weight) if isinstance(weight, tuple) else weight
            writer.writerow([family, name, shape, label, status, check])
            checks[check] += 1
            counts[shape, label] += 1

    # Fail if a graph, field combination or group of operations disappears.
    assert len(counts) == len(SHAPES) * (2 ** len(ROLES) + 2)
    assert len(set(counts.values())) == 1
    # Every replay in this matrix must also have an independent score.
    assert set(checks) == {'support', 'reference', 'reference+equivalence'}
    print(sum(counts.values()), 'graph support cases checked', dict(checks))


def test_bad_fields_fail_before_scoring():
    # Topology-only helpers without an edge_fields argument never see an edge mapping.
    topology = {'specified_pair_reachability', 'disjoint_paths.edge', 'disjoint_paths.vertex',
                'fault_tolerant_routes', 'get_largest_component_size', 'nearby_groups'}
    for shape in ('connected', 'strong'):
        for role, key in ROLES.items():
            g, fields, attrs = network(shape, 'combined')
            del g[0][1][key]
            for family, name, reject, call in checks(g, fields, attrs):
                if reject or family == 'subgraph_size' or name in topology and family != 'metric':
                    continue
                with np.testing.assert_raises_regex(ValueError, role, msg=str((family, name))):
                    call()
    for role, invalid in dict(distance=0, strength=-1, conductance=0, capacity=-1,
                              probability=1.1, efficiency=0, cost=1.5).items():
        for value in (invalid, True, np.inf, np.nan):
            g = nx.DiGraph([(0, 1, {'attr': value})])
            with np.testing.assert_raises_regex(ValueError, role):
                measures.run_measure(g, 'spectral_radius', edge_fields={role: 'attr'})


def test_zero_weights_and_singletons():
    from scipy.sparse import csr_matrix

    with np.testing.assert_raises_regex(ValueError, 'symmetric'):
        attacks.get_node_ns(csr_matrix([[0, 1], [0, 0]]), 1)
    for val in (-1, np.inf, np.nan):
        with np.testing.assert_raises_regex(ValueError, 'nonnegative'):
            attacks.get_node_ns(csr_matrix([[0, val], [val, 0]]), 1)
    for cls in (nx.Graph, nx.DiGraph):
        g = nx.empty_graph(1, create_using=cls)
        for name in DIRECTED:
            assert measures.run_measure(g, name) == int(name == "largest_connected_component")
        g.add_edge(0, 1, load=0, seats=0)
        roles = {'strength': 'load', 'capacity': 'seats'}
        assert measures.run_measure(g, 'spectral_radius', edge_fields=roles) == 0
        assert measures.run_measure(g, 'average_inverse_distance', edge_fields=roles) == (
            .5 if g.is_directed() else 1)
        trips = [(0, 1, 4)]
        report = service.delivery(g, trips, edge_fields=roles)
        assert report['reachable_demand'] == 4 and report['delivered'] == 0
        g.add_node(2)
        for name in ('average_distance', 'diameter'):
            assert measures.run_measure(g, name, edge_fields=roles) is None
            with np.testing.assert_raises(nx.NetworkXError):
                measures.run_measure(g, name, edge_fields=roles, raw=True)


def test_scores_during_simulation():
    for shape, weight in product(SHAPES, ('plain', 'combined')):
        g, fields, attrs = network(shape, weight)
        for name in measures.measures:
            for cls, settings in ((attacks.Attack, {}), (Cascading, {'k_a': 1}),
                                  (defenses.Defense, dict(defense='add_edge_random', attack=None, k_d=1,
                                                          edge_attributes=attrs or None))):
                config = dict(runs=1, steps=1, robust_measure=name, edge_fields=fields, seed=8, **settings)
                if g.is_directed() and name not in DIRECTED:
                    with np.testing.assert_raises_regex(ValueError, 'root' if name == 'number_spanning_trees' else 'undirected'):
                        cls(g, **config)
                else:
                    scores = cls(g, **config).run_simulation()
                    assert len(scores) == 2
                    if cls is attacks.Attack:
                        assert scores[0] == measures.run_measure(g, name, edge_fields=fields)


def test_one_way_and_component_examples():
    g = nx.DiGraph([('A', 'B'), ('B', 'A'), ('B', 'C')])
    trips = [('A', 'C', 8), ('C', 'A', 2)]
    assert structure.specified_pair_reachability(g, trips) == .8
    assert np.isclose(measures.avg_inverse_distance(g, raw=True), 3.5 / 6)
    assert measures.spectral_radius(g) == 1
    assert service.pair_service(g, g.subgraph('AB'))['reachable_pair_retention'] == .5
    h = nx.Graph()
    h.add_weighted_edges_from([('A', 'B', 4), ('B', 'C', 6), ('A', 'C', 12)])
    fields = dict(distance='weight')
    assert measures.diameter(h) == 1 and measures.diameter(h, edge_fields=fields) == 10
    h.remove_edges_from([('A', 'C'), ('B', 'C')])
    assert evaluate(h, metrics='average_distance', edge_fields=fields)['scores']['average_distance'] is None
    report = evaluate(h, metrics='average_distance', disconnected='largest_component', edge_fields=fields)
    assert report['scores']['average_distance'] == 4
    assert report['cases'][0]['observed_nodes'] == 2
    assert np.isclose(measures.avg_inverse_distance(h, edge_fields=fields, raw=True), 1/12)
    with np.testing.assert_raises_regex(ValueError, 'baseline objective'):
        optimize(h, 'add_edge', 1, 'average_distance', 'minimize')


def main():
    test_direction_checked_at_entry()
    test_no_implicit_unit_weights()
    test_positive_strength_support()
    test_incorrect_results()
    test_incorrect_scores()
    test_false_optimum()
    test_matrix_controls()
    test_capability_matrix()
    test_policy_orders()
    test_bad_fields_fail_before_scoring()
    test_zero_weights_and_singletons()
    test_scores_during_simulation()
    test_one_way_and_component_examples()


if __name__ == '__main__':
    main()
