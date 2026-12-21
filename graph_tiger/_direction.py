"""Shared direction conventions for scalar scores and intervention policies."""

from math import fsum

import networkx as nx

from graph_tiger._edge_fields import require_graph, require_undirected, validated_graph
from graph_tiger._validation import _PolicyUnavailable, canonical_number, check_bool


UNDIRECTED_POLICIES = {'ns_node', 'ns_line_edge'}
PERRON_POLICIES = {'netmelt_edge', 'add_edge_netgel'}
EIGENVECTOR_POLICIES = {'eig_node', 'eig_line_edge', 'add_edge_eig'}


DEGREE_POLICIES = {'id_node', 'rd_node', 'id_edge', 'rd_edge', 'deg_line_edge', 'add_edge_deg',
                   'add_edge_preferential', 'rewire_edge_preferential', 'rewire_edge_preferential_random'}
RANK_POLICIES = EIGENVECTOR_POLICIES | {'pr_node', 'pr_line_edge', 'add_edge_pr'}
COMPONENT_SCORES = {'largest_connected_component', 'component_count', 'binary_connectivity'}

# Existing policy keys remain valid in saved plans. Explicit degree names select
# counts or strengths even when the same fields are used for several operations.
POLICIES = {
    'degree': 'id_node', 'weighted_degree': 'id_node', 'betweenness': 'ib_node',
    'pagerank': 'pr_node', 'eigenvector': 'eig_node', 'netshield': 'ns_node', 'random_node': 'rnd_node',
    'edge_degree_product': 'id_edge', 'weighted_edge_degree_product': 'id_edge',
    'edge_betweenness': 'ib_edge', 'netmelt': 'netmelt_edge', 'random_edge': 'rnd_edge',
    'line_degree': 'deg_line_edge', 'line_eigenvector': 'eig_line_edge',
    'line_pagerank': 'pr_line_edge', 'line_netshield': 'ns_line_edge',
    'netgel': 'add_edge_netgel', 'add_edge_pagerank': 'add_edge_pr',
    'add_edge_eigenvector': 'add_edge_eig', 'add_edge_degree': 'add_edge_deg'
}
RECALCULATED = {'id_node': 'rd_node', 'ib_node': 'rb_node', 'id_edge': 'rd_edge', 'ib_edge': 'rb_edge'}
BETWEENNESS_POLICIES = {'ib_node', 'rb_node', 'ib_edge', 'rb_edge'}


def policy_method(name, recalculate=False):
    check_bool(recalculate, 'recalculate')
    method = POLICIES.get(name, name)
    if recalculate:
        if method not in RECALCULATED:
            raise ValueError('recalculate requires an initial degree or betweenness policy')
        return RECALCULATED[method]
    return method


def policy_details(name, fields=None, graph=None, *, attack=False, directed=False):
    method = policy_method(name)
    roles = ()
    if method in BETWEENNESS_POLICIES:
        roles = ('distance',)
    elif (method in DEGREE_POLICIES | RANK_POLICIES | PERRON_POLICIES | {'ns_node'}
          and name not in ('degree', 'edge_degree_product') and not method.endswith('_line_edge')):
        roles = ('strength',)
    target = 'node' if method.endswith('_node') else 'edge'
    required = ('edge_attributes',) if fields and method.startswith(('add_edge', 'rewire_edge')) else ()
    locations = {}
    policy = ('attack' if attack else 'defend', 'simulate')
    if attack:
        locations['budget_rule'] = ('attack',)
        if method in BETWEENNESS_POLICIES:
            locations['attack_samples'] = policy
    elif method.startswith(('add_edge', 'rewire_edge')):
        locations['edge_attributes'] = ('evaluate', 'optimize', 'simulate')
    if method in RECALCULATED:
        locations['recalculate'] = policy
    if (directed or (graph is not None and graph.is_directed())) and method in DEGREE_POLICIES | RANK_POLICIES:
        locations['direction'] = policy
    info = dict(target=target, targets=(target,), required=required, parameters=tuple(locations), edge_roles=roles,
                parameter_locations=locations, directed=method not in UNDIRECTED_POLICIES, recalculate=method in RECALCULATED)
    if graph is not None:
        n, edges = len(graph), graph.size()
        missing = n * (n - 1) // (1 if graph.is_directed() else 2) - edges
        bound = n if target == 'node' else edges
        if method.startswith('add_edge'):
            bound = missing
        elif method.startswith('rewire_edge') and not missing:
            bound = 0
        info['budget_bound'] = bound
    return info


def check_direction(graph, direction, total=True):
    if direction not in (('in', 'out', 'total') if total else ('in', 'out')):
        raise ValueError("direction must be 'in' or 'out'" + (" or 'total'" if total else ''))
    if not graph.is_directed() and direction != 'total':
        raise ValueError('incoming and outgoing direction require a directed graph')


def degree_view(graph, direction):
    if direction is None:
        direction = 'total'
    check_direction(graph, direction)
    if direction == 'total':
        return graph.degree
    return graph.in_degree if direction == 'in' else graph.out_degree


def degree_function(graph, direction, key, bound=None):
    """Count whole strengths exactly, even when an edge list stores them as floats."""
    degree = degree_view(graph, direction)
    if not key:
        return degree
    views = [graph.edges]
    if graph.is_directed():
        views = {'total': [graph.in_edges, graph.out_edges], 'in': [graph.in_edges],
                 'out': [graph.out_edges]}[direction or 'total']

    def incident(v, exclude=None):
        # Exclude the scored link before summing to preserve small neighboring weights.
        values = (w for edges in views for a, b, w in edges(v, data=key)
                  if (a, b) != exclude and (graph.is_directed() or (b, a) != exclude))
        if bound is not None:
            return fsum(w / bound for w in values)
        return sum(map(canonical_number, values))

    return incident


def oriented(graph, direction, default='in'):
    """Reverse scores on a view, leaving the original arcs available for edits."""
    if direction is None:
        return graph
    check_direction(graph, direction, total=False)
    return graph if direction == default else graph.reverse(copy=False)


def components(graph, connectivity_kind='weak'):
    if connectivity_kind not in ('weak', 'strong'):
        raise ValueError("connectivity_kind must be 'weak' or 'strong'")
    if connectivity_kind == 'strong':
        if not graph.is_directed():
            raise ValueError('strong connectivity requires a directed graph')
        return nx.strongly_connected_components(graph)
    return nx.weakly_connected_components(graph) if graph.is_directed() else nx.connected_components(graph)


def largest_component(graph, connectivity_kind):
    return _largest_group(graph, list(components(graph, connectivity_kind)))


def _largest_group(graph, groups):
    # Strong components can be emitted in reverse topological order.
    size = max(map(len, groups), default=0)
    largest = {v: group for group in groups if len(group) == size for v in group}
    return next((largest[v] for v in graph if v in largest), set())


def _line_connected(graph):
    # Isolates have no vertices in the line graph. A single arc gives a singleton.
    size = graph.size()
    if size <= 1:
        return bool(size)
    return nx.is_strongly_connected(graph.subgraph(v for v, d in graph.degree if d))


def fully_connected(graph):
    """Every ordered pair must have a route."""
    return nx.is_strongly_connected(graph) if graph.is_directed() else nx.is_connected(graph)


def _connected_support(graph, key):
    support = nx.subgraph_view(graph, filter_edge=lambda u, v: graph[u][v][key] > 0) if key else graph
    return bool(support) and fully_connected(support)


def discovery_graph(graph, edge_fields, directed=False):
    """Check the same graph and edge roles for every capability lookup."""
    check_bool(directed, 'directed')
    if graph is None and edge_fields is not None:
        raise ValueError('edge_fields requires a graph')
    if graph is not None:
        require_graph(graph)
        if graph.is_multigraph() or nx.number_of_selfloops(graph):
            raise ValueError('lookup requires a simple graph without loops')
        graph, fields = validated_graph(graph, edge_fields)
        if directed and not graph.is_directed():
            raise ValueError('directed=True requires a directed graph')
        return graph, fields, graph.is_directed()
    return None, {}, directed


def policy_keys(methods, directed, graph, edge_fields, target=None):
    """Filter direction and connectivity without running the rankings."""
    graph, fields, directed = discovery_graph(graph, edge_fields, directed)
    if target not in (None, 'all', 'node', 'edge'):
        raise ValueError('target must be node, edge or all')
    if graph is None and not directed and target is None:
        return methods.keys()

    excluded = set(UNDIRECTED_POLICIES) if directed else set()
    if graph is not None:
        connected = _connected_support(graph, None)
        key = fields.get('strength')
        if not connected or (key and not _connected_support(graph, key)):
            excluded.update(PERRON_POLICIES)
            if directed:
                excluded.update(EIGENVECTOR_POLICIES - {'eig_line_edge'})
        if directed and not _line_connected(graph):
            excluded.add('eig_line_edge')
    keys = [key for key in methods if key not in excluded]
    if target is None:
        return keys
    if target != 'all':
        keys = [key for key in keys if key.endswith('_node') == (target == 'node')]
    named = [key for key, method in POLICIES.items() if method in keys]
    return named + [key for key in keys if key not in POLICIES.values() and key not in RECALCULATED.values()]


def check_policy(graph, method, fields, direction=None):
    if direction is not None:
        if method not in DEGREE_POLICIES | RANK_POLICIES:
            raise ValueError(f'{method} does not support direction')
        check_direction(graph, direction, method in DEGREE_POLICIES)
    if method in UNDIRECTED_POLICIES:
        require_undirected(graph, method)
    if graph.is_directed() and method in EIGENVECTOR_POLICIES:
        if method == 'eig_line_edge':
            if not _line_connected(graph):
                raise _PolicyUnavailable('directed edge eigenvector scores require a strongly connected line graph')
        elif not _connected_support(graph, fields.get('strength')):
            raise _PolicyUnavailable('directed eigenvector scores require a strongly connected positive-strength graph')
