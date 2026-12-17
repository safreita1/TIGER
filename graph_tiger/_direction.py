"""Shared direction conventions for scalar scores and intervention policies."""

import networkx as nx

from graph_tiger._edge_fields import require_undirected, validated_graph


UNDIRECTED_POLICIES = {'ns_node', 'ns_line_edge'}
PERRON_POLICIES = {'netmelt_edge', 'add_edge_netgel'}
EIGENVECTOR_POLICIES = {'eig_node', 'eig_line_edge', 'add_edge_eig'}


DEGREE_POLICIES = {'id_node', 'rd_node', 'id_edge', 'rd_edge', 'deg_line_edge', 'add_edge_deg',
                   'add_edge_preferential', 'rewire_edge_preferential', 'rewire_edge_preferential_random'}
RANK_POLICIES = EIGENVECTOR_POLICIES | {'pr_node', 'pr_line_edge', 'add_edge_pr'}
COMPONENT_SCORES = {'largest_connected_component', 'largest_component_fraction', 'component_count', 'binary_connectivity'}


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
    # Strong components can be emitted in reverse topological order.
    groups = list(components(graph, connectivity_kind))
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


def policy_keys(methods, directed, graph, edge_fields):
    """Filter direction and connectivity without running the rankings."""
    if not isinstance(directed, bool):
        raise TypeError('directed must be a boolean')
    if graph is None and edge_fields is not None:
        raise ValueError('edge_fields requires a graph')
    if graph is not None:
        if graph.is_multigraph() or nx.number_of_selfloops(graph):
            raise ValueError('policy lookup requires a simple graph without loops')
        graph, fields = validated_graph(graph, edge_fields)
        if directed and not graph.is_directed():
            raise ValueError('directed=True requires a directed graph')
        directed = graph.is_directed()
    if graph is None and not directed:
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
    return [key for key in methods if key not in excluded]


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
                raise ValueError('directed edge eigenvector scores require a strongly connected line graph')
        elif not _connected_support(graph, fields.get('strength')):
            raise ValueError('directed eigenvector scores require a strongly connected positive-strength graph')
