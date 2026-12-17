"""Shared direction conventions for scalar scores and intervention policies."""

import networkx as nx

from graph_tiger._edge_fields import require_undirected, validated_graph


UNDIRECTED_POLICIES = {'ns_node', 'ns_line_edge'}
PERRON_POLICIES = {'netmelt_edge', 'add_edge_netgel'}
EIGENVECTOR_POLICIES = {'eig_node', 'eig_line_edge', 'add_edge_eig'}


def components(graph):
    """Component sizes describe physical groups, irrespective of arc direction."""
    return nx.weakly_connected_components(graph) if graph.is_directed() else nx.connected_components(graph)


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
        if directed and (not connected or not graph.size()):
            excluded.add('eig_line_edge')
    return [key for key in methods if key not in excluded]


def check_policy(graph, method, fields):
    if method in UNDIRECTED_POLICIES:
        require_undirected(graph, method)
    if graph.is_directed() and method in EIGENVECTOR_POLICIES:
        key = fields.get('strength') if method != 'eig_line_edge' else None
        if not _connected_support(graph, key):
            raise ValueError('directed eigenvector scores require a strongly connected positive-strength graph')
