"""Resolve edge roles consistently across TIGER's graph algorithms."""

from fractions import Fraction
import math
import sys
import warnings
from collections.abc import Mapping
from numbers import Integral, Real

import networkx as nx
import numpy as np

from graph_tiger._validation import exact_number, native_number


_ROLES = {'distance', 'strength', 'conductance', 'capacity', 'probability', 'efficiency', 'cost'}


def validate_data(data, fields):
    """Check one existing or proposed link before using any of its values."""

    if not isinstance(data, Mapping):
        raise ValueError('each link requires an attribute mapping')
    result = data
    for role, key in fields.items():
        value = native_number(data.get(key))
        if (isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= sys.float_info.max
                or (value == 0 and role not in {'capacity', 'probability', 'strength'})
                or (role == 'probability' and value > 1)
                or (role == 'cost' and not isinstance(value, Integral))):
            raise ValueError("missing or invalid {} in edge attribute {!r}".format(role, key))
        # Widen fixed-width scalars before NetworkX or Python accumulates
        # path lengths, strengths, demands or costs in the input dtype.
        if isinstance(data[key], np.generic):
            if result is data:
                result = dict(data)
            result[key] = value
    return result


def distance_scale(weight, *graphs):
    """Use common length units when paths or sums of reciprocal distances risk overflow."""
    if not weight:
        return 1.
    n = max(len(g) for g in graphs)
    limit = sys.float_info.max / max(1, n * n)
    low, high = sys.float_info.max, 0.
    for graph in graphs:
        for _, _, data in graph.edges(data=True):
            length = native_number(data[weight])
            low, high = min(low, length), max(high, length)
    if high <= limit and low >= 1 / limit:
        return 1.
    # Balance the largest path terms and the largest reciprocal terms.
    scale = math.sqrt(low) * math.sqrt(high)
    if not scale or high / scale > limit or scale / low > limit:
        raise ValueError('distance range is too wide for paths and reciprocal sums in common units')
    return scale


def require_graph(graph):
    if not isinstance(graph, nx.Graph):
        raise TypeError('graph must be a NetworkX graph')


def require_undirected(graph, operation):
    """Reject a one-way input before any undirected calculation or early return."""
    if graph.is_directed():
        raise ValueError(f'{operation} requires an undirected graph')


def field_names(edge_fields):
    """Check the role names before dispatch without scanning all the edges."""
    if edge_fields is None:
        return {}
    if not isinstance(edge_fields, Mapping) or set(edge_fields) - _ROLES:
        raise ValueError('edge_fields must map supported edge roles to attribute names')
    fields = dict(edge_fields)
    if any(not isinstance(key, str) or not key.strip() for key in fields.values()):
        raise ValueError('edge attribute names must be nonempty strings')
    return fields


def validated_graph(graph, edge_fields):
    """Validate the role mapping, copying the graph only if scalar types need widening."""

    require_graph(graph)
    fields = field_names(edge_fields)
    result = graph
    if fields:
        for u, v, data in graph.edges(data=True):
            checked = validate_data(data, fields)
            if checked is not data:
                if result is graph:
                    result = graph.copy()
                result[u][v].update(checked)
    return result, fields


def routing_graph(graph, fields):
    """Visit neighbors in node order, even after NetworkX rebuilds adjacency lists."""
    if graph.is_multigraph():
        raise nx.NetworkXNotImplemented('routes require a simple graph')
    directed = graph.is_directed()
    ordered = nx.DiGraph() if directed else nx.Graph()
    ordered.add_nodes_from(graph)
    rank = {node: i for i, node in enumerate(graph)}
    ordered.add_edges_from((u, v, graph[u][v]) for u in graph for v in sorted(graph[u], key=rank.get)
                           if directed or rank[u] <= rank[v])
    distance = fields.get('distance')
    if distance:
        # Preserve path ties across equivalent units. Uniform lengths reduce to hops.
        first = None
        uniform = True
        units = 1
        for _, _, data in ordered.edges(data=True):
            length = data[distance] = exact_number(data[distance])
            if first is None:
                first = length
            uniform &= length == first
            if isinstance(length, Fraction) and units <= sys.maxsize:
                units *= length.denominator // math.gcd(units, length.denominator)
        if uniform:
            distance = None
        elif 1 < units <= sys.maxsize:
            # Use integer path sums when the common denominator is small enough.
            for _, _, data in ordered.edges(data=True):
                data[distance] = int(data[distance] * units)
    return ordered, distance


def check_edge_attributes(attributes, adds_edges, cases=(), strict=False):
    """Only new links consume edge attributes. A policy can propose links at runtime."""
    if attributes is None or adds_edges:
        return
    from graph_tiger.defenses import get_defense_category

    for case in cases:
        for event in case.get('timeline', ()):
            if 'policy' in event or any(move.get('added') for move in event.get('actions', ())):
                return
            if 'defense' in event and event.get('budget', 1) and get_defense_category(event['defense']) == 'edge':
                return
    if strict:
        raise ValueError('edge_attributes requires an edge addition or rewiring defense')
    warnings.warn('edge_attributes is unused without an edge addition or rewiring', FutureWarning, stacklevel=3)


def attribute_source(edge_attributes, fields, directed=False):
    """Resolve each proposed undirected link once and copy its values for replay."""

    if edge_attributes is None and not fields:
        return None
    cache = {}

    def resolve(u, v):
        edge = (u, v) if directed else frozenset((u, v))
        if edge not in cache:
            data = edge_attributes(u, v) if callable(edge_attributes) else edge_attributes
            if not isinstance(data, Mapping):
                raise ValueError('supply edge_attributes for new links')
            cache[edge] = dict(validate_data(data, fields))
        return cache[edge].copy()

    return resolve


def edge_changes(graph, move, key):
    """Yield signed adjacency or Laplacian coefficients in edit order."""

    for u, v in move.get('removed', []):
        yield u, v, -float(graph[u][v][key]) if key else -1.
    for i, (u, v) in enumerate(move.get('added', [])):
        yield u, v, move['attributes'][i][key] if key else 1.


def normalized_strength(graph, key):
    """Rescale strengths for unit-independent ratios, rankings and power iteration."""

    if key:
        scale = max((data[key] for _, _, data in graph.edges(data=True)), default=0.)
        if scale and scale != 1:
            graph = graph.copy()
            for _, _, data in graph.edges(data=True):
                data[key] = float(data[key]) / scale
    return graph


def degree_factors(graph, key, direction=None):
    """Keep exact endpoint degrees through the ranking product."""

    from graph_tiger._direction import degree_function

    score = degree_function(graph, direction, key)
    return {v: score(v) for v in graph}
