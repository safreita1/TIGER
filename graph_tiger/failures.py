"""Seeded outage cases for matched evaluation and optimization."""

from itertools import combinations
import math
from numbers import Real
from random import Random

import networkx as nx

from graph_tiger._edge_fields import require_graph, validated_graph
from graph_tiger.utils import _items
from graph_tiger._validation import check_seed, integer, native_number, probability as valid_probability


def nearby_groups(graph, size, order=None):
    """Partition sites by hop distance to the next unassigned site, breaking ties by order.

    :param size: positive maximum number of vertices per group
    :param order: vertex order for choosing roots and breaking ties. Defaults to graph order.
    :return: list of disjoint vertex groups. A component can end with a smaller group.
    """

    require_graph(graph)
    order = list(graph if order is None else order)
    if (not integer(size) or size < 1 or len(order) != len(graph)
            or set(order) != set(graph)):
        raise ValueError('supply a positive group size and a permutation of the nodes')
    remaining = set(graph)
    priority = {node: i for i, node in enumerate(order)}
    groups = []
    for node in order:
        if node in remaining:
            distance = nx.single_source_shortest_path_length(graph, node)
            group = sorted(remaining.intersection(distance), key=lambda v: (distance[v], priority[v]))[:size]
            groups.append(group)
            remaining.difference_update(group)
    return groups


def _distance(center, line):
    """Minimum Euclidean distance to a point or a piecewise linear route."""

    best = min(math.dist(center, point) for point in line)
    for a, b in zip(line, line[1:]):
        # Traverse either orientation with the same floating-point operations.
        if a > b:
            a, b = b, a
        direction = [y - x for x, y in zip(a, b)]
        length = math.hypot(*direction)
        if not length:
            continue
        # Scale by a power of two to keep the direction ratios and avoid squaring the length.
        exponent = math.frexp(length)[1]
        base = math.ldexp(length, -exponent)
        vectors = [(math.ldexp(d, -exponent), z - x) for d, z, x in zip(direction, center, a)]
        offset = sum(d * r for d, r in vectors) / base
        if 0 < offset < length:
            # Perpendicular distance is parallelogram area divided by base (Lagrange's identity).
            area = math.hypot(*(x * v - y * u for (x, u), (y, v) in combinations(vectors, 2)))
            best = min(best, area / base)
    return best


def _intersects(line, polygon):
    """Include points on the boundary and routes crossing a simple planar polygon."""

    def side(a, b, p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    x, y = line[0]
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if (a[1] > y) != (b[1] > y) and x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]:
            inside = not inside
        for u, v in zip(line, line[1:] or line):
            if (side(a, b, u) * side(a, b, v) <= 0 and side(u, v, a) * side(u, v, b) <= 0
                    and all(max(min(i, j), min(k, l)) <= min(max(i, j), max(k, l))
                            for i, j, k, l in zip(a, b, u, v))):
                return True
    return inside


def sample_failures(graph, asset='node', count=None, probability=None, weights=None,
                    groups=None, trials=1, seed=None, regimes=None, positions=None,
                    centers=None, radius=None, intensity=1, edge_fields=None,
                    edge_location='midpoint', routes=None, polygon=None, hazard=None, fragility=None):
    """Draw fixed-size or independent failures in the reference population.

    :param graph: simple reference graph. Opposite arcs fail separately.
    :param asset: node, edge or both. Mixed units are ('node', label) and ('edge', (u, v)),
        in node order followed by edge order when no groups are supplied.
    :param count: exact number of assets or groups to sample without replacement
    :param probability: independent failure probability, scalar or one per asset or group
    :param edge_fields: probability or strength for independent or fixed-count edge failures
    :param weights: nonnegative selection weights for a fixed count
    :param groups: optional list of asset groups subject to common causes
    :param trials: number of scenarios
    :param seed: local seed, reused for nested fixed-count experiments
    :param regimes: (weight, probability) pairs, one shared regime is drawn per trial
    :param positions: coordinates keyed by node for spatial outages
    :param centers: possible footprint centers, drawn uniformly once per trial
    :param radius: nonnegative footprint radius in coordinate units
    :param intensity: failure probability inside the footprint, zero outside
    :param edge_location: midpoint or route for point-to-segment exposure
    :param routes: optional map of edges to full polylines. Implies route exposure.
    :param polygon: planar footprint, including its boundary, instead of centers and radius
    :param hazard: function of minimum distance yielding exposure instead of a disk
    :param fragility: optional function of (asset, exposure) yielding failure probability
    :return: list of scenario dictionaries, one per trial, with remove_nodes or remove_edges lists
    """

    require_graph(graph)
    if graph.is_multigraph() or nx.number_of_selfloops(graph) or asset not in ['node', 'edge', 'both']:
        raise ValueError('choose node or edge failures on a simple graph')
    seed = check_seed(seed)
    if not integer(trials) or trials < 1:
        raise ValueError('trials must be a positive integer')
    trials = int(trials)
    graph, fields = validated_graph(graph, edge_fields)
    edge_key = tuple if graph.is_directed() else frozenset
    spatial = any(value is not None for value in (positions, centers, radius, routes, polygon, hazard, fragility))
    if edge_location not in ['midpoint', 'route'] or (edge_location == 'route' and not spatial):
        raise ValueError('choose midpoint or route for a spatial outage')
    if asset == 'edge' and groups is None and not spatial and regimes is None:
        if 'probability' in fields and count is None:
            if probability is not None:
                raise ValueError('choose a scalar or an edge probability')
            probability = [data[fields['probability']] for _, _, data in graph.edges(data=True)]
        if 'strength' in fields and count is not None:
            if weights is not None:
                raise ValueError('choose weights or edge strength')
            weights = [data[fields['strength']] for _, _, data in graph.edges(data=True)]
    if sum([count is not None, probability is not None, regimes is not None, spatial]) != 1:
        raise ValueError('choose exactly one count, probability, regimes or spatial model')
    if not spatial and intensity != 1:
        raise ValueError('intensity requires a spatial model')

    def tagged(item):
        return item if asset == 'both' else (asset, item)

    if asset == 'both':
        assets = [('node', v) for v in graph] + [('edge', e) for e in graph.edges]
    else:
        assets = list(graph) if asset == 'node' else list(graph.edges)
    if groups is None:
        units = [[item] for item in assets]
    else:
        units = [list(_items(group, 'group', asset == 'edge')) for group in _items(groups, 'groups')]
        for group in units:
            if not group:
                raise ValueError('each group must contain valid assets')
            for item in group:
                kind, value = tagged(item)
                if not ((kind == 'node' and value in graph) or (kind == 'edge' and graph.has_edge(*value))):
                    raise ValueError('each group must contain valid assets')

    n = len(units)
    def probabilities(p):
        if isinstance(p, Real):
            if not valid_probability(p):
                raise ValueError('probability must be between zero and one')
            return [native_number(p)] * n
        rates = list(_items(p, 'probability'))
        if len(rates) != n or any(not valid_probability(rate) for rate in rates):
            raise ValueError('provide probabilities between zero and one for all sampling units')
        return [native_number(rate) for rate in rates]

    if count is None and weights is not None:
        raise ValueError('weights require a fixed count')
    if spatial:
        if (groups is not None or positions is None or not valid_probability(intensity)
                or sum(v is not None for v in (radius, polygon, hazard)) != 1):
            raise ValueError('provide positions and one radius, polygon or hazard')
        if radius is not None and (isinstance(radius, bool) or not isinstance(radius, Real) or not math.isfinite(radius) or radius < 0):
            raise ValueError('provide a finite nonnegative radius')
        radius = native_number(radius)
        intensity = native_number(intensity)
        if hazard is not None and (not callable(hazard) or intensity != 1):
            raise ValueError('supply a distance-dependent hazard instead of constant intensity')
        if fragility is not None and not callable(fragility):
            raise ValueError('fragility must be a function')
        if polygon is not None:
            if centers is not None or len(polygon) < 3:
                raise ValueError('supply at least three polygon vertices instead of centers')
            dim = 2
        else:
            centers = [] if centers is None else list(centers)
            if not centers or not len(centers[0]):
                raise ValueError('provide centers with coordinates')
            dim = len(centers[0])

        def point(coords):
            if len(coords) != dim or not all(map(math.isfinite, coords)):
                raise ValueError('coordinates require equal dimensions and finite values')
            return tuple(map(float, coords))

        if not set(graph) <= set(positions):
            raise ValueError('provide coordinates for each node')
        coords = {v: point(positions[v]) for v in graph}
        if polygon is not None:
            polygon = list(map(point, polygon))
            if not sum(x * v - y * u for (x, y), (u, v) in zip(polygon, polygon[1:] + polygon[:1])):
                raise ValueError('provide a nondegenerate polygon')
        else:
            centers = list(map(point, centers))
        paths = {}
        for (u, v), path in (routes or {}).items():
            line = list(map(point, path))
            if (not graph.has_edge(u, v) or len(line) < 2 or edge_key((u, v)) in paths
                    or {line[0], line[-1]} != {coords[u], coords[v]}):
                raise ValueError('provide one complete route between the endpoints of each listed edge')
            paths[edge_key((u, v))] = line

        def geometry(item):
            kind, value = tagged(item)
            if kind == 'node':
                return [coords[value]]
            u, v = value
            if routes is not None or edge_location == 'route':
                return paths.get(edge_key(value), [coords[u], coords[v]])
            return [tuple(x / 2 + y / 2 for x, y in zip(coords[u], coords[v]))]

        sites = [geometry(item) for item in assets]

        def rate(item, line, center):
            if polygon is not None:
                if not _intersects(line, polygon):
                    return 0.
                exposure = intensity
            else:
                distance = _distance(center, line)
                if radius is not None and distance > radius:
                    return 0.
                exposure = native_number(hazard(distance)) if hazard is not None else intensity
            if isinstance(exposure, bool) or not isinstance(exposure, Real) or not math.isfinite(exposure) or exposure < 0:
                raise ValueError('hazard must give finite nonnegative exposure')
            return fragility(item, exposure) if fragility is not None else exposure

        spatial_rates = {}
    elif regimes is not None:
        regimes = [(native_number(w), probabilities(p)) for w, p in _items(regimes, 'regimes')]
        if not regimes or any(isinstance(w, bool) or not math.isfinite(w) or w <= 0 for w, _ in regimes):
            raise ValueError('regimes require positive finite weights')
        scale = max(w for w, _ in regimes)
        regime_weights = [w / scale for w, _ in regimes]
    elif probability is not None:
        rates = probabilities(probability)
    else:
        weights = [1] * n if weights is None else [native_number(w) for w in _items(weights, 'weights')]
        if len(weights) != n or any(isinstance(w, bool) or not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError('provide a nonnegative finite weight for each sampling unit')
        if not integer(count) or not 0 <= count <= sum(w > 0 for w in weights):
            raise ValueError('count exceeds the number of eligible sampling units')
        count = int(count)
        log_weights = [(i, math.log(w)) for i, w in enumerate(weights) if w > 0]

    rng = Random(seed)
    cases = []
    for _ in range(trials):
        if count is None:
            if spatial:
                center = None if polygon is not None else rng.choice(centers)
                if center not in spatial_rates:
                    spatial_rates[center] = probabilities(rate(i, line, center) for i, line in zip(assets, sites))
                rates = spatial_rates[center]
            elif regimes is not None:
                _, rates = rng.choices(regimes, weights=regime_weights)[0]
            selected = [i for i, p in enumerate(rates) if rng.random() < p]
        else:
            # Order exponential clocks in log space to avoid overflow for tiny rates.
            times = []
            for i, log_weight in log_weights:
                delay = rng.expovariate(1.)
                times.append((math.log(delay) - log_weight if delay else -math.inf, i))
            selected = [i for _, i in sorted(times)[:count]]

        failed = {'node': {}, 'edge': {}}
        for i in selected:
            for item in units[i]:
                kind, value = tagged(item)
                identity = value if kind == 'node' else edge_key(value)
                failed[kind].setdefault(identity, value)
        cases.append({'remove_' + kind + 's': list(items.values()) for kind, items in failed.items()
                      if asset in [kind, 'both']})
    return cases
