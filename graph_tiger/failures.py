"""Seeded outage cases for matched evaluation and optimization."""

import math
from numbers import Integral, Real
from random import Random

import networkx as nx


def sample_failures(graph, asset='node', count=None, probability=None, weights=None,
                    groups=None, trials=1, seed=None, regimes=None, positions=None,
                    centers=None, radius=None, intensity=1):
    """Draw fixed-size or independent failures in the reference population.

    :param graph: undirected reference graph
    :param asset: node or edge
    :param count: exact number of assets or groups to sample without replacement
    :param probability: independent failure probability, scalar or one per asset or group
    :param weights: nonnegative selection weights for a fixed count
    :param groups: optional list of asset groups subject to common causes
    :param trials: number of scenarios
    :param seed: local seed, reused for nested fixed-count experiments
    :param regimes: (weight, probability) pairs, one shared regime is drawn per trial
    :param positions: coordinates keyed by node for spatial outages
    :param centers: possible footprint centers, drawn uniformly once per trial
    :param radius: nonnegative footprint radius in coordinate units
    :param intensity: failure probability inside the footprint, zero outside
    :return: list of fixed cases for evaluate or optimize
    """

    if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph) or asset not in ['node', 'edge']:
        raise ValueError('choose node or edge failures on a simple undirected graph')
    if not isinstance(trials, Integral) or trials < 1:
        raise ValueError('trials must be a positive integer')
    spatial = any(value is not None for value in (positions, centers, radius))
    if sum([count is not None, probability is not None, regimes is not None, spatial]) != 1:
        raise ValueError('choose exactly one count, probability, regimes or spatial model')
    if not spatial and intensity != 1:
        raise ValueError('intensity requires a spatial model')

    assets = list(graph) if asset == 'node' else list(graph.edges)
    key = 'remove_nodes' if asset == 'node' else 'remove_edges'
    if groups is None:
        units = [[item] for item in assets]
    else:
        units = [list(group) for group in groups]
        for group in units:
            if not group or any((v not in graph if asset == 'node' else not graph.has_edge(*v))
                                for v in group):
                raise ValueError('each group must contain valid assets')

    n = len(units)
    def probabilities(p):
        if isinstance(p, Real):
            if not 0 <= p <= 1:
                raise ValueError('probability must be between zero and one')
            return [p] * n
        rates = list(p)
        if len(rates) != n or any(not isinstance(rate, Real) or not 0 <= rate <= 1 for rate in rates):
            raise ValueError('provide probabilities between zero and one for all sampling units')
        return rates

    if count is None and weights is not None:
        raise ValueError('weights require a fixed count')
    if spatial:
        if (groups is not None or positions is None or centers is None or not isinstance(radius, Real)
                or not math.isfinite(radius) or radius < 0 or not 0 <= intensity <= 1):
            raise ValueError('provide positions, centers, nonnegative radius and probability of failure')
        centers = list(centers)
        if not centers or not set(graph) <= set(positions):
            raise ValueError('provide centers and coordinates for each node')
        points = [positions[v] for v in graph] + centers
        if any(not len(p) or len(p) != len(centers[0]) or not all(map(math.isfinite, p)) for p in points):
            raise ValueError('coordinates require equal dimensions and finite values')
        sites = [positions[v] for v in assets] if asset == 'node' else [
            tuple((x + y) / 2 for x, y in zip(positions[u], positions[v])) for u, v in assets]
    elif regimes is not None:
        regimes = [(w, probabilities(p)) for w, p in regimes]
        if not regimes or any(not math.isfinite(w) or w <= 0 for w, _ in regimes):
            raise ValueError('regimes require positive finite weights')
    elif probability is not None:
        rates = probabilities(probability)
    else:
        weights = [1] * n if weights is None else list(weights)
        if len(weights) != n or any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError('provide a nonnegative finite weight for each sampling unit')
        if not isinstance(count, Integral) or not 0 <= count <= sum(w > 0 for w in weights):
            raise ValueError('count exceeds the number of eligible sampling units')

    rng = Random(seed)
    cases = []
    for _ in range(trials):
        if count is None:
            if spatial:
                center = rng.choice(centers)
                rates = [intensity if math.dist(p, center) <= radius else 0 for p in sites]
            elif regimes is not None:
                _, rates = rng.choices(regimes, weights=[w for w, _ in regimes])[0]
            selected = [i for i, p in enumerate(rates) if rng.random() < p]
        else:
            # Independent exponential clocks give a weighted order without replacement.
            times = [(rng.expovariate(w), i) for i, w in enumerate(weights) if w > 0]
            selected = [i for _, i in sorted(times)[:count]]

        failed = {}
        for i in selected:
            for item in units[i]:
                identity = item if asset == 'node' else frozenset(item)
                failed.setdefault(identity, item)
        cases.append({key: list(failed.values())})
    return cases
