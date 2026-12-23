"""Compare small outage and policy distributions with their complete sample spaces."""

from collections import Counter
from itertools import combinations, product
from math import prod, sqrt

import networkx as nx

from graph_tiger.attacks import run_attack_method
from graph_tiger.defenses import run_defense_method
from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures


def check_distribution(outcomes, expected):
    observed = Counter(outcomes)
    trials = sum(observed.values())
    assert set(observed) <= {key for key, mass in expected.items() if mass}
    assert abs(sum(expected.values()) - 1) < 1e-10
    for key, mass in expected.items():
        assert abs(observed[key] - trials * mass) <= 6 * sqrt(trials * mass * (1 - mass)) + 1


def independent(units, rates):
    law = Counter()
    for mask in product([False, True], repeat=len(units)):
        failed = frozenset(x for group, hit in zip(units, mask) if hit for x in group)
        law[failed] += prod(p if hit else 1 - p for p, hit in zip(rates, mask))
    return law


def test_joint_failure_laws():
    for asset, graph in [('node', nx.path_graph(4)), ('edge', nx.path_graph(5))]:
        items = list(graph) if asset == 'node' else list(graph.edges)
        units = [[item] for item in items]

        def check(law, **options):
            cases = sample_failures(graph, asset=asset, trials=4096, seed=37, **options)
            check_distribution((frozenset(case['remove_' + asset + 's']) for case in cases), law)

        rates = [.2, .4, .6, .8]
        check(independent(units, rates), probability=rates)
        groups = [items[:3], items[1:]]
        check(independent(groups, [.3, .7]), groups=groups, probability=[.3, .7])

        # Compute the probability of each unordered pair by adding the two draw orders.
        for weights in [[1] * 4, [0, 1, 2, 4]]:
            total = sum(weights)
            law = {frozenset([items[i], items[j]]): weights[i] * weights[j] / total *
                   (1 / (total - weights[i]) + 1 / (total - weights[j])) for i, j in combinations(range(4), 2)}
            check(law, count=2, weights=weights)

        regimes = [(1, rates), (3, rates[::-1])]
        law = Counter()
        for weight, probabilities in regimes:
            for outcome, mass in independent(units, probabilities).items():
                law[outcome] += weight / 4 * mass
        check(law, regimes=regimes)

        # Edge midpoints and node positions both fall at coordinates 0, 1, 2, 3.
        positions = {v: (v - .5 if asset == 'edge' else v, 0) for v in graph}
        left = independent(units[:3], [.6] * 3)
        right = independent(units[1:], [.6] * 3)
        check({key: (left[key] + right[key]) / 2 for key in left.keys() | right.keys()},
              positions=positions, centers=[(1, 0), (2, 0)], radius=1, intensity=.6)


def test_random_selection_without_replacement():
    graph = nx.path_graph(['a', 1, 'b', 2, 'c'])
    missing = [pair for pair in combinations(graph, 2) if not graph.has_edge(*pair)]
    for select, method, pool in [(run_attack_method, 'rnd_node', list(graph)),
                                 (run_defense_method, 'rnd_node', list(graph)),
                                 (run_attack_method, 'rnd_edge', list(graph.edges)),
                                 (run_defense_method, 'add_edge_random', missing)]:
        for k in [2, len(pool)]:
            subsets = list(combinations(pool, k))
            outcomes = []
            for seed in range(1024 if k == 2 else 1):
                result = select(graph, method, k=k, seed=seed)
                picks = result['added'] if isinstance(result, dict) else result
                outcomes.append(frozenset(picks))
            check_distribution(outcomes, {frozenset(items): 1 / len(subsets) for items in subsets})


def test_rewire_first_removal():
    # On a path, uniform vertices favor end links, and the first maximum
    # degree vertex in graph order is incident to the first two links.
    graph = nx.path_graph(4)
    for method, weights in [('random', [1 / 3] * 3), ('random_neighbor', [3 / 8, 1 / 4, 3 / 8]),
                            ('preferential', [.5, .5, 0]), ('preferential_random', [1 / 3] * 3)]:
        outcomes = []
        for seed in range(1024):
            action = run_defense_method(graph, 'rewire_edge_' + method, k=1, seed=seed)
            assert not graph.has_edge(*action['added'][0])
            outcomes.append(frozenset(action['removed'][0]))
        check_distribution(outcomes, dict(zip(map(frozenset, graph.edges), weights)))


def test_multistep_influence():
    # Each voter event copies one neighbor. An isolate cannot change.
    graph = nx.path_graph(3)
    graph.add_node(3)
    states = {(0, 1, 0, 0): 1.}
    for _ in range(3):
        updated = Counter()
        for state, mass in states.items():
            for v in graph:
                neighbors = list(graph[v]) or [v]
                for u in neighbors:
                    after = state[:v] + (state[u],) + state[v + 1:]
                    updated[after] += mass / len(graph) / len(neighbors)
        states = updated
    counts = Counter()
    for state, mass in states.items():
        counts[sum(state)] += mass
    start = dict(start='voter', initial_state={0: 0, 1: 1, 2: 0, 3: 0})
    cases = [(graph, start, 3, counts)]

    # Three messages compete for the hub. Only the winner can reach the leaf.
    rates = {1: .7, 2: .3, 3: .4}
    for rule in ['random', 'priority']:
        win = 0.
        for arrivals, mass in independent([[1], [2], [3]], rates.values()).items():
            if 1 in arrivals:
                win += mass / len(arrivals) if rule == 'random' else mass * (2 not in arrivals)
        start = dict(start='competitive_cascade', message_seeds={1: [1], 2: [2], 3: [3]},
                     probability=rates, tracked_state=1, tie_break=rule)
        if rule == 'priority':
            start['priority'] = [2, 1, 3]
        cases.append((nx.star_graph(4), start, 2, {1: 1 - win, 2: .3 * win, 3: .7 * win}))

    for graph, start, steps, law in cases:
        result = evaluate(graph, metrics='active_count', trials=1024, seed=2502,
                          scenarios={'timeline': [start, dict(advance=steps)]})
        check_distribution([row['scores']['active_count'] for row in result['cases'][0]['trials']], law)


def main():
    test_rewire_first_removal()
    test_multistep_influence()
    test_joint_failure_laws()
    test_random_selection_without_replacement()


if __name__ == '__main__':
    main()
