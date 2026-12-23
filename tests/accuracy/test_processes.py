"""Independent multi-round references for redistribution, spread and timed actions."""

from collections import Counter
from itertools import product
from math import prod, sqrt

import networkx as nx
import numpy as np
import pytest

from graph_tiger.cascading import Cascading
from graph_tiger.evaluation import evaluate


@pytest.mark.quick
def test_legacy_redistribution_rounds():
    # Rebuild the transfer matrix each round using only surviving recipients.
    for graph in [nx.path_graph(7), nx.cycle_graph(8), nx.ladder_graph(4), nx.star_graph(6)]:
        matrix = nx.to_numpy_array(graph)
        for initial in [[0], [0, 2]]:
            sim = Cascading(graph, model='legacy_redistribution', attack=None, k_a=0,
                            seed=11, runs=1, steps=8, _prepare_plots=False)
            load = np.ones(len(graph))
            capacity = np.full(len(graph), 1.25)
            failed = np.isin(list(graph), initial)
            active = failed.copy()
            sim.load = dict(zip(graph, load))
            sim.capacity = dict(zip(graph, capacity))
            sim.failed = set(initial)
            stranded = 0.
            for _ in range(len(graph) + 1):
                routes = matrix * ~failed
                degree = routes.sum(axis=1)
                stranded += load[active & (degree == 0)].sum()
                load += (load * active / np.maximum(degree, 1)) @ routes
                active = ~failed & (load > capacity)
                failed |= active
                assert sim.run_legacy_step() == set(np.flatnonzero(active))
                assert sim.failed == set(np.flatnonzero(failed))
                np.testing.assert_allclose([sim.load[v] for v in graph], load)
                assert np.isclose(sum(sim.load[v] for v in graph if v not in sim.processed) + stranded,
                                  len(graph))


def infection_law(model):
    # Enumerate the joint states on a three-vertex path. Each infected
    # vertex independently recovers and can still transmit in this round.
    states = {(1, 0, 1): 1.}
    for _ in range(4):
        updated = Counter()
        for state, mass in states.items():
            transitions = []
            for i, value in enumerate(state):
                if value == 1:
                    transitions.append([(1, .6), (2 if model == 'SIR' else 0, .4)])
                elif value == 2:
                    transitions.append([(2, 1.)])
                else:
                    contacts = sum(s == 1 for j, s in enumerate(state) if abs(i - j) == 1)
                    avoid = .65 ** contacts
                    transitions.append([(0, avoid), (1, 1 - avoid)])
            for outcome in product(*transitions):
                updated[tuple(s for s, _ in outcome)] += mass * prod(p for _, p in outcome)
        states = updated
    counts = Counter()
    for state, mass in states.items():
        counts[state.count(1)] += mass
    return counts


def test_final_count_distributions():
    cases = [(nx.path_graph(3), dict(start=model, infected=[0, 2], b=.35, d=.4), 4,
              'infected_count', infection_law(model)) for model in ['SIS', 'SIR']]
    # One asynchronous voter update and two simultaneous message proposals.
    cases += [(nx.star_graph(4), dict(start='voter', initial_state={i: int(i == 0) for i in range(5)}),
               1, 'active_count', {0: .2, 2: .8}),
              (nx.path_graph(3), dict(start='competitive_cascade', message_seeds={1: [0], 2: [2]},
                                      tracked_state=1, probability={1: .7, 2: .5}),
               1, 'active_count', {1: .475, 2: .525})]
    trials = 1024
    for graph, start, steps, metric, expected in cases:
        result = evaluate(graph, metrics=metric, scenarios={'timeline': [start, dict(advance=steps)]},
                          trials=trials, seed=92017)
        observed = Counter(row['scores'][metric] for row in result['cases'][0]['trials'])
        assert sum(observed.values()) == trials and set(observed) <= set(expected)
        for count, probability in expected.items():
            # Fixed seed with a conservative binomial allowance for each count.
            deviation = sqrt(trials * probability * (1 - probability))
            assert abs(observed[count] - trials * probability) <= 6 * deviation + 1


def test_timed_protection_failure_and_block():
    graph = nx.path_graph(7)
    for start, metric in [(dict(start='SIS', infected=[0], b=1, d=0), 'infected_count'),
                          (dict(start='independent_cascade', seeds=[0], probability=1), 'active_count'),
                          (dict(start='linear_threshold', seeds=[0], threshold=1), 'active_count')]:
        for t in [1, 2, 3, 4]:
            events = [dict(actions=[dict(protected_nodes=[2], monitors=[3])]), start,
                      dict(advance=1), dict(remove_nodes=[2, 6]), dict(advance=t - 1),
                      dict(actions=[dict(blocked_edges=[(t, t + 1)])]), dict(advance=6)]
            result = evaluate(graph, scenarios=dict(timeline=events), metrics=[metric, 'detection_delay'],
                              measure_options=dict(detection_delay=dict(miss=12)), seed=23)
            assert result['scores'][metric] == t + 1
            assert result['scores']['detection_delay'] == (3 if t >= 3 else 12)


def test_local_load_transfers():
    graph = nx.Graph()
    graph.add_nodes_from(range(7))
    graph.add_edges_from([(0, 2), (0, 3), (1, 3), (1, 4), (2, 5), (3, 5), (4, 5)])
    for policy in ['degree', 'greedy', 'proportional']:
        load = np.array([5., 4., 2., 1., 2., 1., 3.])
        capacity = np.array([5., 4., 3., 3., 2., 3., 3.])
        settings = dict(allocation=policy, initial_load=dict(enumerate(load)), capacities=dict(enumerate(capacity)),
                        overload_tolerance=1e-10)
        if policy == 'degree':
            settings['beta'] = 2
        initial = [0, 1, 6]
        sim = Cascading(graph, model='local_load_sharing', initial_failures=initial,
                        seed=8, _prepare_plots=False, **settings)
        timeline = [dict(start='local_load_sharing', **settings), dict(remove_nodes=initial)]
        failed = np.isin(list(graph), initial)
        lost = 0.
        adjacency = nx.to_numpy_array(graph)
        for _ in range(4):
            expected = dict(served_load=sum(load[~failed]), pending_load=sum(load[failed]), lost_load=lost)
            scores = evaluate(graph, metrics=list(expected), scenarios={'timeline': timeline})['scores']
            for key, value in expected.items():
                assert np.isclose(scores[key], value)
            routes = adjacency * failed[:, None] * ~failed
            spare = np.maximum(0, capacity - load)
            flow = np.zeros_like(routes)
            for u in np.flatnonzero(failed & (load > 0)):
                targets = np.flatnonzero(routes[u])
                if not len(targets):
                    lost += load[u]
                elif policy == 'greedy':
                    order = targets[np.argsort(-spare[targets], kind='stable')]
                    filled = np.minimum(load[u], np.cumsum(spare[order]))
                    flow[u, order] = np.diff(np.r_[0, filled]) + (load[u] - filled[-1]) / len(order)
                else:
                    weights = (adjacency.sum(0) ** 2 if policy == 'degree' else spare)[targets]
                    flow[u, targets] = load[u] * (weights / sum(weights) if sum(weights) else 1 / len(targets))
            load[failed] = 0
            load += flow.sum(0)
            failed |= load > capacity + 1e-10
            sim.run_local_load_sharing_step()
            actual = np.zeros_like(flow)
            for edge, amount in sim.last_transfers.items():
                actual[edge] = amount
            np.testing.assert_allclose(actual, flow)
            assert sim.failed == set(np.flatnonzero(failed))
            assert np.isclose(sim.lost_load, lost)
            timeline.append(dict(advance=1))


def main():
    test_local_load_transfers()
    test_legacy_redistribution_rounds()
    test_final_count_distributions()
    test_timed_protection_failure_and_block()


if __name__ == '__main__':
    main()
