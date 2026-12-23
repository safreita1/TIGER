"""Compare protection plans against a separate enumeration of surviving paths."""

from itertools import combinations

import networkx as nx
import numpy as np
import pytest

from graph_tiger.attacks import Attack
from graph_tiger.defenses import Defense
from graph_tiger.optimization import optimize


def check_protection(graph, kind, budget):
    edges = list(graph.edges)
    sites = list(graph)
    cases = [dict(weight=1, remove_nodes=sites[1:3], remove_edges=edges[-2:]),
             dict(weight=3, remove_nodes=sites[-2:], remove_edges=edges[:3])]
    candidates = sites if kind == 'node' else [(v, u) for u, v in edges]
    key = 'protected_nodes' if kind == 'node' else 'protected_edges'

    def score(picks):
        total = 0
        for case in cases:
            h = graph.copy()
            h.remove_nodes_from(v for v in case['remove_nodes'] if kind != 'node' or v not in picks)
            h.remove_edges_from((u, v) for u, v in case['remove_edges'] if kind != 'edge' or (v, u) not in picks)
            total += case['weight'] * sum(nx.has_path(h, u, v) for u, v in combinations(h, 2))
        return total / 4

    options = dict(candidates=candidates, scenarios=cases, aggregate='mean', spend='exact', seed=11)
    best = max(score(group) for group in combinations(candidates, budget))
    for method in ['ranked', 'greedy', 'joint', 'beam']:
        solver = dict(method='joint', solver='beam', beam_width=100) if method == 'beam' else dict(method=method)
        plan = optimize(graph, 'protect_' + kind, budget, 'reachable_pairs', 'maximize', **solver, **options)
        chosen = [v for action in plan['actions'] for v in action[key]]
        assert len(set(chosen)) == plan['spent'] == budget
        assert np.isclose(plan['after'], score(chosen))
        if method in ['joint', 'beam']:
            assert plan['after'] == best
        else:
            for i, v in enumerate(chosen):
                prefix = chosen[:i] if method == 'greedy' else []
                remaining = [x for x in candidates if x not in chosen[:i]]
                assert v == max(remaining, key=lambda x: score(prefix + [x]))


def test_protection_methods():
    for graph in [nx.path_graph(6), nx.cycle_graph(6), nx.barbell_graph(3, 1)]:
        for kind in ['node', 'edge']:
            check_protection(graph, kind, 2)


@pytest.mark.quick
def test_attack_and_defense_histories():
    graph = nx.barbell_graph(4, 3)
    for model in [Attack, Defense]:
        for defense in ['id_node', 'rewire_edge_random']:
            options = {'k_a': 2} if model is Defense else {}
            sim = model(graph, attack='rd_node', defense=defense, k_d=2, steps=2,
                        runs=1, seed=7, _prepare_plots=False, **options)
            current = graph.copy()
            actions = sim.edge_changes if model is Attack else sim.protected
            protected = sim.protected if isinstance(sim.protected, list) else []
            if model is Attack and actions:
                current.remove_edges_from(actions['removed'])
                current.add_edges_from(actions['added'])
            targets = current.copy()
            for node in sim.attacked:
                assert targets.degree(node) == max(dict(targets.degree).values())
                targets.remove_node(node)
            if model is Defense:
                current.remove_nodes_from(set(sim.attacked) - set(protected))
            curve = []
            for step in range(3):
                if step and model is Attack and sim.attacked[step - 1] not in protected:
                    current.remove_node(sim.attacked[step - 1])
                if step and model is Defense and isinstance(actions, dict):
                    current.remove_edge(*actions['removed'][step - 1])
                    current.add_edge(*actions['added'][step - 1])
                curve.append(max(map(len, nx.connected_components(current))))
            assert curve == sim.run_single_sim()


def main():
    test_attack_and_defense_histories()
    test_protection_methods()


if __name__ == '__main__':
    main()
