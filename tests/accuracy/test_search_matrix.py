"""Small bounded search spaces with an independent path-length oracle."""

from itertools import combinations, product

import networkx as nx
import pytest

from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize


def test_search_and_replay_matrix():
    searches = [('ranked', None), ('greedy', None), ('joint', 'enumerate'), ('joint', 'beam')]
    for isolated, weighted, backend in product([False, True], [False, True], ['cpu', 'auto']):
        g = nx.cycle_graph(6)
        if isolated:
            g.add_node(6)
        options = dict(backend=backend, disconnected='largest_component' if isolated else 'raise')
        if weighted:
            nx.set_edge_attributes(g, 2., 'length')
            options['edge_fields'] = {'distance': 'length'}
        pool = list(g.edges)[:4]

        def score(edges, g=g, weighted=weighted):
            current = g.copy()
            current.remove_edges_from(edges)
            component = current.subgraph(max(nx.connected_components(current), key=len))
            length = max(max(d.values()) for _, d in nx.all_pairs_shortest_path_length(component))
            return length * (2 if weighted else 1)

        for (method, solver), direction, budget in product(searches, ['maximize', 'minimize'], [0, 1, 2]):
            # Only disconnected-policy runs admit a second cut on this ring.
            if budget == 2 and not isolated:
                continue
            plan = optimize(g, 'remove_edge', budget, 'diameter', direction, candidates=pool, method=method,
                            solver=solver, spend='exact', seed=13, **options,
                            **({'beam_width': 8} if solver == 'beam' else {}))
            edges = [edge for move in plan['actions'] for edge in move['removed']]
            assert len(set(edges)) == plan['spent'] == budget
            assert score(edges) == plan['after'] == evaluate(g, plan, metrics='diameter')['scores']['diameter']
            if method == 'joint':
                best = max if direction == 'maximize' else min
                assert plan['after'] == best(score(group) for group in combinations(pool, budget))


@pytest.mark.parametrize('overrides,reason', [
    (dict(action='unknown'), 'action'), (dict(direction='up'), 'direction'),
    (dict(method='ranked', solver='beam'), 'solver'), (dict(budget_unit='swaps'), 'swaps'),
    (dict(budget=-1), 'budget'), (dict(max_evaluations=0), 'max_evaluations'),
    (dict(method='joint', solver='beam', beam_width=0), 'beam_width'),
    (dict(action='portfolio'), 'candidates'), (dict(objective=2), 'objective'),
    (dict(action='remove_node', candidates=[99]), 'candidate node'),
    (dict(candidates=[(0, 0)]), 'endpoints'), (dict(candidates=[(0, 1)]), 'availability'),
    (dict(edge_fields={'distance': 'length'}, numerics={'update': 'low_rank'}), 'low_rank'),
    (dict(floors={'diameter': 3}), 'floors'), (dict(numerics={'update': 'low_rank'}), 'low_rank'),
    (dict(method='miobi'), 'miobi'), (dict(numerics={'verify': 'never'}), 'verification'),
    (dict(numerics={'screen': {'method': 'probes'}}), 'probe'),
    (dict(numerics={'screen': {'method': 'first_order', 'keep': 0}}), 'first-order'),
    (dict(method='edgerewire'), 'edgerewire'),
    (dict(action='rewire_edge', mode='fixed_endpoint', candidates=[dict(removed=[(0, 1)], added=[(2, 4)])]),
     'fixed endpoint'),
    (dict(action='rewire_edge', mode='degree_preserving', budget=2,
          candidates=[dict(removed=[(0, 1)], added=[(0, 2)])]), 'number of replacement'),
    (dict(action='rewire_edge', mode='degree_preserving', budget=2,
          candidates=[dict(removed=[(0, 1), (1, 2)], added=[(1, 3), (0, 2)])]), 'four distinct')])
def test_incompatible_searches_fail_explicitly(overrides, reason):
    graph = nx.path_graph(5)
    nx.set_edge_attributes(graph, 1., 'length')
    options = dict(action='add_edge', budget=1, objective='diameter', direction='minimize')
    options.update(overrides)
    with pytest.raises(ValueError, match=reason):
        optimize(graph, **options)
