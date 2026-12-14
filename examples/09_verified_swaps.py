"""Check the improved EdgeRewire selector on a small graph."""

import networkx as nx

from graph_tiger.optimization import optimize


graph = nx.path_graph(10)
graph.add_edges_from([(0, 2), (7, 9), (1, 3), (6, 8)])
# One swap changes two links. Requiring connectivity rules out a split.
plan = optimize(graph, 'rewire_edge', 1, 'algebraic_connectivity', 'maximize',
                mode='degree_preserving', method='edgerewire',
                budget_unit='swaps', connectivity='require', seed=29)
# The estimate guides the search. The measured gain decides acceptance.
print('Selected swap', plan['actions'])
print('Algebraic connectivity gains', plan['metadata']['gains'])
assert plan['spent'] == 1 and plan['after'] > plan['before']
