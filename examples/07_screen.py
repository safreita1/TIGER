"""Measure the loss from a short first-order ranking."""

import networkx as nx

from graph_tiger.optimization import optimize


graph = nx.Graph([(0, 1), (1, 2), (2, 3), (1, 4), (1, 5)])
options = {'screen': {'method': 'first_order', 'keep': 3}, 'verify': 'direct'}
direct = optimize(graph, 'add_edge', 1, 'algebraic_connectivity', 'maximize')
screened = optimize(graph, 'add_edge', 1, 'algebraic_connectivity', 'maximize', numerics=options)
print('Loss from screening', direct['after'] - screened['after'])
assert direct['after'] > screened['after']
assert screened['metadata']['evaluations'] == 3
