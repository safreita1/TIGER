"""Check how an EdgeRewire swap changes connectivity while keeping every node degree fixed."""

import networkx as nx

from graph_tiger.evaluation import evaluate
from graph_tiger.graphs import graph_loader
from graph_tiger.optimization import optimize


graph = nx.path_graph(10)
graph.add_edges_from([(0, 2), (7, 9), (1, 3), (6, 8)])
# One swap changes two links. Requiring connectivity rules out a split.
plan = optimize(graph, 'rewire_edge', 1, 'algebraic_connectivity', 'maximize',
                mode='degree_preserving', method='edgerewire',
                budget_unit='swaps', connectivity='require', seed=29)
# TIGER ranks swaps by estimated gain and checks the actual gain before accepting a swap.
print('Selected swap', plan['actions'])
print('Algebraic connectivity gains', plan['metadata']['gains'])
assert plan['spent'] == 1 and plan['after'] > plan['before']

# Each alternative buys one complete swap on the same input.
selected = evaluate(graph, plan, metrics='algebraic_connectivity', trace='graph')
edited = selected['cases'][0]['trace'][-1]['graph']
control = graph_loader('SWAP', graph=graph, swaps=1, max_tries=500, seed=29)
for label, candidate in [('EdgeRewire', edited), ('Random', control)]:
    assert dict(candidate.degree()) == dict(graph.degree())
    assert nx.is_connected(candidate)
    score = evaluate(candidate, metrics='algebraic_connectivity')['scores']['algebraic_connectivity']
    print(label, 'measured gain', score - plan['before'])
