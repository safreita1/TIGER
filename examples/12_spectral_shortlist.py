"""Generate a restricted set and compare estimates with measured gains."""

import networkx as nx

from graph_tiger.edge_manipulation import spectral_candidates
from graph_tiger.indices import resistance_estimates
from graph_tiger.optimization import optimize

graph = nx.connected_watts_strogatz_graph(60, 4, 0.15, seed=29)
pool = spectral_candidates(graph, modes=3, per_end=4, retirement_cap=3)
moves = pool['replacements']
estimates = pool['estimates']
order = sorted(range(len(moves)), key=lambda i: -estimates[i]['algebraic_connectivity'])
plan = optimize(graph, 'rewire_edge', 1, 'algebraic_connectivity', 'maximize', mode='replacement',
                candidates=[moves[i] for i in order[:5]], connectivity='require', seed=29)
print('Verified change', plan['after'] - plan['before'])
assert plan['after'] >= plan['before']

order = sorted(range(len(moves)), key=lambda i: estimates[i]['effective_resistance'])
plan = optimize(graph, 'rewire_edge', 1, 'resistance_decrease', 'maximize', mode='replacement',
                candidates=[moves[i] for i in order[:5]], connectivity='require', seed=29)
assert plan['before'] == 0 and plan['after'] >= 0
print('Verified decrease for a replacement', plan['after'])

edges = pool['additions']
prediction = resistance_estimates(graph, edges, probes=30, seed=29)
screen = {'method': 'probes', 'probes': 30, 'keep': 5}
plan = optimize(graph, 'add_edge', 1, 'effective_resistance', 'minimize',
                candidates=edges, numerics={'screen': screen, 'update': 'low_rank'}, seed=29)
assert plan['spent'] == 1 and plan['after'] < plan['before']
chosen = edges.index(plan['actions'][0]['added'][0])
print('Estimated and verified decrease', prediction['decrease'][chosen], plan['before'] - plan['after'])
