"""Share capacity, buy an upgrade or add a bypass. An intact graph can be overloaded."""

import networkx as nx

from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize

graph = nx.path_graph(4)
nx.set_edge_attributes(graph, 2, 'minutes')
nx.set_edge_attributes(graph, 2, 'seats')
fields = {'distance': 'minutes', 'capacity': 'seats'}
# Each request is (origin, destination, passengers). Both routes need link 1–2.
trips = [(0, 2, 4), (1, 3, 4)]
options = {'delivered': {'trips': trips}}
# The first two options add seats. The third buys a faster route around 1–2.
pool = [{'capacity': [(0, 1, 2)], 'cost': 1},
        {'capacity': [(1, 2, 2)], 'cost': 2},
        {'added': [(0, 2)], 'attributes': [{'minutes': 1, 'seats': 4}], 'cost': 3}]

# Enumeration checks every feasible combination. Beam search keeps two
# partial plans at a time and may miss the optimum.
for solver in ['enumerate', 'beam']:
    plan = optimize(graph, 'portfolio', 3, 'delivered', 'maximize', method='joint',
                    solver=solver, beam_width=2, candidates=pool, measure_options=options,
                    edge_fields=fields, floors={'delivered': 4}, seed=29)
    assert (plan['before'], plan['after'], plan['spent']) == (2, 6, 3)
    assert plan['metadata']['optimal'] == (solver == 'enumerate')
    print(solver, 'passengers served', plan['before'], 'to', plan['after'], plan['actions'])

# A five-minute bypass loses to the four-minute route, even with spare seats.
slow = {'added': [(0, 2)], 'attributes': [{'minutes': 5, 'seats': 4}]}
result = evaluate(graph, {'actions': [slow]}, metrics='delivered',
                  edge_fields=fields, measure_options=options)
assert result['scores']['delivered'] == 2

# Replay the last (beam) plan under an outage. It remembers the fields and the one-minute bypass.
report = evaluate(graph, plan, metrics='delivered', scenarios={'remove_edges': [(2, 3)]})
assert report['scores']['delivered'] == 4
print('Delivered under the held-out outage', report['scores']['delivered'])
