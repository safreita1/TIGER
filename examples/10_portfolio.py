"""Share capacity, buy an upgrade or add a bypass. An intact graph can be overloaded."""

import networkx as nx

from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize

graph = nx.path_graph(4)
nx.set_edge_attributes(graph, 2, 'capacity')
trips = [(0, 2, 4), (1, 3, 4)]
options = {'delivered': {'trips': trips}}
pool = [{'capacity': [(0, 1, 2)], 'cost': 1},
        {'capacity': [(1, 2, 2)], 'cost': 2},
        {'added': [(0, 2)], 'attributes': [{'capacity': 4}], 'cost': 3}]

for solver in ['enumerate', 'beam']:
    plan = optimize(graph, 'portfolio', 3, 'delivered', 'maximize', method='joint',
                    solver=solver, beam_width=2, candidates=pool, measure_options=options,
                    floors={'delivered': 4}, seed=29)
    assert (plan['before'], plan['after'], plan['spent']) == (2, 6, 3)
    assert plan['metadata']['optimal'] == (solver == 'enumerate')
    print(solver, plan['actions'])

# Use a held-out outage after selecting one common advance investment.
report = evaluate(graph, plan, metrics='delivered', scenarios={'remove_edges': [(2, 3)]})
assert report['scores']['delivered'] == 4
print('Delivered under the held-out outage', report['scores']['delivered'])
