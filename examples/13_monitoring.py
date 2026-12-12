"""Compare detection times on the same deterministic spread trajectory."""

import networkx as nx

from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize

graph = nx.path_graph(5)
cases = [{'timeline': [{'decision': 'install'}, {'start': 'SIR', 'infected': [source], 'b': 1, 'd': 0},
                       {'advance': 4}]} for source in [0, 4]]
pool = [{'monitors': [v]} for v in graph]
plan = optimize(graph, 'portfolio', 1, 'detection_delay', 'minimize', method='joint',
                candidates=pool, scenarios=cases, aggregate='max', seed=29,
                measure_options={'detection_delay': {'miss': 6}})
assert plan['before'] == 6 and plan['after'] == 2 and plan['actions'][0]['monitors'] == [2]
print('Worst delay with one monitor', plan['after'])

# Transmission blocking leaves the route network intact.
block = {'actions': [{'blocked_edges': [(1, 2)]}]}
report = evaluate(graph, block, metrics=['infected_count', 'reachable_pairs'], scenarios=cases[0])
assert report['scores'] == {'infected_count': 2, 'reachable_pairs': 10}
print(report['scores'])
