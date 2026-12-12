"""Observe the same route improvement at a common five-round deadline."""

import networkx as nx

from graph_tiger.evaluation import evaluate


graph = nx.Graph([('S', 'A'), ('A', 'T'), ('S', 'B'), ('B', 'T'),
                  ('S', 'C'), ('C', 'D'), ('D', 'T')])
counts = []
for delay in [None, 0, 1, 2]:
    timeline = [{'start': 'motter_lai', 'r': 0.2}, {'remove_nodes': ['A']}]
    plan = None
    if delay is not None:
        timeline.extend([{'advance': delay}, {'decision': 'upgrade'}])
        plan = {'actions': [{'added': [('S', 'T')]}]}
    timeline.append({'advance': 5 - (delay or 0)})
    result = evaluate(graph, plan, metrics='reachable_pairs', trace=True,
                      scenarios={'timeline': timeline}, seed=29)
    counts.append(result['scores']['reachable_pairs'])
print(counts)
assert counts == [0, 10, 6, 1]
