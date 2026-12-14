"""Optimize one common investment against the worse of two outages."""

import networkx as nx

from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures
from graph_tiger.optimization import optimize


graph = nx.path_graph(4)
cases = [{'remove_edges': [(1, 2)]}, {'remove_edges': [(2, 3)]}]
# Choose once, before learning which link will fail. Maximize the lower score.
plan = optimize(graph, 'protect_edge', 1, 'reachable_pair_retention', 'maximize',
                scenarios=cases, aggregate='min', seed=29)
report = evaluate(graph, plan, metrics='reachable_pair_retention',
                  scenarios=cases, aggregate='min', trace=True)
print(plan['actions'], 'worst retention', report['scores']['reachable_pair_retention'])
assert report['scores']['reachable_pair_retention'] == 0.5


# Evaluate on a fresh sample without selecting a new plan.
outages = sample_failures(graph, asset='edge', count=1, trials=50, seed=31)
validation = evaluate(graph, plan, metrics='reachable_pair_retention',
                      scenarios=outages, aggregate='mean')
print('Mean retention on new outages', validation['scores']['reachable_pair_retention'])
