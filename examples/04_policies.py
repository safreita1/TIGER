"""Check what happens when an attack targets a protected hub."""

import networkx as nx

from graph_tiger.evaluation import evaluate


graph = nx.star_graph(4)
# Both initial-degree policies choose the hub. Protection takes effect first.
case = {'timeline': [{'defense': 'id_node', 'budget': 1},
                     {'attack': 'id_node', 'budget': 1}]}
report = evaluate(graph, metrics='reachable_pair_retention', scenarios=case, trace=True, seed=29)
for step in report['cases'][0]['trace']:
    print(step['event'], 'blocked', step['blocked'], 'failed', step['failed'])
print('Pair retention', report['scores']['reachable_pair_retention'])
assert report['cases'][0]['trace'][-1]['blocked'] == [0]
assert report['scores']['reachable_pair_retention'] == 1

# Require a successful removal. After the blocked attempt, a leaf fails.
case['timeline'][1]['budget_rule'] = 'successes'
report = evaluate(graph, metrics='reachable_pair_retention', scenarios=case, trace=True, seed=29)
last = report['cases'][0]['trace'][-1]
print('Blocked', last['blocked'], 'removed', last['failed'], 'retention', report['scores'])
assert last['blocked'] == [0] and len(last['failed']) == 1
assert report['scores']['reachable_pair_retention'] == .6
