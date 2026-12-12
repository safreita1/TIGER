"""Distinguish a blocked attempt from a successful removal."""

import networkx as nx

from graph_tiger.evaluation import evaluate


graph = nx.star_graph(4)
case = {'timeline': [{'defense': 'id_node', 'budget': 1},
                     {'attack': 'id_node', 'budget': 1}]}
report = evaluate(graph, metrics='reachable_pair_retention', scenarios=case, trace=True, seed=29)
print(report['cases'][0]['trace'])
assert report['cases'][0]['trace'][-1]['blocked'] == [0]
assert report['scores']['reachable_pair_retention'] == 1
