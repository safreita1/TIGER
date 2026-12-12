"""Compare surviving pairs with retention over the original population."""

import networkx as nx

from graph_tiger.evaluation import evaluate


graph = nx.path_graph(4)
result = evaluate(graph, metrics=['average_inverse_distance', 'reachable_pair_retention'],
                  scenarios={'remove_nodes': [1]})
print(result['scores'])
assert result['scores']['average_inverse_distance'] == 1 / 3
assert result['scores']['reachable_pair_retention'] == 1 / 6
