"""Count the station pairs that can still reach each other after a closure."""

import networkx as nx

from graph_tiger.evaluation import evaluate


# Closing 1 in 0–1–2–3 leaves only the one-hop trip between 2 and 3.

graph = nx.path_graph(4)
result = evaluate(graph, metrics=['average_inverse_distance', 'reachable_pair_retention'],
                  scenarios={'remove_nodes': [1]})
# The surviving sites form three pairs. The original sites formed six.
print(result['scores'])
assert result['scores']['average_inverse_distance'] == 1 / 3
assert result['scores']['reachable_pair_retention'] == 1 / 6
