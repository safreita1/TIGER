"""Follow two trips that share the same bottleneck."""
from math import isclose
import networkx as nx
from graph_tiger.service import delivery

graph = nx.path_graph(4)
trips = [(0, 2, 6), (1, 3, 4)]
for capacity in [5, 8, 10]:
    graph[1][2]['capacity'] = capacity
    result = delivery(graph, trips)
    print(capacity, result['reachable_demand'], result['delivered'])
    assert result['reachable_demand'] == 10
    assert result['delivered'] == capacity

# If the shared link closes, both groups need the same bypass.
graph.add_edge(0, 3, capacity=7)
routes = [[[0, 1, 2], [0, 3, 2]], [[1, 2, 3], [1, 0, 3]]]
backup = delivery(graph, trips, routes=routes, blocked_edges=[(1, 2)])
print(backup['paths'], backup['delivered'])
assert backup['reachable_demand'] == 10 and isclose(backup['delivered'], 7)
