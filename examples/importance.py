"""Find sites with the same degree but different consequences of failure."""
import matplotlib.pyplot as plt
import networkx as nx
from graph_tiger.evaluation import evaluate
from graph_tiger.service import alternative_paths
from graph_tiger.structure import alternative_betweenness

graph = nx.path_graph(7)
scores = alternative_betweenness(graph, k=2)
loss = []
for v in graph:
    report = evaluate(graph, scenarios={'remove_nodes': [v]}, metrics='reachable_pairs')
    loss.append(21 - report['scores']['reachable_pairs'])
    print(v, graph.degree(v), scores[v], loss[-1])
assert graph.degree(1) == graph.degree(3) and loss[1] == 11 and loss[3] == 15
plt.scatter(list(scores.values()), [loss[v] for v in scores])
plt.xlabel('Alternative-path betweenness')
plt.ylabel('Pairs lost after removal')
plt.savefig('damage.png')

# Add one bypass and check which intermediate sites the two routes share.
graph.add_edge(0, 4)
routes = alternative_paths(graph, 0, 6, count=2)
print('Routes after adding the bypass', routes)
assert routes == [[0, 4, 5, 6], [0, 1, 2, 3, 4, 5, 6]]
