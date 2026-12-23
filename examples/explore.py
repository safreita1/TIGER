"""Count routes between four stations and save their positions."""
import matplotlib.pyplot as plt
import networkx as nx
from graph_tiger.evaluation import evaluate

graph = nx.path_graph(4)
positions = {i: (i, 0) for i in graph}
result = evaluate(graph, metrics=['reachable_pairs', 'component_count'],
                  scenarios={'remove_nodes': [1]}, trace='graph')
after = result['cases'][0]['trace'][-1]['graph']
print(dict(graph.degree()), result['scores'])
assert result['scores'] == {'reachable_pairs': 1, 'component_count': 2}

fig, axes = plt.subplots(2, 1, figsize=(6, 3))
for ax, network, label in zip(axes, [graph, after], ['Before', 'Station 1 closed']):
    nx.draw_networkx(network, positions, ax=ax, node_color='#b9e1d8')
    ax.set(xlim=(-.4, 3.4), title=label)
    ax.set_axis_off()
fig.tight_layout()
fig.savefig('stations.png')
