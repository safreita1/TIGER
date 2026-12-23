"""Compare the fewest stops with the shortest journey."""
from tempfile import TemporaryDirectory
from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx
from graph_tiger.service import delivery

graph = nx.Graph()
graph.add_edge('A', 'B', minutes=4, seats=6)
graph.add_edge('B', 'C', minutes=6, seats=4)
graph.add_edge('A', 'C', minutes=12, seats=8)
with TemporaryDirectory() as folder:
    path = Path(folder) / 'trains.graphml'
    nx.write_graphml(graph, path)
    loaded = nx.read_graphml(path)
assert set(loaded) == set(graph)
assert all(loaded[u][v] == attributes for u, v, attributes in graph.edges(data=True))
trips = [('A', 'C', 8)]
fields = {'capacity': 'seats'}
direct = delivery(graph, trips, edge_fields=fields)
fields['distance'] = 'minutes'
fast = delivery(loaded, trips, edge_fields=fields)
for result in [direct, fast]:
    print(result['paths'][0], result['delivered'])
assert direct['delivered'] == 8 and fast['delivered'] == 4

positions = {'A': (0, 0), 'B': (1, 1), 'C': (2, 0)}
labels = {(u, v): f"{e['minutes']} min, {e['seats']} seats" for u, v, e in graph.edges(data=True)}
nx.draw_networkx(graph, positions, node_color='#b9e1d8')
nx.draw_networkx_edge_labels(graph, positions, edge_labels=labels)
plt.axis('off')
plt.savefig('trains.png')
