"""Close a path into a cycle and check both spectra."""
import math
import networkx as nx
from graph_tiger.evaluation import evaluate

graph = nx.path_graph(4)
metrics = ['spectral_radius', 'algebraic_connectivity', 'effective_resistance']
for network in [graph, nx.cycle_graph(4)]:
    result = evaluate(network, metrics=metrics)
    print(result['scores'])
for name, expected in zip(metrics, [2, 2, 5]):
    assert math.isclose(result['scores'][name], expected)
