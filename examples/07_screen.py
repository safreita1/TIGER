"""Check whether the three highest ranked links include the best one."""

from time import perf_counter
import matplotlib.pyplot as plt
import networkx as nx

from graph_tiger.measures import run_measure
from graph_tiger.optimization import optimize


graph = nx.Graph([(0, 1), (1, 2), (2, 3), (1, 4), (1, 5)])
# Use a fast prediction to keep three links. Recompute connectivity for each of the three links.
options = {'screen': {'method': 'first_order', 'keep': 3}, 'verify': 'direct'}
direct = optimize(graph, 'add_edge', 1, 'algebraic_connectivity', 'maximize')
screened = optimize(graph, 'add_edge', 1, 'algebraic_connectivity', 'maximize', numerics=options)
print('Full search', direct['after'], 'best of three', screened['after'])
print('Loss from screening', direct['after'] - screened['after'])
assert direct['after'] > screened['after']
assert screened['metadata']['evaluations'] == 3

# A sampled score and a partial spectrum introduce different errors.
network = nx.connected_watts_strogatz_graph(80, 4, .1, seed=17)
for metric in ['average_vertex_betweenness', 'effective_resistance']:
    exact = run_measure(network, metric, raw=True)
    times, errors = [], []
    for k in [5, 10, 20, 40]:
        start = perf_counter()
        estimate = run_measure(network, metric, k=k, seed=17, raw=True)
        times.append(1000 * (perf_counter() - start))
        errors.append(100 * abs(estimate - exact) / exact)
        print(metric, k, 'relative error (%)', errors[-1])
    plt.scatter(times, errors, label=metric)
    for k, point in zip([5, 10, 20, 40], zip(times, errors)):
        plt.annotate(str(k), point, xytext=(2, 3), textcoords='offset points')
plt.xlabel('Elapsed time (ms)')
plt.ylabel('Absolute relative error (%)')
plt.legend()
plt.savefig('estimates.png')
