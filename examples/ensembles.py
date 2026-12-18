"""Separate the effect of the graph model from variation between draws."""
from statistics import mean
import matplotlib.pyplot as plt
import networkx as nx
from graph_tiger.graphs import graph_loader

# Hold size fixed and aim for about four neighbors per site.
fig, (dist, clustering) = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
for key, options in [('GNM', {'m': 200}), ('WS', {'m': 4, 'p': .08}), ('BA', {'m': 2})]:
    values = []
    degrees = []
    for seed in range(5):
        graph = graph_loader(key, n=100, seed=seed, **options)
        values.append(nx.average_clustering(graph))
        degrees.extend(d for _, d in graph.degree())
    print(key, 'mean degree', mean(degrees), 'maximum', max(degrees),
          'mean clustering', round(mean(values), 3))
    assert len(graph) == 100 and all(0 <= x <= 1 for x in values)
    dist.hist(degrees, bins=range(33), histtype='step', label=key)
    clustering.plot(range(5), values, 'o-', label=key)

dist.set(xlabel='Degree', ylabel='Sites across five graphs')
clustering.set(xlabel='Graph seed', ylabel='Mean local clustering', xticks=range(5))
dist.legend()
clustering.legend()
fig.savefig('ensembles.png')

randomized = graph_loader('SWAP', graph=graph, swaps=30, max_tries=500, seed=7)
assert dict(graph.degree()) == dict(randomized.degree())
print('Clustering before and after swaps', nx.average_clustering(graph),
      nx.average_clustering(randomized))
