"""Plot equal-budget attacks on two graph families."""
import matplotlib.pyplot as plt
import numpy as np
from graph_tiger.attacks import Attack
from graph_tiger.graphs import graph_loader

for key, options in [('BA', {'m': 2}), ('GNM', {'m': 200})]:
    graph = graph_loader(key, n=100, seed=17, **options)
    for rule, style in [('rnd_node', '--'), ('rd_node', '-')]:
        trials = [Attack(graph, attack=rule, runs=1, steps=20, seed=s).run_simulation()
                  for s in range(31, 37)]
        curve = np.mean(trials, axis=0)
        assert len(curve) == 21 and all(a >= b for a, b in zip(curve, curve[1:]))
        line, = plt.plot(range(21), curve, style, label=key + ' ' + rule)
        plt.fill_between(range(21), np.min(trials, axis=0), np.max(trials, axis=0),
                         color=line.get_color(), alpha=.12)
plt.xlabel('Sites removed')
plt.ylabel('Sites in largest component')
plt.legend()
plt.savefig('removals.png')
