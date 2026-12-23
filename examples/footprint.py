"""A failure footprint can cross a road without touching its midpoint."""
import matplotlib.pyplot as plt
import networkx as nx
from graph_tiger.failures import sample_failures
from graph_tiger.evaluation import evaluate

graph = nx.path_graph(3)
positions = {0: (0, 0), 1: (10, 0), 2: (20, 0)}
center, radius = (2, 0), 1
fig, ax = plt.subplots(figsize=(8, 2), constrained_layout=True)
nx.draw_networkx(graph, positions, node_color='#cce9e3', ax=ax)
ax.add_patch(plt.Circle(center, radius, color='#cc5a34', alpha=.4))
ax.scatter([5, 15], [0, 0], marker='x', color='#173b47', zorder=3)
ax.text(center[0], 1.3, 'Exposed area', ha='center')
for x in [5, 15]:
    ax.text(x, -.9, 'Midpoint', ha='center')
ax.set(aspect='equal', xlim=(-1, 21), ylim=(-1.5, 2))
ax.axis('off')
fig.savefig('footprint.png')

for mode in ['midpoint', 'route']:
    cases = sample_failures(graph, asset='edge', positions=positions, centers=[center],
                            radius=radius, edge_location=mode, seed=7)
    value = evaluate(graph, scenarios=cases, metrics='reachable_pairs')['scores']['reachable_pairs']
    print(mode, cases, value)
    assert value == (3 if mode == 'midpoint' else 1)

# One common cause closes two adjacent sites. Compare two separated closures.
line = nx.path_graph(7)
for group, expected in [([2, 3], 4), ([1, 5], 3)]:
    cases = sample_failures(line, groups=[group], count=1, seed=7)
    pairs = evaluate(line, scenarios=cases, metrics='reachable_pairs')['scores']['reachable_pairs']
    print(group, pairs)
    assert pairs == expected
