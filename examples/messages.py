"""Compare gradual adoption and competing messages on five sites."""
import networkx as nx
from graph_tiger.influence import Influence

graph = nx.path_graph(5)
settings = [
    ('independent_cascade', dict(seeds=[0], probability=1)),
    ('linear_threshold', dict(seeds=[0], threshold=.5)),
    ('voter', dict(initial_state={v: int(v == 0) for v in graph})),
    ('competitive_cascade', dict(message_seeds={1: [0], 2: [4]}, probability=1,
                                 priority=[1, 2], tie_break='priority'))]
for model, options in settings:
    sim = Influence(graph, model=model, runs=1, steps=4, seed=5, **options)
    curve = sim.run_single_sim()
    print(model, curve)
    if model in ['independent_cascade', 'linear_threshold']:
        assert list(curve) == [1, 2, 3, 4, 5]
    elif model == 'competitive_cascade':
        assert curve[-1] == 3
    else:
        assert abs(curve[1] - curve[0]) <= 1
