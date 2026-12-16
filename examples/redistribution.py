"""How much reserve lets a leaf absorb its share of a failed hub?"""
import networkx as nx
from graph_tiger.cascading import Cascading
from graph_tiger.evaluation import evaluate

graph = nx.star_graph(3)
for reserve in [.5, 1.0]:
    sim = Cascading(graph, model='local_load_sharing', runs=1, steps=3,
                    initial_failures=[0], r=reserve, beta=0, seed=7)
    curve = sim.run_single_sim()
    print(reserve, curve, sim.lost_load)
    assert len(sim.failed) == (4 if reserve < 1 else 1)
    assert sum(sim.load[v] for v in graph if v not in sim.failed) + sim.lost_load == 6

# On a ring the remaining sites can reroute trips after the first failure.
for model in ['local_load_sharing', 'motter_lai']:
    events = [{'start': model, 'r': .5}, {'remove_nodes': [0]}, {'advance': 3}]
    result = evaluate(nx.cycle_graph(4), metrics='operating_fraction',
                      scenarios={'timeline': events}, trace='graph')
    counts = [len(frame['graph']) for frame in result['cases'][0]['trace']]
    print(model, counts)
    assert counts == ([4, 3, 3, 3, 3] if model == 'local_load_sharing' else [4, 3, 2, 2, 2])
