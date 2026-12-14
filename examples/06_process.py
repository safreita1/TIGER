"""Compare two epidemic models on a seeded graph using existing simulation classes."""

import networkx as nx

from graph_tiger.diffusion import Diffusion
from graph_tiger.evaluation import evaluate


# Use one worker for a serial reference or -1 for all available CPUs.
n_jobs = 2
graph = nx.watts_strogatz_graph(72, 4, 0.12, seed=29)
for model in ['SIS', 'SIR']:
    runs = Diffusion(graph, model=model, runs=10, steps=25, b=0.095, d=0.20, c=0.06, seed=29)
    curve = runs.run_simulation(n_jobs=n_jobs)
    assert len(curve) == 26
    print(model, curve[-1])


# Compare contacts within each group of 12 people with contacts between groups.
for u, v in graph.edges:
    graph[u][v]['risk'] = 0.12 if u // 12 == v // 12 else 0.04

study = {'timeline': [{'start': 'SIS', 'infected': [0], 'd': 0.2},
                      {'advance': 5}, {'defense': 'add_edge_preferential', 'budget': 1},
                      {'advance': 20}]}
report = evaluate(graph, scenarios=study, metrics=['prevalence', 'peak_infected'],
                  edge_fields={'probability': 'risk'}, edge_attributes={'risk': 0.04},
                  trials=10, seed=29, n_jobs=n_jobs)
print(report['scores'], report['cases'][0]['standard_error'])
assert 0 <= report['scores']['prevalence'] <= 1
