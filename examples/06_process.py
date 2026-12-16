"""Compare SIS and SIR outbreaks, then add a contact during an SIS outbreak."""

import matplotlib.pyplot as plt
import networkx as nx

from graph_tiger.diffusion import Diffusion
from graph_tiger.evaluation import evaluate


# Use one worker for a serial reference or -1 for all available CPUs.
n_jobs = 2
graph = nx.watts_strogatz_graph(72, 4, 0.12, seed=29)
# One graph for both models. Each infected contact transmits with probability b
# per round, and each infected person recovers with probability d.
for model in ['SIS', 'SIR']:
    runs = Diffusion(graph, model=model, runs=10, steps=25, b=0.095, d=0.20, c=0.06, seed=29)
    curve = runs.run_simulation(n_jobs=n_jobs)
    assert len(curve) == 26
    outcome = 'infected' if model == 'SIS' else 'recovered'
    print(model, 'mean number', outcome, 'after 25 steps', curve[-1])

# Compare the same outcome for both processes, starting from site 0.
for model in ['SIS', 'SIR']:
    histories = []
    for seed in range(10):
        events = [{'start': model, 'infected': [0], 'b': .095, 'd': .2}, {'advance': 25}]
        result = evaluate(graph, scenarios={'timeline': events}, metrics='infected_count',
                          trace=True, seed=seed)
        histories.append([step['outcomes']['infected_count'] for step in result['cases'][0]['trace']])
    averages = [sum(values) / len(values) for values in zip(*histories)]
    assert len(averages) == 26 and averages[0] == 1
    line, = plt.plot(averages, label=model)
    plt.plot(histories[0], '--', color=line.get_color(), alpha=.6)
plt.xlabel('Round')
plt.ylabel('Currently infected')
plt.legend()
plt.savefig('infections.png')


# Use a higher risk within each group of 12 than between groups.
for u, v in graph.edges:
    graph[u][v]['risk'] = 0.12 if u // 12 == v // 12 else 0.04

# Start a separate SIS study with one infection. The link added at round five
# needs a risk too. It uses 0.04 regardless of the endpoints.
start = {'start': 'SIS', 'infected': [0], 'd': 0.2}
add = {'defense': 'add_edge_preferential', 'budget': 1}
for label, intervention in [('Unchanged', []), ('One new contact', [add])]:
    events = [start, {'advance': 5}] + intervention + [{'advance': 20}]
    report = evaluate(graph, scenarios={'timeline': events}, metrics=['prevalence', 'peak_infected'],
                      edge_fields={'probability': 'risk'}, edge_attributes={'risk': 0.04},
                      trials=10, seed=29, n_jobs=n_jobs)
    print(label, 'mean final fraction and peak count', report['scores'])
    print('Standard errors', report['cases'][0]['standard_error'])
    assert 0 <= report['scores']['prevalence'] <= 1
    assert 1 <= report['scores']['peak_infected'] <= len(graph)
