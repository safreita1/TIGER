"""Compare the same prepared graph and seeds across CPU worker counts."""
import csv
from importlib.metadata import version
import json
import platform
from time import perf_counter
import matplotlib.pyplot as plt
from graph_tiger.diffusion import Diffusion
from graph_tiger.graphs import graph_loader
from graph_tiger.simulations import Simulation

options = dict(n=150, m=2, seed=7)
settings = dict(model='SIS', d=.2, c=.1, runs=12, steps=30, seed=17)
graph = graph_loader('BA', **options)
snapshot = Simulation.prepare_graph(graph)
rates = [.05, .1, .2]
with open('settings.json', 'w') as stream:
    json.dump(dict(graph='BA', options=options, settings=settings, rates=rates,
                   python=platform.python_version(), tiger=version('graph-tiger')), stream, indent=2)
with open('sweep.csv', 'w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['probability', 'workers', 'seconds', 'mean_final_infected'])
    for rate in rates:
        for workers in [1, 2]:
            sim = Diffusion(snapshot, b=rate, **settings)
            start = perf_counter()
            curve = sim.run_simulation(n_jobs=workers)
            writer.writerow([rate, workers, perf_counter() - start, curve[-1]])
            if workers == 1:
                reference = curve
            else:
                assert list(curve) == list(reference)
        print(rate, curve[-1])
        plt.plot(curve, label=f'b = {rate}')
plt.xlabel('Round')
plt.ylabel('Mean infected count')
plt.legend()
plt.savefig('sweep.png')
