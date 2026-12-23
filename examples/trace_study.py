"""Compare trace estimates with the full effective resistance of three networks."""

from time import perf_counter

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

import graph_tiger as tiger


def compare(graph, exact, method, budget):
    options = dict(approximation=method)
    if method == 'spectral':
        options['k'] = budget
    else:
        options['probes'] = budget
        if method == 'deflation':
            options['k'] = 5

    errors = []
    start = perf_counter()
    for seed in range(24):
        score = tiger.measure(graph, 'effective_resistance', seed=seed, **options)
        errors.append(100 * abs(score - exact) / exact)
    elapsed = (perf_counter() - start) * 1000 / len(errors)
    print(method, budget, round(np.mean(errors), 2), '% error,', round(elapsed, 2), 'ms per call')
    return np.mean(errors)


def main():
    graphs = {'Path': nx.path_graph(48), 'Ring': nx.cycle_graph(48),
              'Grid': nx.grid_2d_graph(6, 8)}
    methods = ['spectral', 'hutchinson', 'deflation', 'hutch++']
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True, constrained_layout=True)
    for ax, (name, graph) in zip(axes, graphs.items()):
        print(name)
        exact = tiger.measure(graph, 'effective_resistance')
        if name in ('Path', 'Ring'):
            assert np.isclose(exact, (48 ** 3 - 48) / (6 if name == 'Path' else 12))
        for budget, offset, color in [(12, -.19, '#146878'), (36, .19, '#c96028')]:
            errors = [compare(graph, exact, method, budget) for method in methods]
            ax.bar(np.arange(4) + offset, errors, width=.38, color=color, label=str(budget))
        ax.set_title(name)
        ax.set_xticks(range(4))
        ax.set_xticklabels(['Spectral', 'Hutchinson', 'Deflation', 'Hutch++'], rotation=30, ha='right')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    axes[0].set_ylabel('Mean absolute relative error (%)')
    axes[-1].legend(title='Modes or probes', frameon=False)
    fig.savefig('trace-errors.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
