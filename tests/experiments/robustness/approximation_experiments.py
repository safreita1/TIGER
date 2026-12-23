import os
import numpy as np
import matplotlib.pyplot as plt

from graph_tiger.graphs import graph_loader
from graph_tiger.measures import run_measure


def plot_results(x_data, results, result_type, measures, n, start, step):
    num_measures = len(measures) // 2
    expected = [m + '_approx' for m in measures[:num_measures]]
    if not expected or list(measures[num_measures:]) != expected:
        raise ValueError('pair each exact measure with its approximation in the same order')
    fig, axes = plt.subplots(ncols=num_measures, figsize=(num_measures * 6 - 1, 5), squeeze=False)

    for index, ax in enumerate(axes[0]):
        metric_name = measures[index]
        error = np.abs(results[:, num_measures + index] - results[:, index])
        ax.plot(x_data, error, marker='o')
        ax.set_title(metric_name.replace('_', ' ').capitalize())
        ax.set_xlabel('k')
        ax.set_ylabel('Absolute difference of means')
        if metric_name == 'number_spanning_trees':
            ax.set_yscale('symlog', linthresh=1)
    fig.tight_layout()

    save_dir = os.getcwd() + '/plots/'
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(save_dir + 'approximation_{}_n={},start={},step={}.pdf'.format(result_type, n, start, step))
    plt.show()
    plt.close(fig)


def run(graph, measures, k, seed=None):
    result = []

    for measure in measures:
        if '_approx' in measure:
            measure = measure.replace('_approx', '')
            r = run_measure(graph=graph, measure=measure, k=k, raw=True, seed=seed)
        else:
            r = run_measure(graph=graph, measure=measure, raw=True)

        result.append(r)

    return result


def run_analysis(n, runs, k_start, k_step, measures):
    from tqdm import tqdm

    graphs = [graph_loader(graph_type='CSF', n=n, seed=s) for s in range(runs)]

    approx_results = []
    k_values = list(range(k_start, n, k_step)) + [np.inf]
    for k in tqdm(k_values):
        results = []
        for i in range(runs):
            r = run(graphs[i], measures, k=k, seed=i)
            results.append(r)

        k_avg = np.mean(results, axis=0)
        approx_results.append(k_avg)

    return np.stack(approx_results)


def main():
    measures_graph = [
        'average_vertex_betweenness',
        'average_edge_betweenness',
        'average_vertex_betweenness_approx',
        'average_edge_betweenness_approx'
    ]

    n = 300
    start = 5
    step = 10

    graph_results = run_analysis(n=n, runs=30, k_start=start, k_step=step, measures=measures_graph)

    x_data = list(range(start, n, step)) + [n]
    plot_results(x_data, graph_results, "graph", measures_graph, n, start, step)


if __name__ == '__main__':
    main()