import os
import matplotlib.pyplot as plt
from collections import defaultdict

from graph_tiger.graphs import graph_loader
from graph_tiger.defenses import Defense


def plot_results(graph, steps, results, title):
    fig = plt.figure(figsize=(6.4, 4.8))

    for method, result in results.items():
        result = [r / len(graph) if r is not None and graph else None for r in result]
        plt.plot(range(steps + 1), result, label=method)

    plt.ylim(0, 1)
    plt.ylabel('Largest component fraction')
    plt.xlabel('Steps')
    plt.title(title.replace('_', ' '), fontsize=11, wrap=True)
    plt.legend()

    save_dir = os.getcwd() + '/plots/'
    os.makedirs(save_dir, exist_ok=True)

    fig.tight_layout()
    plt.savefig(save_dir + title.replace(':', '--') + '.pdf')
    plt.show()
    plt.close(fig)


def main():
    graph = graph_loader(graph_type='ky2', seed=1)

    params = {
        'runs': 10,
        'steps': 30,
        'seed': 1,

        'k_a': 30,
        'attack': 'rb_node',
        'attack_approx': int(0.1*len(graph)),

        'defense': 'rewire_edge_preferential',

        'plot_transition': False,
        'gif_animation': False,

        'edge_style': None,
        'node_style': None,
        'fa_iter': 20
    }

    params['k_d'] = params['steps']
    edge_defenses = ['rewire_edge_random', 'rewire_edge_random_neighbor', 'rewire_edge_preferential_random', 'add_edge_random', 'add_edge_preferential']

    print("Running edge defenses")
    results = defaultdict(str)
    for defense in edge_defenses:
        params['defense'] = defense

        a = Defense(graph, **params)
        results[defense] = a.run_simulation()
    plot_results(graph, params['steps'], results, title='water:edge_defense_runs={},attack={},'.format(params['runs'], params['attack']))


if __name__ == '__main__':
    main()
