import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

from graph_tiger.graphs import graph_loader
from graph_tiger.cascading import Cascading


def plot_results(graph, params, results, xlabel='Steps', line_label='', experiment=''):
    fig = plt.figure(figsize=(6.4, 4.8))

    title = '{}--step={},model={},r={},k_a={},attack={},k_d={},defense={}'.format(experiment, params['steps'], params['model'],
                                                                                 params['r'], params['k_a'], params['attack'],
                                                                                 params['k_d'], params['defense'])
    measure = 'network_efficiency' if params['model'] == 'crucitti' else params['robust_measure']
    fraction = measure == 'largest_connected_component'
    for strength, result in results.items():
        if fraction and graph:
            result = [r / len(graph) if r is not None else None for r in result]
        plt.plot(result, label='{} {}'.format(line_label, strength).strip())

    plt.xlabel(xlabel)
    plt.ylabel('Largest component fraction' if fraction else measure)
    if fraction:
        plt.ylim(0, 1)

    save_dir = os.getcwd() + '/plots/' + experiment + '/'
    os.makedirs(save_dir, exist_ok=True)

    plt.legend()
    plt.title('{} · {}'.format(params['model'].replace('_', ' ').title(), experiment.replace('_', ' ')))
    fig.tight_layout()
    plt.savefig(save_dir + title + '.pdf')
    plt.show()

    plt.close(fig)


def experiment_redundancy(graph):
    params = {
        'model': 'motter_lai',
        'runs': 10,
        'steps': 100,
        'seed': 1,

        'r': 0.2,
        'c': int(0.1 * len(graph)),

        'k_a': 5,
        'attack': 'id_node',
        'attack_approx': None,  # int(0.1 * len(graph)),

        'k_d': 0,
        'defense': None,

        'robust_measure': 'largest_connected_component',

        'plot_transition': False,
        'gif_animation': False,

        'edge_style': None,
        'node_style': 'spectral',
        'fa_iter': 2000,

    }

    results = defaultdict(list)
    redundancy = np.arange(0, 0.5, .1)

    for idx, r in enumerate(redundancy):
        params['r'] = r

        if idx == 2:
            params['plot_transition'] = True
            params['gif_animation'] = False
            params['gif_snaps'] = False
        else:
            params['plot_transition'] = False
            params['gif_animation'] = False
            params['gif_snaps'] = False

        cf = Cascading(graph, **params)
        results[r] = cf.run_simulation()

    plot_results(graph, params, results, xlabel='Steps', line_label='Redundancy', experiment='redundancy')


def experiment_attack(graph):
    params = {
        'model': 'motter_lai',
        'runs': 10,
        'steps': 100,
        'seed': 1,

        'r': 0.4,
        'c': int(0.1 * len(graph)),

        'k_a': 5,
        'attack': 'rnd_node',
        'attack_approx': None,  # int(0.1 * len(graph)),

        'k_d': 0,
        'defense': None,

        'robust_measure': 'largest_connected_component',

        'plot_transition': False,
        'gif_animation': False,

        'edge_style': None,
        'node_style': 'spectral',
        'fa_iter': 2000,

    }

    # rnd_node attack
    results = defaultdict(list)

    attack_strength = np.arange(2, 11, 2)

    for idx, k_a in enumerate(attack_strength):
        params['k_a'] = k_a

        if idx == 2:
            params['plot_transition'] = False
            params['gif_animation'] = False
        else:
            params['plot_transition'] = False
            params['gif_animation'] = False

        cf = Cascading(graph, **params)
        results[k_a] = cf.run_simulation()

    plot_results(graph, params, results, xlabel='Steps', line_label='k_a', experiment='rnd_node_attack')

    # targeted attack
    params['attack'] = 'id_node'

    results = defaultdict(list)
    for idx, k_a in enumerate(attack_strength):
        params['k_a'] = k_a

        if idx == 2:
            params['plot_transition'] = False
            params['gif_animation'] = False
        else:
            params['plot_transition'] = False
            params['gif_animation'] = False

        cf = Cascading(graph, **params)
        results[k_a] = cf.run_simulation()

    plot_results(graph, params, results, xlabel='Steps', line_label='k_a', experiment='id_node_attack')


def experiment_defense(graph):
    params = {
        'model': 'motter_lai',
        'runs': 10,
        'steps': 100,
        'seed': 1,

        'r': 0.2,
        'c': int(0.1 * len(graph)),

        'k_a': 5,
        'attack': 'id_node',
        'attack_approx': None,  # int(0.1 * len(graph)),

        'k_d': 0,
        'defense': 'add_edge_preferential',

        'robust_measure': 'largest_connected_component',

        'plot_transition': False,
        'gif_animation': False,

        'edge_style': None,
        'node_style': 'spectral',
        'fa_iter': 2000,

    }

    # edge defense
    results = defaultdict(list)
    defense_strength = np.arange(10, 51, 10)

    for idx, k_d in enumerate(defense_strength):
        params['k_d'] = k_d

        if idx == 2:
            params['plot_transition'] = False
            params['gif_animation'] = False
        else:
            params['plot_transition'] = False
            params['gif_animation'] = False

        cf = Cascading(graph, **params)
        results[k_d] = cf.run_simulation()

    plot_results(graph, params, results, xlabel='Steps', line_label='k_d', experiment='add_edge_pref')

    # node defense
    params['defense'] = 'pr_node'
    defense_strength = np.arange(1, 10, 2)

    results = defaultdict(list)

    for idx, k_d in enumerate(defense_strength):
        params['k_d'] = k_d

        if idx == 2:
            params['plot_transition'] = False
            params['gif_animation'] = False
        else:
            params['plot_transition'] = False
            params['gif_animation'] = False

        cf = Cascading(graph, **params)
        results[k_d] = cf.run_simulation()

    plot_results(graph, params, results, xlabel='Steps', line_label='k_d', experiment='add_node_pr')


def main():
    graph = graph_loader('electrical')

    experiment_redundancy(graph)
    # experiment_attack(graph)
    # experiment_defense(graph)


if __name__ == '__main__':
    main()
