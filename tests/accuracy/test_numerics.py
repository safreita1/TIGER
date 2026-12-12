import networkx as nx
import numpy as np

from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize


def test_signed_replacement_scores():
    graphs = [nx.path_graph(5), nx.cycle_graph(6), nx.barabasi_albert_graph(9, 2, seed=23)]
    objectives = [('effective_resistance', 'minimize'), ('number_spanning_trees', 'maximize')]
    for graph in graphs:
        for metric, direction in objectives:
            for mode in ['replacement', 'fixed_endpoint', 'degree_preserving']:
                options = dict(mode=mode, connectivity='require', spend='exact', seed=29)
                cost = 2 if mode == 'degree_preserving' else 1
                direct = optimize(graph, 'rewire_edge', cost, metric, direction, **options)
                updated = optimize(graph, 'rewire_edge', cost, metric, direction,
                                   numerics={'update': 'low_rank'}, **options)
                assert direct['spent'] == updated['spent']
                assert np.isclose(direct['after'], updated['after'], atol=1e-10, rtol=1e-10)
                assert updated['metadata']['updates'] or updated['metadata']['fallbacks']


def test_verified_spectral_shortlists():
    graph = nx.barabasi_albert_graph(12, 2, seed=19)
    for metric in ['spectral_radius', 'spectral_gap', 'natural_connectivity', 'algebraic_connectivity']:
        for action, direction in [('remove_edge', 'minimize'), ('add_edge', 'maximize')]:
            numerics = {'screen': {'method': 'first_order', 'keep': 5}}
            plan = optimize(graph, action, 1, metric, direction, numerics=numerics, seed=29)
            score = evaluate(graph, plan, metrics=metric)['scores'][metric]
            assert np.isclose(score, plan['after'], atol=1e-10, rtol=1e-10)
            assert plan['metadata']['evaluations'] == 5
            assert not plan['metadata']['optimal']


def main():
    test_signed_replacement_scores()
    test_verified_spectral_shortlists()


if __name__ == '__main__':
    main()
