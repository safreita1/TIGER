"""Compare ranked, greedy and joint search with a budget of three links."""

import networkx as nx

from graph_tiger.evaluation import evaluate
from graph_tiger.optimization import optimize


graph = nx.Graph([(0, 1), (1, 2), (2, 3), (1, 4), (1, 5)])
for method in ['ranked', 'greedy', 'joint']:
    # Buy exactly three of the ten missing links. Only joint search tries all 120 triples.
    plan = optimize(graph, action='add_edge', budget=3,
                    objective='algebraic_connectivity', direction='maximize',
                    method=method, spend='exact', seed=29)
    report = evaluate(graph, plan, metrics=['algebraic_connectivity', 'average_inverse_distance'])
    print(method, 'links purchased', plan['spent'], 'scores', report['scores'])
    print('Added', [edge for action in plan['actions'] for edge in action['added']])
    expected = 2 if method == 'joint' else 1
    assert abs(report['scores']['algebraic_connectivity'] - expected) < 1e-10
