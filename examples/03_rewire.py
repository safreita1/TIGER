"""Compare legal rewires with equal replacement budgets."""

import networkx as nx

from graph_tiger.optimization import optimize


graph = nx.path_graph(8)
for mode in ['replacement', 'fixed_endpoint', 'degree_preserving']:
    plan = optimize(graph, 'rewire_edge', 2, 'algebraic_connectivity', 'maximize',
                    mode=mode, connectivity='require', spend='exact', seed=29)
    edited = graph.copy()
    for change in plan['actions']:
        edited.remove_edges_from(change['removed'])
        edited.add_edges_from(change['added'])
    assert plan['spent'] == 2 and edited.size() == graph.size()
    if mode == 'degree_preserving':
        assert dict(edited.degree()) == dict(graph.degree())
    print(mode, len(plan['actions']), plan['spent'], plan['after'])
