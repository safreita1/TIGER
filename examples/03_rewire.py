"""Compare three ways to rewire a path while replacing two links."""

import networkx as nx

from graph_tiger.optimization import optimize


graph = nx.path_graph(8)
# A connected graph with these same degrees must still be a path.
for mode in ['replacement', 'fixed_endpoint', 'degree_preserving']:
    plan = optimize(graph, 'rewire_edge', 2, 'algebraic_connectivity', 'maximize',
                    mode=mode, connectivity='require', spend='exact', seed=29)
    # Replay whole actions. One degree-preserving swap uses both replacement units.
    edited = graph.copy()
    for change in plan['actions']:
        edited.remove_edges_from(change['removed'])
        edited.add_edges_from(change['added'])
    assert plan['spent'] == 2 and edited.size() == graph.size()
    if mode == 'degree_preserving':
        assert dict(edited.degree()) == dict(graph.degree())
        assert nx.is_isomorphic(graph, edited)
        assert abs(plan['after'] - plan['before']) < 1e-10
    print(mode, 'actions', len(plan['actions']), 'replacements', plan['spent'],
          'algebraic connectivity', plan['before'], 'to', plan['after'])
