import networkx as nx

from graph_tiger.attacks import Attack, run_attack_method
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense, run_defense_method, rewire_edge_rnd_neighbor, rewire_edge_pref_rnd


def joined_cliques():
    graph = nx.disjoint_union(nx.complete_graph(4), nx.complete_graph(4))
    graph.add_edges_from([(0, 4), (0, 5), (2, 6)])
    return graph


def test_attack_ranks_after_rewiring():
    graph = joined_cliques()
    sim = Attack(graph, runs=1, steps=1, seed=29, attack='deg_line_edge',
                 defense='rewire_edge_preferential', k_d=1)
    target = sim.graph_.copy()
    assert sim.attacked == run_attack_method(target, 'deg_line_edge', 1)
    target.remove_edge(*sim.attacked[0])
    assert sim.run_single_sim() == [8, 8]
    assert nx.utils.graphs_equal(sim.graph_, target)
    assert nx.utils.graphs_equal(graph, joined_cliques())


def test_response_retires_surviving_edge():
    graph = joined_cliques()
    sim = Defense(graph, runs=1, steps=1, seed=29, attack='id_node', k_a=1,
                  defense='rewire_edge_preferential', k_d=1)
    assert sim.attacked == [0]
    assert sim.graph_.has_edge(*sim.protected['removed'][0])
    assert sim.run_single_sim() == [7, 7]
    assert sim.graph_.number_of_edges() == 10
    assert nx.utils.graphs_equal(graph, joined_cliques())


def test_response_never_restores_failed_node():
    graph = joined_cliques()
    sim = Defense(graph, runs=1, steps=1, seed=29, attack='id_node', k_a=1,
                  defense='add_edge_deg', k_d=1)
    assert sim.attacked == [0]
    assert sim.protected == run_defense_method(sim.graph_, 'add_edge_deg', 1)
    assert sim.run_single_sim() == [7, 7]
    assert 0 not in sim.graph_
    assert sim.sim_info[1]['failed'] == 1
    assert nx.utils.graphs_equal(graph, joined_cliques())


def test_response_excludes_failed_link():
    for method in ['add_edge_deg', 'add_edge_netgel', 'rewire_edge_random']:
        try:
            Defense(nx.complete_graph(5), runs=1, steps=1, seed=29,
                    attack='id_edge', k_a=1, defense=method, k_d=1)
        except ValueError as error:
            assert 'nonedge' in str(error)
        else:
            raise AssertionError(method)


def test_cascade_response_uses_surviving_graph():
    graph = joined_cliques()
    cascade = Cascading(graph, model='motter_lai', attack='id_node', k_a=1,
                        defense='add_edge_deg', k_d=1, runs=1, steps=1, seed=29)
    assert cascade.failed == {0}
    assert set(cascade.graph[0]) == set(graph[0])
    assert cascade.graph.has_edge(2, 4)


def test_random_node_labels():
    graph = nx.path_graph([1, '2', (3, 4)])
    for select in [run_attack_method, run_defense_method]:
        assert set(select(graph, 'rnd_node', k=3, seed=1)) == set(graph)


def test_random_rewire_choices():
    class Draws:
        def __init__(self, draws):
            self.draws = iter(draws)

        def choice(self, n, *args, **kwargs):
            size, index = next(self.draws)
            assert n == size
            return [index] if args else index

    graph = nx.path_graph(4)
    graph.add_node(4)
    rng = Draws([(4, 1), (2, 1), (7, 0)])
    assert rewire_edge_rnd_neighbor(graph, 1, rng)['removed'] == [(1, 2)]
    for endpoint in [0, 1]:
        rng = Draws([(6, 0), (2, endpoint), (3, 0)])
        result = rewire_edge_pref_rnd(nx.cycle_graph(6), 1, rng)
        assert result['added'][0][0] == endpoint


def main():
    test_attack_ranks_after_rewiring()
    test_response_retires_surviving_edge()
    test_response_never_restores_failed_node()
    test_response_excludes_failed_link()
    test_cascade_response_uses_surviving_graph()
    test_random_node_labels()
    test_random_rewire_choices()


if __name__ == '__main__':
    main()
