import networkx as nx

from graph_tiger.graphs import karate
from graph_tiger.defenses import run_defense_method, get_defense_methods, get_defense_category


def test_defense_strength():
    """
    check that valid nodes are returned
    :return:
    """
    graph = karate()

    methods = get_defense_methods()
    strength = list(range(1, 20))

    for method in methods:
        if get_defense_category(method) == 'node':
            for k in strength:
                nodes = run_defense_method(graph, method=method, k=k)

                # print(method, k, nodes)
                assert len(nodes) == k


def test_missing_links_follow_node_order():
    graph = nx.empty_graph([8, 1, 6, 3])
    result = run_defense_method(graph, 'add_edge_deg', k=3, excluded=[(1, 8)])
    assert result['added'] == [(8, 6), (8, 3), (1, 6)]
    assert graph.size() == 0


def test_eigenvector_addition_after_fragmentation():
    graph = nx.disjoint_union(nx.path_graph(6), nx.cycle_graph(4))
    result = run_defense_method(graph, 'add_edge_eig', k=2)
    assert {frozenset(edge) for edge in result['added']} == {frozenset((6, 8)), frozenset((7, 9))}


def test_eigenvector_addition_on_separate_paths():
    # A unique dominant path wins. Two equal paths share the leading space.
    unequal = nx.disjoint_union(nx.path_graph(12), nx.path_graph(13))
    equal = nx.disjoint_union(nx.path_graph(51), nx.path_graph(51))
    equal.add_node('isolated')
    assert run_defense_method(unequal, 'add_edge_eig', 1)['added'] == [(17, 19)]
    assert run_defense_method(equal, 'add_edge_eig', 1)['added'] == [(25, 76)]


def test_eigenvector_addition_on_long_path():
    graph = nx.path_graph(51)
    result = run_defense_method(graph, 'add_edge_eig', k=1)
    # The principal eigenvector of a path peaks in the middle. The two
    # neighbors of the middle form the highest-product missing link.
    assert result['added'] == [(24, 26)]


def test_method_selection():
    """
    check that valid nodes are returned
    :return:
    """

    ground_truth = {  # Top four nodes to protect on the karate graph.
        'ns_node': ([33, 0, 2, 32], [33, 2, 0, 32]),
        'pr_node': [33, 0, 32, 2],
        'eig_node': [33, 0, 2, 32],
        'id_node': [33, 0, 32, 2],
        'rd_node': [33, 0, 32, 1],
        'ib_node': [0, 33, 32, 2],
        'rb_node': [0, 33, 32, 2],
        'rnd_node': [14, 19, 3, 27]
    }

    graph = karate()

    k = 4
    methods = get_defense_methods()

    for method in methods:
        values = run_defense_method(graph, method=method, k=k, seed=1)

        # print(method, values)
        if get_defense_category(method) == 'node':
            if method == 'ns_node':
                assert (values == ground_truth[method][0] or values == ground_truth[method][1])
            else:
                assert (values == ground_truth[method])
        else:
            assert len(values['added']) == k

            graph_ = graph.copy()
            for idx, (u, v) in enumerate(values['added']):
                if 'removed' in values:
                    removed = values['removed'][idx]
                    assert graph_.has_edge(*removed)
                    graph_.remove_edge(*removed)

                assert u != v
                assert not graph_.has_edge(u, v)
                graph_.add_edge(u, v)


def main():
    test_defense_strength()
    test_missing_links_follow_node_order()
    test_eigenvector_addition_after_fragmentation()
    test_eigenvector_addition_on_separate_paths()
    test_eigenvector_addition_on_long_path()
    test_method_selection()


if __name__ == '__main__':
    main()
