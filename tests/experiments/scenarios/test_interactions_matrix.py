import networkx as nx
import numpy as np

from graph_tiger.attacks import Attack, get_attack_methods, get_attack_category, run_attack_method
from graph_tiger.defenses import Defense, get_defense_methods, get_defense_category, run_defense_method
from tests.fixtures.graphs import joined_cliques


def topology(graph):
    return set(graph), {frozenset(edge) for edge in graph.edges}


def largest(graph):
    return max((len(c) for c in nx.connected_components(graph)), default=0)


def check(kind, graph, attack, defense, seed):
    initial = topology(graph)
    options = dict(runs=1, steps=1, attack=attack, defense=defense, k_d=1, seed=seed,
                   robust_measure='largest_connected_component')
    # Independently reconstruct the input to the connected-only spectral policies.
    limit = np.iinfo(np.int32).max
    rng = np.random.RandomState(np.random.RandomState(seed).randint(limit))
    attack_seed, defense_seed = rng.randint(limit, size=2)
    surviving = graph.copy()
    if kind == Defense:
        options['k_a'] = 1
        if defense == 'add_edge_netgel':
            selection = run_attack_method(graph, attack, 1, seed=int(attack_seed))
            if get_attack_category(attack) == 'node':
                surviving.remove_nodes_from(selection)
            else:
                surviving.remove_edges_from(selection)
    elif attack == 'netmelt_edge' and get_defense_category(defense) == 'edge':
        edits = run_defense_method(graph, defense, 1, seed=int(defense_seed))
        surviving.remove_edges_from(edits.get('removed', []))
        surviving.add_edges_from(edits['added'])

    if not nx.is_connected(surviving):
        try:
            kind(graph, **options)
        except ValueError as error:
            assert 'require a connected graph' in str(error)
            assert topology(graph) == initial
            print('verified disconnected input error')
            return
        raise AssertionError('Spectral policy accepted a disconnected graph')
    sim = kind(graph, **options)
    assert len(sim.attacked) == 1
    target = graph.copy()
    element = sim.attacked[0]
    node_attack = get_attack_category(attack) == 'node'
    node_defense = get_defense_category(defense) == 'node'
    protected = set(sim.protected) if node_defense else set()
    changes = sim.edge_changes if kind == Attack else sim.protected

    def defend():
        if node_defense:
            assert len(protected) == 1 and protected <= set(graph)
            return
        assert len(changes['added']) == 1
        assert len(changes.get('removed', [])) == int(defense.startswith('rewire'))
        u, v = changes['added'][0]
        assert u in target and v in target and u != v and not target.has_edge(u, v)
        if kind == Defense and not node_attack:
            assert {u, v} != set(element)
        for edge in changes.get('removed', []):
            target.remove_edge(*edge)
        target.add_edge(u, v)

    def disrupt():
        if not node_attack:
            target.remove_edge(*element)
        elif element not in protected:
            target.remove_node(element)

    if kind == Attack:
        defend()
        if attack in ('id_node', 'id_edge', 'deg_line_edge'):
            assert sim.attacked == run_attack_method(target, attack, 1)
    else:
        disrupt()
    assert topology(sim.graph_) == topology(target)
    before = largest(target)
    if kind == Attack:
        disrupt()
    else:
        defend()
    assert sim.run_single_sim() == [before, largest(target)]
    assert topology(sim.graph_) == topology(target)
    assert topology(graph) == initial


def test_policy_interactions():
    karate = nx.karate_club_graph()
    for _, _, data in karate.edges(data=True):
        data.clear()

    attacks = list(get_attack_methods())
    defenses = list(get_defense_methods())
    assert len(attacks) == len(defenses) == 18
    count = 0
    for graph in [joined_cliques(), karate]:
        for attack in attacks:
            for defense in defenses:
                for kind in [Attack, Defense]:
                    print(len(graph), attack, defense, kind.__name__)
                    check(kind, graph.copy(), attack, defense, 29)
                    count += 1
    assert count == 1296


def main():
    test_policy_interactions()


if __name__ == '__main__':
    main()
