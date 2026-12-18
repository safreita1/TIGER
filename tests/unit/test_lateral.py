import networkx as nx
import numpy as np
import pytest

from graph_tiger.graphs import graph_loader
from graph_tiger.lateral import LateralMovement, hygiene_levels, place_credentials


def office():
    """A user and an administrator share a laptop. Only the administrator can open the controller."""

    graph = nx.DiGraph([('laptop', 'files'), ('laptop', 'dc'), ('files', 'dc'), ('desk', 'laptop')])
    credentials = {
        'user': {'stored': {'desk', 'laptop'}, 'opens': {'desk', 'laptop', 'files'}},
        'admin': {'stored': {'files', 'dc'}, 'opens': {'files', 'dc'}}
    }
    return graph, credentials


def test_attacker_needs_a_connection_and_a_login(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph, credentials = office()
    options = dict(credentials=credentials, targets={'dc'}, source='desk', runs=1, steps=4, steal=1)
    attack = LateralMovement(graph, **options)
    assert attack.run_single_sim() == [0, 0, 0, 1, 1]
    assert attack.sim_info[4]['compromised'] == ('desk', 'laptop', 'files', 'dc')
    assert [attack.sim_info[step]['outcome'] for step in range(5)] == ['active'] * 3 + ['reached'] * 2
    assert attack.sim_info[0]['status'] == [0, 0, 1, 2]

    # The laptop connects to the controller, but the user's login cannot open it.
    credentials['admin']['stored'] = {'dc'}
    attack = LateralMovement(graph, **options)
    assert attack.run_single_sim() == [0] * 5
    assert attack.sim_info[4]['outcome'] == 'stuck' and len(attack.compromised) == 3

    # A login that opens the controller is no use without a connection to it.
    credentials['user']['opens'].add('dc')
    graph.remove_edges_from([('laptop', 'dc'), ('files', 'dc')])
    assert LateralMovement(graph, **options).run_single_sim() == [0] * 5


def test_attacker_goes_straight_to_a_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = nx.star_graph(20).to_directed()
    credentials = {'admin': {'stored': {0}, 'opens': set(graph)}}
    for method in LateralMovement.methods:
        attack = LateralMovement(graph, method=method, credentials=credentials, source=0, targets=[7],
                                 runs=5, steps=1, steal=1)
        assert attack.run_simulation() == [0, 1]


def test_stealing_and_detection_probabilities(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = nx.path_graph(4, create_using=nx.DiGraph)
    credentials = {'admin': {'stored': {0}, 'opens': set(graph)}}
    options = dict(credentials=credentials, source=0, targets={3}, runs=4000, steps=3, seed=17)
    for steal, detection in [(1, 0), (0, 0), (1, 1), (.5, 0), (1, .2), (.5, .2)]:
        curve = LateralMovement(graph, steal=steal, detection=detection, **options).run_simulation()
        assert curve[:3] == [0, 0, 0]
        assert np.isclose(curve[3], steal * (1 - detection) ** 3, atol=.03)


def test_choice_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = nx.DiGraph([(0, 1), (0, 2), (3, 2), (4, 2), (5, 2)])
    graph.add_node('dc')
    credentials = {'user': {'stored': {0}, 'opens': {0, 1, 2}}}
    rank = nx.pagerank(graph)
    for method, chance in [('rnd_node', .5), ('id_node', .8), ('pr_node', rank[2] / (rank[1] + rank[2]))]:
        attack = LateralMovement(graph, method=method, credentials=credentials, source=0, targets={'dc'},
                                 runs=1, steps=1, steal=1, seed=17)
        first = []
        for _ in range(4000):
            attack.run_single_sim()
            first.append(attack.compromised[1] == 2)
            attack.reset_simulation()
        assert np.isclose(np.mean(first), chance, atol=.03)


def test_graph_direction():
    graph = nx.DiGraph([(0, 1), (2, 1)])
    symmetric = graph.to_undirected()
    # A two-way connection still requires access at the destination.
    access = {'a': {'stored': [1], 'opens': [0]}}
    options = dict(source=1, targets=[0], credentials=access, steal=1, steps=1, runs=1)
    assert LateralMovement(graph, **options).run_single_sim() == [0, 0]
    assert LateralMovement(symmetric, **options).run_single_sim() == [0, 1]
    access['a']['opens'] = []
    assert LateralMovement(symmetric, **options).run_single_sim() == [0, 0]

    # Only the directed graph identifies node 1 as a server.
    never = dict(hygiene_levels['medium'], server_logons=0)
    always = dict(never, server_logons=1)
    assert place_credentials(symmetric, never, seed=7) == place_credentials(symmetric, always, seed=7)
    assert place_credentials(graph, never, seed=7) != place_credentials(graph, always, seed=7)


def test_place_credentials():
    graph = graph_loader('ENT', n=1000, seed=17)
    held = []
    for hygiene in ['low', 'medium', 'high']:
        credentials = place_credentials(graph, hygiene, targets={0}, seed=17)
        assert credentials == place_credentials(graph, hygiene_levels[hygiene], targets={0}, seed=17)
        assert credentials != place_credentials(graph, hygiene, targets={0}, seed=18)
        for account, places in credentials.items():
            assert places['stored'] <= places['opens'] <= set(graph)
            assert account[0] == 'admin' or 0 not in places['opens']
        assert credentials['admin', 0]['opens'] == set(graph)
        assert len(credentials['admin', 0]['stored']) == 1 + round(hygiene_levels[hygiene]['admin_logons'] * 999)
        workstations = [v for v in graph if v and graph.in_degree(v) <= graph.out_degree(v)]
        assert [account[1] for account in credentials if account[0] == 'user'] == workstations
        assert all(v in credentials['user', v]['stored'] for v in workstations)
        held.append(sum(len(places['stored']) for places in credentials.values()))
    assert held == sorted(held, reverse=True)


def test_hygiene_changes_the_risk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = graph_loader('ENT', n=500, seed=17)
    chances = [LateralMovement(graph, hygiene=hygiene, runs=200, seed=17).run_simulation()[-1]
               for hygiene in ['low', 'medium', 'high']]
    assert chances[0] > chances[1] > chances[2]


def test_labels_repeatability_and_workers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    numbered = graph_loader('ENT', n=120, seed=3)
    names = {v: v if v % 2 else 'computer {}'.format(v) for v in numbered}
    graph = nx.relabel_nodes(numbered, names)
    edges = list(graph.edges)
    for hygiene in ['low', 'high']:
        options = dict(hygiene=hygiene, runs=12, steps=20, detection=.05, seed=5)
        attack, other = LateralMovement(graph, **options), LateralMovement(numbered, **options)
        assert attack.targets == {names[v] for v in other.targets}
        curve = attack.run_simulation()
        assert curve == other.run_simulation()
        assert curve == LateralMovement(graph, **options).run_simulation(n_jobs=2)
        assert len(curve) == 21 and curve == sorted(curve) and 0 <= curve[-1] <= 1
    assert list(graph.edges) == edges

    # Generators without directions give a network of workstations.
    assert len(LateralMovement(graph_loader('BA', n=40, seed=3), runs=3, steps=5).run_simulation()) == 6


def test_invalid_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph, credentials = office()
    for options in [dict(method='ns_node'), dict(hygiene='poor'), dict(steal=-.1), dict(steal=1.1),
                    dict(detection=float('nan')), dict(detection=True), dict(source='printer'), dict(targets=[]),
                    dict(targets={'printer'}), dict(normalized=True), dict(edge_fields={'strength': 'weight'}),
                    dict(credentials={'user': {'stored': {'printer'}, 'opens': set()}}), dict(credentials={})]:
        with pytest.raises(ValueError):
            LateralMovement(graph, **options)
    with pytest.raises(TypeError, match='budget'):
        LateralMovement(graph, budget=3)
    for graph in [nx.DiGraph(), nx.MultiDiGraph([(0, 1)]), nx.empty_graph(1)]:
        with pytest.raises(ValueError):
            LateralMovement(graph)


def test_reusable_inputs_and_prepared_graph(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = nx.path_graph(3, create_using=nx.DiGraph)
    prepared = LateralMovement.prepare_graph(graph)
    graph.clear()
    account = {'stored': iter([0]), 'opens': iter([1, 2])}
    sim = LateralMovement(prepared, source=0, targets=iter([2]), credentials={'a': account},
                          steal=1, runs=4, steps=3)
    assert sim.run_simulation() == sim.run_simulation(n_jobs=2) == [0, 0, 1, 1]
    assert sim.run_single_sim() == [0, 0, 1, 1]
    assert list(prepared.graph.edges()) == [(0, 1), (1, 2)]


def test_terminal_states_and_time_zero(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = nx.path_graph(3)
    for source, steal, detection, outcome in [(0, 1, 0, 'reached'), (1, 0, 0, 'stuck'), (1, 1, 1, 'caught')]:
        sim = LateralMovement(graph, steps=0, targets={0}, source=source, steal=steal, detection=detection,
                              credentials={'a': {'stored': {source}, 'opens': set(graph)}})
        assert sim.run_single_sim() == [int(source == 0)]
        sim.run_step()
        assert sim.outcome == outcome
        state = sim.random.getstate()
        sim.run_step()
        assert sim.outcome == outcome and sim.compromised == [source]
        assert state == sim.random.getstate()


def test_zero_rates_and_input_validation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = nx.path_graph(4)
    zero = dict.fromkeys(hygiene_levels['medium'], 0)
    accounts = place_credentials(graph, zero, targets=[3], seed=3)
    assert accounts['admin', 0]['stored'] == {3}
    assert all(not info['stored'] for key, info in accounts.items() if key[0] == 'support')
    for hygiene in [{}, 'unknown', dict(zero, other=.3), dict(zero, server_logons=True),
                    dict(zero, admin_logons=-1), dict(zero, support_logons=np.nan)]:
        with pytest.raises(ValueError):
            place_credentials(graph, hygiene)
    for targets in [[5], None, '123']:
        with pytest.raises(ValueError):
            place_credentials(graph, targets=targets)
    for invalid in [nx.Graph([(0, 0)]), nx.MultiGraph(graph)]:
        with pytest.raises(ValueError):
            place_credentials(invalid)
        with pytest.raises(ValueError):
            LateralMovement(invalid)
    for options in [dict(targets=iter([])), dict(credentials=[]), dict(credentials={'a': {}}),
                    dict(credentials={'a': {'stored': None, 'opens': [1]}}), dict(raw=True),
                    dict(edge_attributes={}), dict(measure_options={'diameter': {}})]:
        with pytest.raises(ValueError):
            LateralMovement(graph, **options)


def test_lateral_plots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph, credentials = office()
    attack = LateralMovement(graph, credentials=credentials, targets={'dc'}, source='desk', runs=2, steps=4,
                             steal=1, plot_transition=True)
    attack.plot_results(attack.run_simulation())
    assert len(list(tmp_path.glob('plots/**/*.pdf'))) == 5
    assert len(list(tmp_path.glob('plots/**/*results.pdf'))) == 1
