"""Recreate the eight TIGER case studies. Keep the two CSV inputs beside this file."""

import argparse
import csv
from hashlib import sha256
from itertools import combinations
from importlib.metadata import version
import json
from math import cos, isfinite, radians
from pathlib import Path
import os
import platform
from random import Random
from statistics import mean
from time import perf_counter

import matplotlib.pyplot as plt
import networkx as nx

from graph_tiger import graphs
from graph_tiger.attacks import run_attack_method
from graph_tiger.cascading import Cascading
from graph_tiger.diffusion import Diffusion
from graph_tiger.evaluation import evaluate
from graph_tiger.graphs import graph_loader
from graph_tiger.influence import Influence
from graph_tiger.optimization import optimize
from graph_tiger.service import pair_service


data = Path(__file__).resolve().parent


def road_network():
    graph = nx.Graph()
    closed = set()
    with (data / 'seattle.csv').open() as stream:
        for row in csv.DictReader(stream):
            graph.add_edge(row['u'], row['v'], km=float(row['km']))
            for key in ['u', 'v']:
                site = row[key]
                graph.nodes[site]['pos'] = float(row[key + '_lon']), float(row[key + '_lat'])
                if int(row[key + '_exposed']):
                    closed.add(site)
    assert (len(graph), graph.size(), len(closed)) == (2016, 3163, 11)
    return graph, closed


def draw_roads(output):
    graph, closed = road_network()
    positions = nx.get_node_attributes(graph, 'pos')
    graph.remove_nodes_from(closed)
    largest = max(nx.connected_components(graph), key=len)
    fig, ax = plt.subplots(figsize=(5.6, 6.2), constrained_layout=True)
    nx.draw_networkx_edges(graph, positions, width=.6, edge_color='#8b9fa5', ax=ax)
    for sites, symbol, color, label in [
            (set(graph) - largest, 'o', '#00685b', 'Outside largest component'),
            (closed, 'X', '#bf421e', 'Closed junctions')]:
        x, y = zip(*(positions[v] for v in sorted(sites)))
        ax.scatter(x, y, s=44 if symbol == 'X' else 12, marker=symbol, color=color, label=label, zorder=3)
    ax.set_aspect(1 / cos(radians(47.64)))
    ax.set_axis_off()
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.1), frameon=False)
    fig.text(.5, .01, '© OpenStreetMap contributors  ·  City of Seattle', ha='center', fontsize=9)
    fig.savefig(output / 'junctions.svg', metadata={'Date': None})
    plt.close(fig)


def roads(full):
    graph, closed = road_network()
    rng = Random(42)
    cases = [('Flood', closed), ('High degree', run_attack_method(graph, 'id_node', k=11))]
    for _ in range(10 if full else 1):
        cases.append(('Random', rng.sample(list(graph), 11)))
    for label, sites in cases:
        current = graph.copy()
        current.remove_nodes_from(sites)
        result = pair_service(graph, current, edge_fields={'distance': 'km'})
        yield label, 100 * (1 - result['detour_fraction']), {
            'connected_pct': 100 * result['reachable_pair_retention'],
            'efficiency_pct': 100 * result['retained_efficiency']}
        if label == 'Flood':
            assert max(map(len, nx.connected_components(current))) == 1901


def water(full):
    graph = graph_loader('ky2')
    # Train on one fixed order, then redraw the approximate attack independently.
    def attack(seed):
        return run_attack_method(graph, 'ib_node', k=8, approx=40, seed=seed)

    primary = attack(12)
    neighbors = list(graph[primary[0]])
    choices = [(u, v) for u in neighbors for v in neighbors if u < v and not graph.has_edge(u, v)]
    scenario = {'remove_nodes': primary}
    protect = optimize(graph, 'protect_node', 1, 'reachable_pair_retention', 'maximize',
                       scenarios=scenario, candidates=primary, seed=12)
    bypass = optimize(graph, 'add_edge', 1, 'reachable_pair_retention', 'maximize',
                      scenarios=scenario, candidates=choices, spend='exact', seed=12)
    assert protect['spent'] == bypass['spent'] == 1
    for seed in range(31, 51 if full else 34):
        case = {'remove_nodes': attack(seed)}
        for name, plan in [('No action', None), ('Protect', protect), ('Bypass', bypass)]:
            result = evaluate(graph, plan, metrics='reachable_pair_retention',
                              scenarios=case)
            yield name, 100 * result['scores']['reachable_pair_retention'], {'attack_seed': seed}


def power(full):
    grid = graph_loader('electrical')
    # A single location and identical horizon make the margins comparable.
    for reserve in [.2, .5, 1.0]:
        for beta in ([0, 1, 2] if full else [0]):
            model = Cascading(grid, model='local_load_sharing', runs=1, steps=60,
                              initial_failures=[2553], r=reserve, beta=beta, seed=7)
            model.run_single_sim()
            yield 'Reserve {:.0%}'.format(reserve), len(model.failed), {
                'beta': beta, 'lost_load': model.lost_load}


def internet(full):
    graph = graph_loader('oregon_1')
    # Test connectivity after identical losses on the original and randomized graphs.
    targets = run_attack_method(graph, 'id_node', k=5)
    for seed in range(10 if full else 2):
        alternative = graph_loader('SWAP', graph=graph, swaps=500, seed=seed, max_tries=10000)
        assert dict(graph.degree()) == dict(alternative.degree())
        for label, network in [('Original', graph), ('Random swaps', alternative)]:
            report = evaluate(network, scenarios={'remove_nodes': targets}, metrics='reference_pair_fraction')
            yield label, 100 * report['scores']['reference_pair_fraction'], {'swap_seed': seed}


def social(full):
    graph = graph_loader('ca_grqc', largest_component=True)
    graph.remove_edges_from(list(nx.selfloop_edges(graph)))
    ranked = run_attack_method(graph, 'id_node', k=5)
    for seed in range(20 if full else 2):
        for label, seeds in [('High degree', ranked), ('Random', Random(seed).sample(list(graph), 5))]:
            model = Influence(graph, model='independent_cascade', probability=.08, seeds=seeds,
                              steps=12, runs=1, seed=seed)
            curve = model.run_single_sim()
            yield label, curve[-1], {'seed': seed, 'round_1': curve[1]}


def households(full):
    with (data / 'contacts.csv').open() as stream:
        graph = nx.Graph(list(csv.reader(stream))[1:])
    assert (len(graph), graph.size()) == (340, 542)
    for seed in range(40 if full else 3):
        for label, method in [('No vaccination', None), ('High degree', 'id_node'), ('Random', 'rnd_node')]:
            options = dict(diffusion='min', k=15, method=method) if method else {}
            model = Diffusion(graph, model='SIS', runs=1, b=.06, d=.05, c=.03,
                              steps=300, seed=seed, **options)
            curve = model.run_single_sim()
            yield label, 100 * mean(curve[-50:]) / len(graph), {
                'seed': seed, 'peak_pct': 100 * max(curve) / len(graph)}


def supply(full):
    graph = nx.Graph([('grid', 'supply'), ('pump', 'town')])
    rule = {'target': 'pump', 'providers': ['supply'], 'delay': 1}

    def downtime(history):
        return sum(b['time'] - a['time'] for a, b in zip(history, history[1:])
                   if 'pump' not in a['graph'])

    for arrival in [1, 2, 3, 4]:
        events = [{'start': 'coupled', 'dependencies': [rule]}, {'remove_nodes': ['supply']},
                  {'advance': arrival}, {'observe': lambda g: [v for v in graph if v not in g]},
                  {'policy': lambda assets: [{'repaired_nodes': [v]} for v in assets], 'budget': 2},
                  {'advance': 4 - arrival}]
        report = evaluate(graph, metrics=['operating_fraction', 'downtime'], scenarios={'timeline': events},
                          reducers={'downtime': downtime}, trace='graph')
        assert report['scores']['operating_fraction'] == 1
        yield 'Round ' + str(arrival), report['scores']['downtime'], {
            'arrival': arrival, 'final_operating_fraction': report['scores']['operating_fraction']}


def monitoring(full):
    graph = nx.path_graph(9)
    for monitor in [0, 2, 4]:
        for source in [0, 8]:
            for seed in range(40 if full else 2):
                timeline = [{'decision': 'place'}, {'start': 'SIR', 'infected': [source], 'b': .75, 'd': 0},
                            {'advance': 10}]
                report = evaluate(graph, {'actions': [{'monitors': [monitor]}]}, metrics='detection_delay',
                                  measure_options={'detection_delay': {'miss': 12}},
                                  scenarios={'timeline': timeline}, seed=seed)
                delay = report['scores']['detection_delay']
                yield 'Site ' + str(monitor), delay, {'source': source, 'seed': seed, 'missed': int(delay > 10)}


def detours(full):
    graph, exposed = road_network()
    # Design on the footprint alone. Give each possible bypass its original
    # two-leg length, so that building it cannot shorten an intact route.
    failed = graph.copy()
    failed.remove_nodes_from(exposed)
    candidates = {}
    for node in sorted(exposed):
        for u, v in combinations(graph[node], 2):
            if u in failed and v in failed and not graph.has_edge(u, v):
                candidates[u, v] = graph[node][u]['km'] + graph[node][v]['km']

    def benefit(pair):
        u, v = pair
        if nx.has_path(failed, u, v):
            return nx.shortest_path_length(failed, u, v, weight='km') - candidates[pair]
        return -1

    u, v = max(candidates, key=benefit)
    length = candidates[u, v]
    assert benefit((u, v)) > 0
    original = nx.single_source_dijkstra_path_length(graph, u, weight='km')
    for site in Random(21).sample(sorted(set(graph) - exposed - {u, v}), 20 if full else 2):
        current = failed.copy()
        current.remove_node(site)
        for name in ['No bypass', 'Bypass']:
            if name == 'Bypass':
                current.add_edge(u, v, km=length)
            routes = nx.single_source_dijkstra_path_length(current, u, weight='km')
            distance = routes.get(v)
            within = sum(t <= 1.5 * original[node] for node, t in routes.items() if node != u)
            yield name, 100 * within / (len(graph) - 1), {
                'extra_closure': site, 'u': u, 'v': v, 'two_leg_km': length, 'route_km': distance,
                'extra_km': None if distance is None else distance - length,
                'ratio': None if distance is None else distance / length}


def reconnect(full):
    graph = graph_loader('ky2')
    train = run_attack_method(graph, 'ib_node', k=8, approx=40, seed=12)
    choices = [(u, v) for u, v in combinations(graph[train[0]], 2) if not graph.has_edge(u, v)]
    score = 'reachable_pair_retention'
    for method in ['id_node', 'ib_node']:
        failures = run_attack_method(graph, method, k=8, seed=71)
        for label, action, eligible in [('Protect', 'protect_node', train), ('Build', 'add_edge', choices)]:
            plan = optimize(graph, action, 1, score, 'maximize', scenarios={'remove_nodes': train},
                            candidates=eligible, spend='exact', seed=12)
            result = evaluate(graph, plan, metrics=score, scenarios={'remove_nodes': failures})
            yield label, 100 * result['scores'][score], {'ranking': method, 'actions': plan['spent']}

        # With unrestricted endpoints, the largest product of component
        # sizes gives the largest possible number of reconnected pairs.
        live = graph.copy()
        live.remove_nodes_from(failures)
        first, second, *_ = sorted(nx.connected_components(live), key=len, reverse=True)
        events = [{'remove_nodes': failures}, {'actions': [{'added': [(min(first), min(second))]}]}]
        result = evaluate(graph, metrics=score, scenarios={'timeline': events})
        yield 'Reconnect', 100 * result['scores'][score], {'ranking': method, 'actions': 1}


def routing(full):
    grid = graph_loader('electrical')
    grid = nx.ego_graph(grid, 2553, radius=2)
    for model in ['local_load_sharing', 'motter_lai', 'crucitti']:
        for delay in [0, 1]:
            events = [{'start': model, 'r': .2}, {'remove_nodes': [2553]}, {'advance': delay},
                      {'actions': [{'repaired_nodes': [2553]}]}, {'advance': 12 - delay}]
            report = evaluate(grid, scenarios={'timeline': events}, trace=True,
                              metrics='operating_fraction', seed=7)
            history = report['cases'][0]['trace']
            sizes = {row['time']: row['nodes'] for row in history}
            yield 'Repair at ' + str(delay), 100 * report['scores']['operating_fraction'], {
                'model': model, 'sites': len(grid), 'round_1': sizes[1],
                'round_6': sizes[6], 'round_12': sizes[12],
                'termination': report['cases'][0]['termination'],
                'efficiency': history[-1]['outcomes'].get('network_efficiency')}


def design(full):
    original = graph_loader('oregon_1')
    hub = max(original, key=original.degree)
    # Keep the traversal order for both outages and missing links. Set order
    # can change between Python processes even with the same random seed.
    sites = list(nx.dfs_preorder_nodes(original, hub))[:35]
    graph = nx.Graph()
    graph.add_nodes_from(sites)
    graph.add_edges_from((u, v) for u, v in combinations(sites, 2) if original.has_edge(u, v))
    missing = [(u, v) for u, v in combinations(sites, 2) if not graph.has_edge(u, v)]
    target = 'algebraic_connectivity'
    for method in ['Add', 'Swap']:
        start = perf_counter()
        if method == 'Add':
            plan = optimize(graph, 'add_edge', 1, target, 'maximize', seed=7)
        else:
            plan = optimize(graph, 'rewire_edge', 1, target, 'maximize', mode='degree_preserving',
                            method='edgerewire', budget_unit='swaps', connectivity='require', seed=7)
        elapsed = perf_counter() - start
        best = evaluate(graph, plan, metrics=target, trace='graph')['cases'][0]['trace'][-1]['graph']
        for seed in range(10 if full else 2):
            rng = Random(seed)
            if method == 'Swap':
                for attempt in range(100):
                    random = graph_loader('SWAP', graph=graph, swaps=1, seed=rng.randrange(10**9), max_tries=500)
                    if nx.is_connected(random):
                        break
                else:
                    raise RuntimeError('No connected swap sampled')
                assert dict(graph.degree()) == dict(random.degree()) == dict(best.degree())
            else:
                random = graph.copy()
                random.add_edge(*rng.choice(missing))
            assert nx.is_connected(random) and nx.is_connected(best)
            outages = [hub, Random(200 + seed).choice(sites[1:])]
            for name, trial in [('Selected', best), ('Random', random)]:
                actual = evaluate(trial, metrics=target)['scores'][target] - plan['before']
                report = evaluate(trial, scenarios={'remove_nodes': outages}, metrics='reference_pair_fraction')
                gains = plan['metadata'].get('gains') if name == 'Selected' else None
                yield method + ' / ' + name, 100 * report['scores']['reference_pair_fraction'], {
                    'seed': seed, 'second_site': outages[1], 'gain': actual,
                    'estimate': gains[0]['estimated'] if gains else None,
                    'search_seconds': elapsed if name == 'Selected' else None}


def communities(full):
    # The bridge is the only route from the first clique into the second.
    graph = nx.barbell_graph(6, 0)
    for seed in range(40 if full else 2):
        for label, seeds in [('Together', [0, 5]), ('Apart', [0, 11])]:
            for rule in ['independent_cascade', 'linear_threshold']:
                if rule == 'linear_threshold' and seed:
                    continue
                process = Influence(graph, model=rule, probability=.3, threshold=2,
                                    seeds=seeds, steps=8, runs=1, seed=seed)
                process.run_single_sim()
                left = sum(process.state[i] for i in range(6))
                right = sum(process.state[i] for i in range(6, 12))
                name = 'cascade' if rule == 'independent_cascade' else 'threshold'
                yield label + ' / ' + name, left + right, {'seed': seed, 'left': left, 'right': right}

    # One message starts at the bridge, the other one hop from it.
    for first in ['A', 'B']:
        process = Influence(graph, model='competitive_cascade', probability=1,
                            message_seeds={'A': [5], 'B': [11]}, tracked_state='A',
                            tie_break='priority', priority=[first, 'B' if first == 'A' else 'A'],
                            steps=8, runs=1, seed=0)
        process.run_single_sim()
        left = sum(process.state[i] == 'A' for i in range(6))
        right = sum(process.state[i] == 'A' for i in range(6, 12))
        yield 'A reach / ' + first + ' first', left + right, {'seed': 0, 'left': left, 'right': right}


def timing(full):
    with (data / 'contacts.csv').open() as stream:
        graph = nx.Graph(list(csv.reader(stream))[1:])
    sites = run_attack_method(graph, 'id_node', k=15)
    for seed in range(20 if full else 2):
        infected = Random(seed).sample(list(graph), 10)
        for model in ['SIS', 'SIR']:
            for b, d in [(.06, .05), (.09, .05), (.06, .1)]:
                for delay in [0, 5]:
                    events = [{'start': model, 'infected': infected, 'b': b, 'd': d}, {'advance': delay},
                              {'actions': [{'blocked_nodes': sites}]}, {'advance': 60 - delay}]
                    report = evaluate(graph, metrics=['peak_infected', 'infected_count', 'recovered_count'],
                                      scenarios={'timeline': events}, seed=seed)
                    scores = report['scores']
                    final = scores['infected_count']
                    yield model + ' / round ' + str(delay), scores['peak_infected'], {
                        'seed': seed, 'b': b, 'd': d, 'final': final,
                        'ever_infected': final + scores['recovered_count'] if model == 'SIR' else None}


def priority(full):
    graph = nx.Graph([('grid', 'supply'), ('grid', 'backup'), ('pump', 'town')])
    for backup in [False, True]:
        for delay in [0, 1, 2]:
            providers = ['supply', 'backup'] if backup else ['supply']
            rule = {'target': 'pump', 'providers': providers, 'delay': delay}
            for first, second in [('supply', 'town'), ('town', 'supply')]:
                events = [{'start': 'coupled', 'dependencies': [rule]}, {'remove_nodes': ['supply', 'town']},
                          {'advance': 1}, {'actions': [{'repaired_nodes': [first]}]},
                          {'advance': 1}, {'actions': [{'repaired_nodes': [second]}]}, {'advance': 2}]
                report = evaluate(graph, metrics='operating_fraction', scenarios={'timeline': events}, trace='graph')
                history = report['cases'][0]['trace']
                lost = sum(b['time'] - a['time'] for a, b in zip(history, history[1:])
                           if not a['graph'].has_edge('pump', 'town'))
                yield first + ' first', lost, {'backup': int(backup), 'delay': delay,
                                               'pump_final': int('pump' in history[-1]['graph'])}


def response(full):
    graph = nx.path_graph(9)
    for seed in range(40, 80 if full else 42):
        for b in [.5, .75]:
            for source in [0, 8]:
                start = {'start': 'SIR', 'infected': [source], 'b': b, 'd': 0}
                monitor = {'actions': [{'monitors': [4]}]}
                baseline = evaluate(graph, metrics=['detected_at', 'infected_count'], seed=seed,
                                    scenarios={'timeline': [monitor, start, {'advance': 10}]})
                delay = baseline['scores']['detected_at']
                count = baseline['scores']['infected_count']
                yield 'No response', count, {'seed': seed, 'b': b, 'source': source, 'detected': delay}
                if delay is not None:
                    events = [monitor, start, {'advance': delay}, {'actions': [{'blocked_nodes': [4]}]},
                              {'advance': 10 - delay}]
                    report = evaluate(graph, metrics=['detected_at', 'infected_count'], seed=seed,
                                      scenarios={'timeline': events})
                    assert report['scores']['detected_at'] == delay
                    count = report['scores']['infected_count']
                yield 'Block on detection', count, {'seed': seed, 'b': b, 'source': source, 'detected': delay}


followups = {roads: (detours, 'Destinations within the detour limit (%)'),
             water: (reconnect, 'Original pairs still connected (%)'),
             power: (routing, 'Operating sites at round 12 (%)'),
             internet: (design, 'Pairs connected after two losses (%)'),
             social: (communities, 'Adopters in two groups of six'),
             households: (timing, 'Peak infected count over 60 rounds'),
             supply: (priority, 'Rounds without the pump to town link'),
             monitoring: (response, 'Infected sites at round 10')}


studies = {roads: 'Original pairs outside 1.5 times their route length (%)',
           water: 'Original pairs still connected (%)',
           power: 'Failed sites by round 60',
           internet: 'Original pairs still connected (%)',
           social: 'Active authors at round 12',
           households: 'Mean infected fraction in final 50 steps (%)',
           supply: 'Pump downtime (rounds)',
           monitoring: 'Detection score (rounds, miss costs 12)'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--study', choices=[fn.__name__ for fn in studies])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), data / 'seattle.csv', data / 'contacts.csv']
    datasets = {water: 'ky2', power: 'electrical', internet: 'oregon_1', social: 'ca_grqc'}
    if (data.parent / "datasets").is_dir():
        graphs.graph_dir = str(data.parent / "datasets") + os.sep
    elapsed = {}
    plt.rcParams['svg.hashsalt'] = 'tiger'
    selected = {}
    for study, unit in studies.items():
        if not args.study or args.study == study.__name__:
            selected[study] = unit
            extra, label = followups[study]
            selected[extra] = label
    for fn, unit in selected.items():
        name = fn.__name__
        start = perf_counter()
        if fn == roads:
            draw_roads(args.output)
        grouped = {}
        with (args.output / (name + '.csv')).open('w', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            for key, value, details in fn(args.full):
                if not grouped:
                    writer.writerow(['comparison', 'observation', 'value', *details])
                if not isfinite(value) or any(isinstance(v, float) and not isfinite(v)
                                              for v in details.values()):
                    raise ValueError('Nonfinite observation in ' + name)
                samples = grouped.setdefault(key, [])
                samples.append(value)
                writer.writerow([key, len(samples), value, *details.values()])
        if fn in datasets:
            url = graphs.get_graph_urls()[datasets[fn]][0]
            files.append(Path(graphs.graph_dir) / url.rsplit('/', 1)[-1])
        fig, ax = plt.subplots(figsize=(7.4, 2.9), constrained_layout=True)
        for index, (label, values) in enumerate(grouped.items()):
            print(name, label, len(values), mean(values), min(values), max(values), flush=True)
            ax.plot([min(values), max(values)], [index, index], color='#79a19d', linewidth=3)
            ax.plot(mean(values), index, 'o', color='#00685b', markersize=9)
        ax.set_yticks(range(len(grouped)), labels=list(grouped))
        ax.set_ylim(len(grouped) - .5, -.5)
        ax.set_xlabel(unit)
        ax.grid(axis='x', alpha=.22)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        fig.savefig(args.output / (name + '.svg'), metadata={'Date': None})
        plt.close(fig)
        elapsed[name] = round(perf_counter() - start, 3)
    record = {'full': args.full, 'study': args.study, 'python': platform.python_version(),
              'seconds': elapsed, 'platform': platform.system(), 'machine': platform.machine(),
              'versions': {p: version(p) for p in ['graph-tiger', 'networkx', 'numpy', 'scipy', 'matplotlib']},
              'inputs': {p.name: sha256(p.read_bytes()).hexdigest() for p in files}}
    (args.output / 'settings.json').write_text(json.dumps(record, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
