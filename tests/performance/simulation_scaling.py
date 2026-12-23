"""Time complete CPU simulation calls and verify their seeded trajectories."""

import argparse
import csv
import hashlib
import json
from statistics import median
from time import perf_counter

import networkx as nx
import numpy as np
from threadpoolctl import threadpool_limits

from graph_tiger.attacks import Attack
from graph_tiger.cascading import Cascading
from graph_tiger.defenses import Defense
from graph_tiger.diffusion import Diffusion
from graph_tiger.influence import Influence


CASES = {
    'SIR': (Diffusion, 1000, 32, 20, dict(model='SIR', c=.02, b=.08, d=.03)),
    'SIS': (Diffusion, 1000, 32, 20, dict(model='SIS', c=.02, b=.08, d=.03)),
    'SIR-128': (Diffusion, 1000, 128, 20, dict(model='SIR', c=.02, b=.08, d=.03)),
    'SIR-200': (Diffusion, 1000, 32, 200, dict(model='SIR', c=.02, b=.08, d=.03)),
    'SIR-1000': (Diffusion, 1000, 32, 1000, dict(model='SIR', c=.02, b=.08, d=.03)),
    'edge': (Attack, 250, 32, 5, dict(attack='rnd_edge')),
    'attack': (Attack, 250, 32, 5, dict(attack='rnd_node')),
    'protect': (Defense, 250, 32, 5, dict(attack='rnd_node', k_a=3, defense='id_node', k_d=5)),
    'defense': (Defense, 250, 32, 5, dict(attack='rnd_node', k_a=3, defense='add_edge_random', k_d=5)),
    'local': (Cascading, 250, 32, 8, dict(model='local_load_sharing', attack='rnd_node', k_a=3)),
    'legacy': (Cascading, 250, 32, 8, dict(model='legacy_redistribution', attack='rnd_node', k_a=3)),
    'crucitti': (Cascading, 120, 16, 4, dict(model='crucitti', attack='rnd_node', k_a=2, c=12)),
    'motter-lai': (Cascading, 120, 16, 4, dict(attack='rnd_node', k_a=2, c=12)),
    'voter': (Influence, 1000, 32, 20, dict(model='voter')),
    'independent': (Influence, 1000, 32, 20, dict(seeds=[0], probability=.2)),
    'threshold': (Influence, 1000, 32, 20, dict(model='linear_threshold', seeds=[0, 1], threshold=2)),
    'competitive': (Influence, 1000, 32, 20, dict(model='competitive_cascade', tracked_state='a',
                                                 message_seeds={'a': [0], 'b': [1]}, probability=.2))
}


for policy in ['greedy', 'proportional', 'max_flow']:
    CASES[policy] = (Cascading, 250, 32, 8, dict(CASES['local'][-1], allocation=policy))


def large_cases():
    # Keep the cost of repeated shortest paths and nonedge enumeration bounded.
    cases = {}
    for names, nodes, runs, steps in [
            (['SIR', 'SIS'], 10000, 32, 200),
            (['independent', 'threshold', 'competitive', 'voter'], 5000, 32, 100),
            (['attack', 'edge'], 1500, 32, 25),
            (['defense', 'protect'], 1000, 32, 25),
            (['motter-lai'], 600, 32, 12),
            (['crucitti'], 200, 16, 8),
            (['local', 'greedy', 'proportional', 'max_flow', 'legacy'], 1500, 32, 40)]:
        for name in names:
            cls, _, _, _, params = CASES[name]
            if cls is Defense:
                params = dict(params, k_d=steps)
            if name in ['motter-lai', 'crucitti']:
                params = dict(params, c=24)
            cases[name] = (cls, nodes, runs, steps, params)
    return cases


def measure(name, case, jobs, repeats, seed, prepared, topology):
    cls, nodes, runs, steps, params = case
    graph = topology.graph if prepared else topology
    options = dict(params, runs=runs, steps=steps, seed=seed, backend='cpu', _prepare_plots=False)
    if name == 'voter':
        options['initial_state'] = {n: n % 2 for n in graph}
    if prepared:
        cls(topology, **options).run_single_sim()
    times = []
    for i in range(repeats + 1):
        start = perf_counter()
        sim = cls(topology, **options)
        curve = sim.run_simulation(n_jobs=jobs)
        times.append(perf_counter() - start)
        if len(curve) != steps + 1 or not np.isfinite(curve).all():
            raise ValueError('invalid trajectory for {}'.format(name))
        result = hashlib.sha256(np.asarray(curve, dtype='float64').tobytes()).hexdigest()
        if i == 0:
            reference = result, sim._run_seed
        if (result, sim._run_seed) != reference:
            raise ValueError('inconsistent repetitions for {}'.format(name))
    return dict(case=name, nodes=nodes, edges=graph.size(), runs=runs, steps=steps, seed=seed,
                jobs=jobs, prepared=prepared, first_s=times[0], median_s=median(times[1:]),
                times_s=json.dumps(times[1:]), sha256=result, next_seed=sim._run_seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output')
    parser.add_argument('--cases', nargs='+', choices=CASES)
    parser.add_argument('--jobs', nargs='+', default=['1', '4'])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--prepared', action='store_true')
    parser.add_argument('--large', action='store_true', help='use larger graphs and longer trajectories')
    args = parser.parse_args()
    cases = large_cases() if args.large else CASES
    if args.cases and not set(args.cases).issubset(cases):
        parser.error('the large diffusion cases are SIR and SIS')
    if args.repeats < 1:
        parser.error('repeats must be positive')
    references = {}
    graphs = {}
    with threadpool_limits(limits=1), open(args.output, 'x', newline='', encoding='utf8') as output:
        writer = None
        for setting in args.jobs:
            jobs = setting if setting == 'auto' else int(setting)
            for name in args.cases or cases:
                cls, nodes = cases[name][:2]
                if nodes not in graphs:
                    graph = nx.barabasi_albert_graph(nodes, 4, seed=args.seed)
                    graphs[nodes] = cls.prepare_graph(graph) if args.prepared else graph
                row = measure(name, cases[name], jobs, args.repeats, args.seed, args.prepared, graphs[nodes])
                signature = row['sha256'], row['next_seed']
                if references.setdefault(name, signature) != signature:
                    raise ValueError('worker counts disagree for {}'.format(name))
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                output.flush()


if __name__ == '__main__':
    main()
