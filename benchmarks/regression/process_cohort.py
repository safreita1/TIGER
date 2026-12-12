"""Repeat the chapter cohorts with a fixed graph order and two overload rules."""

from collections import Counter
import json

import networkx as nx
import numpy as np

from graph_tiger.cascading import Cascading
from graph_tiger.diffusion import Diffusion


def local_sharing():
    changes = 0
    counts = Counter()
    for seed in range(17, 41):
        source = nx.barabasi_albert_graph(72, 2, seed=seed)
        graph = nx.Graph()
        graph.add_nodes_from(sorted(source))
        graph.add_edges_from(sorted(tuple(sorted(e)) for e in source.edges))
        initial = sorted(graph, key=lambda v: (-graph.degree(v), v))[:2]
        for margin, spare in enumerate(np.linspace(.1, 1, 10), 1):
            for allocation in ['equal', 'degree', 'greedy', 'proportional', 'max_flow']:
                outcomes = []
                for tolerance in [0, 1e-10]:
                    sim = Cascading(graph, model='local_load_sharing', initial_failures=initial,
                                    beta=int(allocation == 'degree'), seed=17, steps=73, runs=1,
                                    allocation='degree' if allocation == 'equal' else allocation,
                                    r=spare, overload_tolerance=tolerance, _prepare_plots=False)
                    for _ in range(73):
                        if sim.failed == sim.processed:
                            break
                        sim.run_local_load_sharing_step()
                        assert abs(sum(sim.load.values()) + sim.lost_load - 2 * graph.size()) < 1e-7
                    assert sim.failed == sim.processed
                    outcomes.append((len(sim.failed), sim.lost_load))
                    if len(sim.failed) == 2 and sim.lost_load < 1e-8:
                        counts[allocation, margin, tolerance] += 1
                changes += int(not np.allclose(*outcomes, atol=1e-8, rtol=0))
    assert [counts['max_flow', j, 1e-10] for j in (3, 4)] == [15, 24]
    return dict(changed=changes, pairs=1200,
                strict_max_flow=[counts['max_flow', j, 0] for j in range(1, 11)],
                tolerant_max_flow=[counts['max_flow', j, 1e-10] for j in range(1, 11)])


def epidemic():
    graph = nx.watts_strogatz_graph(72, 4, .12, seed=29)
    results = {}
    for rate in [.045, .095]:
        sim = Diffusion(graph, model='SIS', runs=1000, steps=125, b=rate, d=.2, c=.06, seed=29,
                        diffusion=None, method=None, k=0, plot_transition=False, gif_animation=False,
                        _prepare_plots=False)
        trials = []
        for _ in range(1000):
            trials.append(sim.run_single_sim())
            sim.reset_simulation()
        prevalence = np.asarray(trials) / len(graph)
        assert prevalence.shape == (1000, 126)
        final = prevalence[:, -1]
        assert np.all((0 <= prevalence) & (prevalence <= 1))
        results[rate] = dict(active=int(np.sum(final > 0)), mean=float(final.mean()),
                             standard_error=float(final.std(ddof=1) / np.sqrt(len(final))))
    assert abs(results[.045]['active'] - 2) <= 12
    assert abs(results[.095]['active'] - 769) <= 65
    return results


def main():
    print(json.dumps(dict(local=local_sharing(), sis=epidemic()), indent=2))


if __name__ == '__main__':
    main()
