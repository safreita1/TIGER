"""Direct shield-value checks and a proxy correlation study for NetShield."""

from collections import Counter
import json

import networkx as nx
import numpy as np

from graph_tiger.attacks import run_attack_method
from graph_tiger.defenses import run_defense_method


def shield_value(matrix):
    values, vectors = np.linalg.eigh(matrix)
    principal = np.abs(vectors[:, -1])

    def score(indices):
        x = np.zeros(len(matrix))
        x[list(indices)] = principal[list(indices)]
        return 2 * values[-1] * (x @ x) - x @ matrix @ x

    return score


def verify(graph, ordered):
    """Evaluate the entire set function for each possible next choice, allowing ties."""

    nodes = list(graph)
    score = shield_value(nx.to_numpy_array(graph, nodelist=nodes, weight=None))
    used = []
    for node in ordered:
        i = nodes.index(node)
        scores = {j: score(used + [j]) for j in range(len(graph)) if j not in used}
        assert i in scores and abs(max(scores.values()) - scores[i]) < 1e-8
        used.append(i)


def check_atlas(limit=7):
    counts = Counter()
    for g in nx.graph_atlas_g():
        if not 2 <= len(g) <= limit or not nx.is_connected(g):
            continue
        counts['graphs'] += 1
        k = min(3, len(g) - 1)
        for key, runner in [('ns_node', run_attack_method), ('ns_node', run_defense_method),
                            ('ns_line_edge', run_attack_method)]:
            result = runner(g, key, k=k)
            assert len(result) == k
            verify(nx.line_graph(g) if key == 'ns_line_edge' else g, result)
            counts['steps'] += len(result)
    return dict(counts)


def proxy(graph, seed=42, trials=100):
    """Compare shield values to dense spectral drops, on a different input from Table 3."""

    matrix = nx.to_numpy_array(graph, weight=None)
    radius = np.linalg.eigvalsh(matrix)[-1]
    score = shield_value(matrix)
    rng = np.random.default_rng(seed)
    result = {}
    for k in (1, 2, 5, 10, 20):
        samples = [rng.choice(len(graph), k, replace=False) for _ in range(trials)]
        drops = []
        for sample in samples:
            sub = np.delete(np.delete(matrix, sample, 0), sample, 1)
            drops.append(radius - np.linalg.eigvalsh(sub)[-1])
        result[k] = float(np.corrcoef(drops, [score(s) for s in samples])[0, 1])
    return result


if __name__ == '__main__':
    print(json.dumps({'atlas': check_atlas(), 'unweighted_karate': proxy(nx.karate_club_graph())}))
