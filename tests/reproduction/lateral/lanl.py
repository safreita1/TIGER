"""Repeat the final LANL comparison on anonymized study inputs."""

from random import Random
from statistics import mean, pstdev

from graph_tiger.lateral import LateralMovement, place_credentials


class StudyRandom(Random):
    """The study used lognormvariate, which draws normals with normalvariate."""

    gauss = Random.normalvariate


def batch(graph, targets, fixed, seed, runs=100, steps=3000):
    """Hold each layout fixed across all three rules and all trials in a batch."""
    if not graph.is_directed():
        raise ValueError('the LANL comparison requires a directed graph')
    prepared = LateralMovement.prepare_graph(graph)
    scores = {}
    for name in ['inferred', 'low', 'medium', 'high']:
        layout = fixed if name == 'inferred' else place_credentials(graph, name, targets, seed=StudyRandom(seed))
        values = []
        for method in ['rnd_node', 'id_node', 'pr_node']:
            simulation = LateralMovement(prepared, targets=targets, credentials=layout, method=method,
                                         steal=.5, detection=.01, runs=runs, steps=steps, seed=seed)
            values.append(float(simulation.run_simulation()[-1]))
        scores[name] = mean(values)
    return scores


def summarize(batches):
    """Return the mean and population standard deviation across equally weighted batches."""
    scores = {}
    for name in batches[0]:
        values = [row[name] for row in batches]
        scores[name] = mean(values), pstdev(values)
    return scores
