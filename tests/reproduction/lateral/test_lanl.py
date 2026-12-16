"""Check the study estimator independently of the optional LANL inputs."""

import math
from random import Random

import networkx as nx
import pytest

from .lanl import StudyRandom, batch, summarize


def test_study_stream_and_batch():
    # lognormvariate used normalvariate before TIGER switched to gauss.
    for seed in range(12):
        reference, replay = Random(seed), StudyRandom(seed)
        for _ in range(20):
            assert reference.lognormvariate(0, 1.25) == math.exp(replay.gauss(0, 1.25))

    graph = nx.path_graph(4, create_using=nx.DiGraph)
    fixed = {'a': {'stored': [0], 'opens': [1, 2, 3]}}
    with pytest.raises(ValueError, match='directed'):
        batch(graph.to_undirected(), {3}, fixed, seed=1, runs=1, steps=1)
    first = batch(graph, {3}, fixed, seed=1, runs=3, steps=2)
    assert first['inferred'] == 0
    assert set(first) == {'inferred', 'low', 'medium', 'high'}
    assert all(0 <= value <= 1 for value in first.values())


def test_lanl_summary():
    # Successful trials per seed from the independent rerun, 3 rules x 100 trials.
    counts = {
        'inferred': [113, 103, 110, 96, 82, 91, 98, 84, 75, 127, 80, 74],
        'low': [77, 133, 106, 95, 119, 115, 111, 117, 154, 152, 99, 114],
        'medium': [47, 88, 30, 21, 38, 73, 104, 44, 91, 44, 28, 90],
        'high': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 3]
    }
    batches = [{name: values[i] / 300 for name, values in counts.items()} for i in range(12)]
    estimates = summarize(batches)
    assert {key: (round(100 * avg, 1), round(100 * sd, 1)) for key, (avg, sd) in estimates.items()} == {
        'inferred': (31.5, 5.3), 'low': (38.7, 7.1), 'medium': (19.4, 9.3), 'high': (.1, .3)}
