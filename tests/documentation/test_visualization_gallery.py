"""Check that the published snapshots still describe the example run."""

import csv
import hashlib
import json
from pathlib import Path
import re

import networkx as nx

from graph_tiger.diffusion import Diffusion


def test_visualization_gallery(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = Path(__file__).resolve().parents[2] / 'docs/source'
    gallery = source / '_extra/guide-results'
    settings = json.loads((gallery / 'vis-gallery.json').read_text(encoding='utf8'))
    graph = nx.karate_club_graph()
    nx.set_edge_attributes(graph, 1., 'weight')
    simulation = Diffusion(graph, runs=1, **settings['simulation'])
    simulation.run_single_sim()
    selected = []
    simulation.plot_network = lambda step: selected.append(step)
    simulation.plot_graph_transition(simulation.sim_info)
    assert selected == settings['transition_steps']

    with (gallery / 'vis-states.csv').open() as stream:
        counts = list(csv.DictReader(stream))
    steps = sorted(set(selected + settings['animation_steps']))
    assert [int(row['step']) for row in counts] == steps
    for row, step in zip(counts, steps):
        state = simulation.sim_info[step]
        assert int(row['infected']) == state['failed']
        assert int(row['recovered']) == state['recovered']
        assert int(row['susceptible']) == len(graph) - state['failed'] - state['recovered']

    guide = '\n'.join((source / (page + '.rst')).read_text(encoding='utf8')
                      for page in ['visualization', 'process-plots', 'export'])
    assets = set(re.findall(r'guide-results/(vis-[\w.-]+\.(?:svg|pdf|csv|gif))', guide))
    assert assets == set(settings['files'])
    for name in assets:
        data = (gallery / name).read_bytes()
        if name.endswith(('.svg', '.csv')):
            data = data.replace(b'\r\n', b'\n')
        assert hashlib.sha256(data).hexdigest() == settings['files'][name], name
