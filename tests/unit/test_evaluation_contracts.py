"""Error contracts for invalid plan replay, metric options and event timing."""

import networkx as nx
import pytest

from graph_tiger.evaluation import evaluate


@pytest.mark.parametrize('action,reason', [
    ({}, 'empty'), (dict(added=[(0, 2)], cost=-1), 'cost'),
    (dict(added=[(0, 2)], attributes=[]), 'attribute'),
    (dict(relays=[1]), 'new sites'), (dict(relays=[4]), 'incident link'),
    (dict(removed_nodes=[0, 0]), 'distinct'), (dict(repaired=[(0, 1)]), 'failed link'),
    (dict(removed=[(0, 2)]), 'unavailable'), (dict(capacity=[(0, 1, -1)]), 'positive'),
    (dict(capacity=[(0, 2, 2)]), 'operating edge'), (dict(capacity=[(0, 1, 2)]), 'existing capacity'),
    (dict(monitors=[5]), 'operating assets'), (dict(protected_nodes=[5]), 'operating node'),
    (dict(protected_edges=[(0, 2)]), 'operating edge')])
def test_reject_impossible_actions_without_mutation(action, reason):
    graph = nx.path_graph(4)
    with pytest.raises(ValueError, match=reason):
        evaluate(graph, {'actions': [action]}, metrics='diameter')
    assert nx.utils.graphs_equal(graph, nx.path_graph(4))


@pytest.mark.parametrize('events,reason', [
    ([dict(start='motter_lai', extra=True)], 'cascade option'),
    ([dict(start='SIS', extra=True)], 'epidemic option'),
    ([dict(start='SIR', infected=[1], c=.3)], 'starting fraction'),
    ([dict(start='SIS', infected=[9])], 'initial infection'),
    ([dict(start='voter', extra=True)], 'influence option'),
    ([dict(start='unknown')], 'unsupported process'),
    ([dict(start='SIR'), dict(start='SIS')], 'one process'),
    ([dict(remove_nodes=[0], defense='degree')], 'one operation'),
    ([dict(attack='id_node', budget_rule='skip')], 'budget_rule'),
    ([dict(defense='id_node', budget=-1)], 'event option'),
    ([dict(degrade=[(0, 1, 2)])], 'fraction'), ([dict(degrade=[(0, 1, .5)])], 'capacities'),
    ([dict(policy=lambda _: [])], 'observation'), ([dict(advance=1)], 'started process'),
    ([dict(remove_nodes=[9])], 'unknown node'), ([dict(remove_edges=[(1, 9)])], 'endpoints'),
    ([dict(extra=True)], 'unknown event'),
    ([dict(actions=[dict(protected_nodes=[1])]), dict(actions=[dict(removed_nodes=[1])])], 'protected'),
    ([dict(remove_edges=[(0, 1)]), dict(actions=[dict(added=[(0, 1)])])], 'explicit repair'),
    ([dict(start='motter_lai'), dict(actions=[dict(blocked_nodes=[1])]), dict(advance=1)], 'blocking')])
def test_invalid_event_sequences(events, reason):
    with pytest.raises(ValueError, match=reason):
        evaluate(nx.path_graph(4), scenarios={'timeline': events}, metrics='component_count')


@pytest.mark.parametrize('options,reason', [
    (dict(disconnected='ignore'), 'disconnected'), (dict(metrics=['diameter'] * 2), 'unique'),
    (dict(metrics='delivered'), 'supply trips'), (dict(metrics='detection_delay'), 'penalty'),
    (dict(metrics={'number_spanning_trees': dict(log=True)}, edge_fields={'conductance': 'missing'}), 'conductance'),
    (dict(metrics='resistance_decrease', edge_fields={'conductance': ''}), 'attribute'),
    (dict(metrics='transitivity', edge_fields={'strength': None}), 'attribute'),
    (dict(metrics='reference_efficiency_ratio', edge_fields={'distance': 'missing'}), 'distance'),
    (dict(metrics='spectral_radius', edge_fields={'strength': 1}), 'attribute'),
    (dict(metrics=lambda _: [1]), 'scalar'),
    (dict(scenarios=dict(timeline=[], remove_nodes=[])), 'fixed outages'),
    (dict(scenarios=dict(bad=True)), 'scenario option'),
    (dict(plan=dict(actions=[dict(added=[(0, 2)])]), scenarios=dict(timeline=[])), 'decision slot'),
    (dict(plan={}), 'actions'), (dict(edge_fields={'flow': 'length'}), 'edge_fields'),
    (dict(measure_options={'diameter': 1}), 'dictionary'),
    (dict(connectivity='none'), 'connectivity rule'), (dict(metrics='diameter', edge_fields={'distance': 'length'}, backend='gpu'), 'CPU'),
    (dict(metrics=[]), 'at least one metric'), (dict(scenarios=[{}, {}]), 'explicit aggregate'),
    (dict(aggregate='median'), 'mean'), (dict(backend='tpu'), 'backend'),
    (dict(trials=0), 'trials'), (dict(scenarios={'weight': 0}), 'weights'),
    (dict(scenarios={'timeline': [dict(start='SIS')]}, reducers={'prevalence': len}), 'process output'),
    (dict(scenarios={'timeline': [dict(start='SIS')]}, backend='gpu'), 'CPU'),
    (dict(scenarios={'timeline': [dict(start='SIS', b=.5)]}, edge_fields={'probability': 'length'}), 'probability'),
    (dict(scenarios={'timeline': [dict(attack='id_node')]}, edge_fields={'strength': 'absent'}), 'strength'),
    (dict(scenarios={'timeline': [dict(defense='id_node')]}, edge_fields={'strength': 'absent'}), 'strength'),
    (dict(reducers={'transitivity': len}), 'override')])
def test_evaluation_contract(options, reason):
    graph = nx.path_graph(4)
    nx.set_edge_attributes(graph, 2., 'length')
    options.setdefault('metrics', 'component_count')
    error = TypeError if reason == 'supply trips' else ValueError
    with pytest.raises(error, match=reason):
        evaluate(graph, **options)


def test_invalid_graph_and_disconnect_policies():
    assert evaluate(nx.DiGraph(), metrics='diameter')['scores']['diameter'] is None
    for graph in [nx.MultiDiGraph(), nx.DiGraph([(0, 0)])]:
        with pytest.raises(ValueError, match='simple'):
            evaluate(graph, metrics='diameter')
    weighted = nx.path_graph(3)
    weighted[0][1]['weight'] = 2
    assert evaluate(weighted, metrics='diameter')['scores']['diameter'] == 2
    with pytest.raises(ValueError, match='distance'):
        evaluate(weighted, metrics='diameter', edge_fields={'distance': 'weight'})
    with pytest.raises(ValueError, match='connected graph'):
        evaluate(nx.empty_graph(3), disconnected='raise', metrics='diameter')
    with pytest.raises(ValueError, match='separates'):
        evaluate(nx.path_graph(4), dict(actions=[dict(removed_nodes=[1])]),
                 metrics='diameter', connectivity='preserve')
