"""Find the missing link, repair it and count how many links worked during the outage."""

import networkx as nx

from graph_tiger.evaluation import evaluate
from graph_tiger.failures import sample_failures

graph = nx.path_graph(5)
nx.set_edge_attributes(graph, 2, 'minutes')


def observe(current):
    # Compare with the original path. Only this list goes to the repair policy.
    return [link for link in graph.edges if not current.has_edge(*link)]


def repair(report):
    return [{'repaired': [report[0]]}] if report else []


def smallest(history):
    # After the repair, all four links work again. Check the history for the minimum.
    return min(event['edges'] for event in history)


cases = sample_failures(graph, asset='edge', count=1, trials=10, seed=42)
scenarios = [{'timeline': [case, {'observe': observe}, {'policy': repair, 'budget': 1}]}
             for case in cases]
result = evaluate(graph, edge_fields={'distance': 'minutes'},
                  metrics=['diameter', 'retained_efficiency', 'minimum_links'],
                  scenarios=scenarios, aggregate='min', reducers={'minimum_links': smallest}, seed=3)
assert result['scores'] == {'diameter': 8, 'retained_efficiency': 1, 'minimum_links': 3}
print('Final diameter in minutes, retained efficiency and fewest live links', result['scores'])
