import networkx as nx
from graph_tiger.evaluation import evaluate

# The power supply and pump belong to different networks.
g = nx.Graph([("grid", "supply"), ("pump", "town")])
support = {"target": "pump", "providers": ["supply"], "delay": 1}

def observe(graph):
    return [site for site in ["supply", "pump"] if site not in graph]

def repair(missing):
    return [{"repaired_nodes": [site]} for site in missing]

def pump_downtime(history):
    # By convention, the state after each event lasts until the next timestamp.
    return sum(b["time"] - a["time"]
               for a, b in zip(history, history[1:])
               if "pump" not in a["graph"])

for arrival in [1, 4]:
    events = [{"start": "coupled", "dependencies": [support]},
              {"remove_nodes": ["supply"]}, {"advance": arrival},
              {"observe": observe}, {"policy": repair, "budget": 2},
              {"advance": 4 - arrival}]
    report = evaluate(g, scenarios={"timeline": events},
                      metrics=["operating_fraction", "pump_downtime"],
                      reducers={"pump_downtime": pump_downtime},
                      trace="graph")
    print(arrival, report["scores"])
    assert report["scores"]["operating_fraction"] == 1
    assert report["scores"]["pump_downtime"] == (0 if arrival == 1 else 2)
