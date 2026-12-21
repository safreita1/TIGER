Degradation and partial service
===============================

**Degradation** reduces how much service a link can provide while the link
remains in the network. A connectivity score can stay unchanged even as
the amount of traffic the network can carry falls.

Specify the fraction of capacity that remains. Both ``degrade`` and
``delivered`` look for an edge attribute named ``capacity`` by default.

Suppose eight passengers need to travel along 0–1–2. Both links start with
ten seats. The event ``(0, 1, .5)`` leaves link 0–1 with half its seats.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   g = nx.path_graph(3)
   nx.set_edge_attributes(g, 10, 'capacity')
   result = evaluate(g, metrics=['reachable_pairs', 'delivered'],
                     scenarios={'timeline': [{'degrade': [(0, 1, .5)]}]},
                     measure_options={'delivered': {'trips': [(0, 2, 8)]}})
   assert result['scores'] == {'reachable_pairs': 3, 'delivered': 5}

All three pairs remain connected. Five of the eight passengers can travel.
During a running cascade, ``degrade_nodes`` reduces site capacity.
Use ``set_edges`` or ``set_nodes`` for explicit attribute changes such as
a new travel time. Record the change before the step that should use it.

For linear threshold, ``threshold="theta"`` reads the current value of
each node's ``theta`` attribute. A ``set_nodes`` event can change these
thresholds while the model runs. Every updated threshold must still
be finite and strictly positive. A fixed number or a mapping supplied
as ``threshold`` stays fixed when node attributes change.

Partial service and repair
--------------------------

A bridge can remain usable by cars while trucks take a detour.
To evaluate a single class, pass ``blocked_nodes`` and ``blocked_edges``
in the delivery options. Each call allocates capacity among its own trips.
Separate calls do not coordinate competition between classes.

Six trucks need to travel from 0 to 2 around a ring, 0–1–2–3–0. Each link
takes one minute and each site can handle ten trucks at once. The bridge
at 1–2 is closed to trucks. A delay raises travel time on 0–1 to eight
minutes, and only four berths remain at site 3. The delay affects a route
the trucks can no longer use. The limit at site 3 applies to the remaining
route.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   graph = nx.cycle_graph(4)
   nx.set_edge_attributes(graph, 1, 'minutes')
   nx.set_node_attributes(graph, 10, 'berths')
   events = [dict(set_edges=[(0, 1, {'minutes': 8})]),
             dict(set_nodes=[(3, {'berths': 4})])]
   trucks = dict(trips=[(0, 2, 6)], blocked_edges=[(1, 2)], node_capacity='berths')
   report = evaluate(graph, metrics=['reachable_demand', 'delivered'],
                     measure_options={'delivered': trucks}, edge_fields={'distance': 'minutes'},
                     scenarios=dict(timeline=events))
   assert report['scores'] == {'reachable_demand': 6, 'delivered': 4}

The trucks cannot take link 1–2, so all six must travel via site 3.
Only four can use its berths. Site capacity applies to endpoints and
intermediate stops. The bottleneck
limits each trip's proportional share. To reduce a cascade's internal
capacity use ``degrade_nodes``. Editing a site attribute alone leaves that
internal capacity unchanged.

What does a repair restore?
---------------------------

Lift the truck restriction on the bridge. The route through site 1
still takes nine minutes, compared with two through site 3. The fastest
route still has only four berths. To serve all six trucks, we could
restore two berths or explicitly route them over the slower bridge.

Lifting a restriction changes which routes a trip can use. A repair
brings a failed site or link back into the network.

Repairing a site restores surviving links.
Independently failed links need their own repair. Transferred work stays
with its recipients. Recovered SIR sites retain immunity on return.
Other restored epidemic sites return susceptible. An influence site
keeps its state and misses propagation rounds while offline.

Check the action that caused the loss. Protection can block an
explicit attempt to remove an asset. A lower capacity on a surviving
link can still limit delivery, and a protected node can still overload.
Inspect both the blocked attempts and the later load history.

To measure the effect of deliberately targeting critical sites, compare
:doc:`targeted attacks <attacks>` with random outages of the same size.

.. rst-class:: practice

   **Practice**  :doc:`Modeling network service <tutorial-bottlenecks>` · :doc:`Generating correlated failures <tutorial-exposure>`
