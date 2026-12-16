Network service and capacity
============================

Six passengers want to travel from stop 0 to stop 2. Four more travel from 1 to 3.
Both groups need the middle link, 1–2, which has five seats. Everyone
can reach a destination on the map. How many can board?

On the line **0–1–2–3**, the outer links have ten seats each. The
middle link can carry only five of the ten passengers. TIGER shares
those seats in proportion to demand, so each group gets half its
request. Three people travel from 0 to 2 and two from 1 to 3.

The result of ``delivery`` distinguishes three counts.

* **Requested demand** (``requested``) counts everyone who wants to
  travel, here 6 + 4 = **10**.
* **Reachable demand** (``reachable_demand``) counts passengers with
  a route, even if the train is full. Both routes exist, so this is
  also **10**.
* **Delivered demand** (``delivered``) counts how many can travel
  given the seat limits, here 3 + 2 = **5**.

The **delivery fraction** divides delivered demand by requested
demand, giving 5/10 = **0.5**. **Lost demand** is the difference,
10 − 5 = **5 passengers**. Each entry in ``trips`` gives the origin,
destination and number of passengers.

.. code-block:: python

   import networkx as nx
   from graph_tiger.service import delivery

   line = nx.path_graph(4)
   nx.set_edge_attributes(line, 10, 'seats')
   line[1][2]['seats'] = 5
   trips = [(0, 2, 6), (1, 3, 4)]
   result = delivery(line, trips, edge_fields={'capacity': 'seats'})
   print(result)
   assert result['reachable_demand'] == 10 and result['delivered'] == 5
   assert result['delivery_fraction'] == .5 and result['lost_demand'] == 5

Sharing a bottleneck
--------------------

What if link 0–1 has only two seats? The first group can use only
two of its three seats on the middle link. The second group still
gets two. That leaves one spare seat and brings the delivery fraction
down to **4/10**.

TIGER allocates capacity in one pass. The tightest limit along a
route determines the share delivered, and spare seats stay unused.
A station limit supplied through ``node_capacity`` applies even at
the endpoints.

Use ``routes`` for ordered primary and backup paths. TIGER takes the first
available route for each request. Use ``blocked_edges`` and ``blocked_nodes``
to exclude links or stops for those requests. For aggregate detour and
efficiency comparisons, see :ref:`trip and detour measures <trip-service-options>`.

A backup can improve delivery even if it takes longer. Keep the route
length alongside the number served. The :doc:`backup exercise <tutorial-bottlenecks>`
closes the middle link and checks both groups against a shared detour.

.. _sharing-capacity-by-direction:

Capacity in each direction
--------------------------

Four passengers want to travel from A to B and four from B to A.
Do they compete for the same seats? With a four-seat train in each
direction, all eight can travel. If we have only four seats to allocate
across both directions, each group gets two.

Use one directed edge for each direction. Give both edges the same
limit and set ``shared_capacity=True`` to share it. Here we call
``delivery`` directly. For the graph types accepted by each operation,
see :doc:`graph-support`.

.. code-block:: python

   import networkx as nx
   from graph_tiger.service import delivery

   line = nx.DiGraph()
   line.add_edge("A", "B", capacity=4)
   line.add_edge("B", "A", capacity=4)
   trips = [("A", "B", 4), ("B", "A", 4)]
   separate = delivery(line, trips)
   shared = delivery(line, trips, shared_capacity=True)
   print(separate["delivered"], shared["delivered"])
   assert separate["delivered"] == 8 and shared["delivered"] == 4

An undirected link always shares its capacity. Here ``delivery`` reads
the attribute named ``capacity`` by default. For a different name,
map it with :ref:`edge_fields <edge-weight-roles>` as in the first example.

A city network can have millions of possible trips. When a calculation
depends on shortest routes, :doc:`sampling <approximation>` can reduce
the number of routes you need to examine.

.. rst-class:: practice

   **Practice**  :doc:`Modeling network service <tutorial-bottlenecks>`
