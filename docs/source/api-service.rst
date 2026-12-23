Service and capacity API
========================

Reachability determines whether a trip has a route. Capacity limits how
many passengers can use it. See :doc:`tutorial-bottlenecks` for two
demands sharing the same link.

.. _trip-service-options:

Trips, routes and detours
-------------------------

Each trip is a triple of origin, destination and requested amount.
Use ``run_measure(graph, "delivered", trips=trips)`` to calculate how
much demand the network serves. Five measures describe the same set
of trips. They are ``requested``, ``reachable_demand``, ``delivered``,
``lost_demand`` and ``delivery_fraction``. In ``evaluate`` and ``optimize``,
give the trip settings to any one of them. The others can reuse those
settings, even if they appear first or have custom result labels.
Lists, tuples, iterators and NumPy arrays can describe the same trips.
Trip order matters because each trip has its own route choices.
If the total exceeds the floating-point range, express all demands
and capacities in a larger unit. This also applies to demand in
``specified_pair_reachability``.

For ``retained_efficiency``, ``detour_fraction`` or
``reachable_pair_retention``, pass the original graph to ``run_measure``
as ``reference``. Plans supply it automatically. Use ``delivery`` for
the routes themselves and ``service_over_time`` for a series of observations.

Two equally short routes can have different capacities. For automatic
routes, TIGER visits neighbors in node order. If every link has the same
length, counting hops and using that length select the same route.
This rule also applies to alternative paths and their betweenness scores.
TIGER sums decimal link lengths before breaking ties. A two-link route
with lengths ``0.1`` and ``0.2`` ties one with lengths ``0.15`` and
``0.15``. Specify the route explicitly if its capacity should determine
which path carries the demand.

To choose the route yourself, supply ``routes`` in trip order as a list,
a finite iterator or a mapping keyed by trip index starting at zero.
For each trip, list the preferred route first, followed by any backups.
The first available route carries the demand. A mapping must contain
exactly one entry per trip, with consecutive integer keys from zero.
A list and a mapping with the same routes in trip order can share
settings across measures. A finite iterator shared by several trips
is read once and reused.

Capacities must be finite and nonnegative. Splitting one request into
several trips on the same route should leave the total unchanged.
For example, requests of ``0.1`` and ``0.2`` fit a link of capacity ``0.3``.
TIGER uses the decimal representation of each supplied float for these
calculations and keeps explicit fractions exact. A capacity just below
``0.3`` still leaves demand unmet.

The optimizer compares the shares with the required minimum and ranks
plans before rounding the results for display.
Use ``lost_demand`` to sum individual trip shortfalls.
Subtracting two rounded network totals can hide a small unmet request.

When calling ``delivery`` directly, pass the trip list as the second
argument. On the line 0–1–2, five people want to travel from 0 to 2.
Each train has two seats. All five have a route, but only two can
travel, so the delivered fraction is 2 / 5 = 0.4.

.. code-block:: python

   import networkx as nx
   from graph_tiger.service import delivery

   graph = nx.path_graph(3)
   nx.set_edge_attributes(graph, 2, 'seats')
   result = delivery(graph, [(0, 2, 5)], edge_fields={'capacity': 'seats'})
   assert result['reachable_demand'] == 5
   assert result['delivered'] == 2
   assert result['delivery_fraction'] == 0.4

To report the served fraction and the number of passengers left behind
on the same line, supply the trips once.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.path_graph(3)
   nx.set_edge_attributes(graph, 2, "seats")
   metrics = {"lost_demand": {}, "delivery_fraction": {"trips": [(0, 2, 5)]}}
   report = tiger.evaluate(graph, metrics=metrics, edge_fields={"capacity": "seats"})
   assert report.scores == {"lost_demand": 3, "delivery_fraction": 0.4}

A score with its own settings uses them. When several distinct trip
configurations are present, ``delivered`` supplies the default if you
gave it settings. Otherwise, specify which trips each score should use.

Delivery quantities are in demand units between zero and ``requested``.
TIGER converts NumPy capacity values to Python numbers before sharing
a link or site. If the total demand exceeds the floating-point range,
rescale demand and capacities together.
``delivery_fraction`` divides ``delivered`` by ``requested`` and lies in
[0, 1] when demand is positive. ``reachable_pair_retention`` and
``detour_fraction`` lie in [0, 1] and use the originally connected
pairs as their denominator. The second counts only routes within
``stretch`` times the original distance. A route exactly at that limit
counts, allowing for floating-point rounding when units change.

``retained_efficiency`` compares the sums of inverse distances for
those original pairs. A lost route contributes zero. Use
``reference_efficiency_ratio`` to include newly connected pairs of
original nodes as well. Both ratios can exceed one and require at
least one originally connected pair. TIGER uses common distance units
for both networks when path lengths or inverse distances risk overflow.
If the shortest and longest links are too far apart in magnitude for
both calculations to fit, TIGER raises ``ValueError``.

.. _sharing-capacity-by-direction:

Capacity in each direction
--------------------------

Directional capacity gives each direction its own limit. Shared
capacity applies one limit to traffic in both directions combined.

Four passengers want to travel from A to B and four from B to A. With a
four-seat train in each direction, all eight can travel. If we have only
four seats to allocate across both directions, each group gets two.

Use one directed edge for each direction. Give both edges the same
limit and set ``shared_capacity=True`` to share it. Use the same option in ``delivery`` or in the service metric’s
``measure_options`` when evaluating a plan.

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
A directed comparison requires a directed reference graph.

.. _service-history-example:

Service during recovery
-----------------------

Counting the passengers who can travel at the end of a repair misses
those turned away while the line was closed. Pass ``service_over_time``
the amounts requested and served in each interval, starting at the
disruption. In the first two hours, four of ten requests are served.
In the next hour, eight of ten are served. These are totals for
each interval. The operator allows four hours to reach 80% service.

.. code-block:: python

   from graph_tiger.service import service_over_time

   result = service_over_time([10, 10], [4, 8], target=.8, durations=[2, 1], deadline=4)
   assert result['recovery_time'] == 2 and result['recovery_ratio'] == .5
   assert result['availability'] == 1 / 3
   assert result['unmet_demand'] == 8 and result['unmet_share'] == .4

Recovery took two hours out of the four allowed, so the recovery
ratio is 2/4. Availability is 1/3 because service met the target for
one of three hours. Six requests went unserved in the first interval
and two in the second, giving an unmet share of 8/20.
If the target is never reached, ``recovery_time`` and ``recovery_ratio``
are both ``None``. The ratio also requires a deadline.

The target is inclusive. Serving 5 of 6 requests or 2.5 of 3 meets
``target=5 / 6``. TIGER compares amounts before rounding the reported
fraction, so even one missing unit falls short of full service.

For a floating target, equality with the supplied decimal or its
corresponding simple fraction is sufficient. TIGER recognizes a
fraction only if its denominator is at most one million and it rounds
to the same float. The same rule applies to
optimization floors for delivery, available capacity and the share of
specified demand that can reach its destination.
Use ``fractions.Fraction`` to specify an exact ratio directly.

.. py:module:: graph_tiger.service

.. tiger-api::

   graph_tiger.service.delivery
   graph_tiger.service.alternative_paths
   graph_tiger.service.pair_service
   graph_tiger.service.service_over_time
