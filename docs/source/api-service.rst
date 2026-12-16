Service and capacity API
========================

Count trips with a route separately from passengers who can travel.
See :doc:`tutorial-bottlenecks` for two demands sharing the same link.

.. _trip-service-options:

Trips, routes and detours
-------------------------

Each trip is a triple of origin, destination and requested amount.
For ``evaluate`` or ``optimize``, set ``measure_options={'delivered': {'trips': trips}}``. The same
options apply to ``delivery_fraction``, ``lost_demand`` and
``reachable_demand`` unless a metric has its own options.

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

If passengers also travel in the opposite direction, decide whether
they share seats. See :ref:`sharing-capacity-by-direction` for a
comparison on a directed graph. Use ``delivery`` directly for one-way
links. All plans in ``evaluate`` and ``optimize`` require an undirected graph.

Delivery quantities are in demand units between zero and ``requested``.
``delivery_fraction`` divides ``delivered`` by ``requested`` and lies in
[0, 1] when demand is positive. ``reachable_pair_retention`` and
``detour_fraction`` lie in [0, 1] and use the originally connected
pairs as their denominator. The second counts only routes within
``stretch`` times the original distance. ``retained_efficiency`` is
nonnegative and can exceed one when routes get shorter. All three
ratios are undefined with no initially connected pair.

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

.. py:module:: graph_tiger.service

.. tiger-api::

   graph_tiger.service.delivery
   graph_tiger.service.alternative_paths
   graph_tiger.service.pair_service
   graph_tiger.service.service_over_time
