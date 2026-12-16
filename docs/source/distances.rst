Distances and alternative routes
================================

On the :doc:`four-station ring <reachability>`, passengers have two
routes from 0 to 2. Both take two hops. Would either route do if the
other closed?

**Distance** is the length of the shortest route between two sites.
It counts hops by default. For a train timetable, add the minutes
along each route and choose the smallest total. Suppose link 0–1
takes ten minutes and the other links take two minutes each.
The dashed link is the one due to close.

.. figure:: _static/lessons/route-times.svg
   :alt: From 0 to 2, the route through 1 takes 10 plus 2 minutes. The route through 3 takes 2 plus 2.
   :width: 470px
   :align: center

   Before the closure, going through 3 takes four minutes. The route
   through 1 takes twelve.

How much longer is the detour?
------------------------------

Once link 0–3 closes, travel from 0 to 2 takes 12 minutes instead of
four. The **stretch** of this trip is its new distance divided by its
original distance, or 12/4 = 3. If passengers accept at most a 50%
increase, a four-minute trip can take up to six minutes. This trip
exceeds the limit.

Map the ``minutes`` attribute to ``distance`` so TIGER compares times.
Use ``alternative_paths`` to list up to two routes without repeated
stations, fastest first. Then use ``pair_service`` to check the effect
of the closure on every pair that originally had a route.

* **Reachable pair retention** counts the fraction still connected.
  The ring becomes a line, so all six pairs can travel.
* **Detour fraction** (``detour_fraction``) counts the fraction
  **within** the chosen limit, including unchanged trips. Set
  ``stretch=1.5`` to allow a 50% increase.
* **Retained efficiency** (``retained_efficiency``) compares the
  sums of reciprocal distances after and before the closure. A trip
  that doubles in length contributes half its old value. A lost
  trip contributes zero.

.. code-block:: python

   import networkx as nx
   from graph_tiger.service import alternative_paths, pair_service

   g = nx.cycle_graph(4)
   nx.set_edge_attributes(g, 2, 'minutes')
   g[0][1]['minutes'] = 10
   routes = alternative_paths(g, 0, 2, count=2, edge_fields={'distance': 'minutes'})
   print(routes)
   assert routes == [[0, 3, 2], [0, 1, 2]]

   after = g.copy()
   after.remove_edge(0, 3)
   scores = pair_service(g, after, edge_fields={'distance': 'minutes'}, stretch=1.5)
   print(scores)
   assert scores['reachable_pair_retention'] == 1
   assert scores['detour_fraction'] == .5

Why is the detour fraction only **1/2**? The three trips that start
at 0 all used the closed link. Each exceeds its own time limit.

.. list-table::
   :class: support-table
   :header-rows: 1

   * - Trip
     - Before
     - Limit
     - After
   * - 0–1
     - 6 min via 3 and 2
     - 9 min
     - 10 min directly
   * - 0–2
     - 4 min via 3
     - 6 min
     - 12 min via 1
   * - 0–3
     - 2 min directly
     - 3 min
     - 14 min via 1 and 2

The other three trips still take 2, 4 and 2 minutes. They all meet
the limit. To check the efficiency score, take the reciprocal of each
of the six times and sum them. The total falls from about 2.167 to
1.505 per minute, so the line retains about **69.5%** of its efficiency.

One site, all sites or the worst trip?
--------------------------------------

Suppose a maintenance crew needs a base from which it can reach
every station quickly. Return to the intact ring. Compare the
longest trip from each possible base.

* A station’s **eccentricity** is the distance to its farthest
  destination. From 0 the fastest trips take 6, 4 and 2 minutes.
  Its eccentricity is six minutes.
* The **radius** is the smallest eccentricity. Stations 2 and 3
  can each reach everyone within four minutes. Either is a good base.
* The **diameter** is the largest eccentricity. The slowest pair,
  0–1, needs six minutes even by the fastest route.
* **Average distance** gives all pairs equal weight. The six trips
  total 20 minutes, so the mean is about 3.33 minutes.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   ring = nx.cycle_graph(4)
   nx.set_edge_attributes(ring, 2, 'minutes')
   ring[0][1]['minutes'] = 10
   metrics = ['eccentricity', 'radius', 'diameter', 'average_distance']
   line = ring.copy()
   line.remove_edge(0, 3)
   for stage, graph in [('intact', ring), ('after closure', line)]:
       result = evaluate(graph, metrics=metrics, edge_fields={'distance': 'minutes'},
                         measure_options={'eccentricity': {'node': 0}})
       print(stage, result['scores'])

After the closure, station 1 is the best base. Its longest trip,
to station 0, takes ten minutes. Station 0 is now 14 minutes from
station 3, so both its eccentricity and the diameter rise to 14.
The six trips total 44 minutes, averaging 7.33 minutes.

If a closure separates
the network, these four scores are undefined for the whole graph.
:doc:`Average inverse distance <measures>` still counts unreachable
pairs as zero.

A crew might instead require a guarantee in **hops**. On the intact
ring, closing any one station leaves a three-station line with
diameter two. The test ``fault_tolerant_routes(ring, hops=2, failures=1)``
therefore returns 1 for the intact ring. It returns 0 for the line
left by the link closure. The :ref:`route test <score-options>` checks
every allowed set of station losses, so start with a small graph.

Which stations have to handle the extra trips?
:doc:`Count the routes passing through each one <centrality>`.

.. rst-class:: practice

   **Practice**  :doc:`Working with weighted networks <tutorial-weights>` · :doc:`Modeling network service <tutorial-bottlenecks>`
