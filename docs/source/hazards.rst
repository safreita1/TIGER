Correlated and geographic failures
==================================

Failures are **correlated** when learning that one site failed changes the
probability that another failed. A shared cause can make a whole group
fail together or raise the risk at many sites at once.

For sites that share a power supply, model the sites as a group that fails
when the supply fails. For a storm that raises risk across the network,
draw a common failure probability and then sample each site under those
conditions.

Each pair in ``regimes`` gives the chance of those conditions and the
chance a site fails under them. Assume an 80% chance of mild weather
with 5% risk per site, and a 20% chance of a storm with 80% risk per site.

.. code-block:: python

   import networkx as nx
   from graph_tiger.failures import sample_failures

   g = nx.path_graph(6)
   groups = [[0, 1], [2, 3], [4, 5]]
   print(sample_failures(g, groups=groups, count=1, trials=3, seed=9))
   print(sample_failures(g, regimes=[(.8, .05), (.2, .8)], trials=3, seed=9))

The first rule removes one entire pair each time. In the second, a draw
selects the high-risk regime with probability 0.2. Conditional on that
regime, each site fails independently with probability 0.8.

Why does a shared weather draw matter? Each site has an overall
failure probability of 0.8 × 0.05 + 0.2 × 0.8 = **0.20**.
If two sites failed independently at that rate, both would fail
on 0.2 × 0.2 = **4%** of days. With the same weather at both sites,
the probability is 0.8 × 0.05² + 0.2 × 0.8² = **13%**. The chance
of a single site failing stays the same, but joint outages become
more than three times as likely.

.. _where-a-shared-shock-lands:

Failures within a geographic area
---------------------------------

A short flooded section can close an entire road even if the midpoint
stays dry. Use ``edge_location='route'`` to measure the shortest distance
to the segment. To follow bends, pass ``routes`` keyed by endpoint pairs,
with complete coordinate sequences including both endpoints. Omitted
routes then use straight segments. Use a common Cartesian coordinate
system and the same length units throughout.

Here coordinates and radius are in kilometers. The flood extends
0.5 km from a point 1 km along road 0–1. It crosses the road but reaches
neither endpoint. Setting ``asset='both'`` tests both sites and roads.

Compare this flood with a shared equipment failure. Suppose site 0
and road 1–2 rely on the same power supply. Even though the road lies
outside the flood, a loss of power can disable both. The first call
uses coordinates and the second groups assets by what they depend on.

.. code-block:: python

   import networkx as nx
   from graph_tiger.failures import sample_failures, nearby_groups

   graph = nx.path_graph(3)
   positions = {0: (0, 0), 1: (10, 0), 2: (10, 5)}
   flood = sample_failures(graph, 'both', positions=positions, centers=[(1, 0)],
                           radius=.5, edge_location='route')
   assert flood == [{'remove_nodes': [], 'remove_edges': [(0, 1)]}]

   common = [('node', 0), ('edge', (1, 2))]
   groups = [[('node', v)] for v in graph] + [common]
   cases = sample_failures(graph, 'both', groups=groups, probability=[.1, .1, .1, .3],
                           trials=100, seed=19)
   print(nearby_groups(graph, size=2), cases[:2])

In the equipment example, each site has a 10% chance
of a local fault. A separate event with probability 30% affects site 0
and road 1–2 together. The four probabilities follow the order of the
groups. Overlapping groups count each failed asset once.
For local groups, ``nearby_groups`` chooses the nearest unassigned sites
by hop count, staying within each connected component.

For an irregular footprint use ``polygon`` with ordered vertices of a
simple planar polygon in place of ``centers`` and ``radius``. Touching the
boundary counts. For a gradual hazard, replace ``radius`` with a function
of distance. Each trial selects one of the two centers at random. Exposure decreases
with distance from that center.
Here sites lie one distance unit apart. At distance ``d``, exposure is
``exp(-d)``. The ``fragility`` function uses that exposure as a site’s
failure probability and half of it as a link’s failure probability.

.. code-block:: python

   import math
   import networkx as nx
   from graph_tiger.failures import sample_failures

   graph = nx.path_graph(3)
   cases = sample_failures(graph, 'both', trials=50, seed=19,
                           positions={v: (v, 0) for v in graph}, centers=[(0, 0), (2, 0)],
                           edge_location='route', hazard=lambda d: math.exp(-d),
                           fragility=lambda asset, x: x if asset[0] == 'node' else .5*x)
   print(cases[:2])

A geographic footprint can remove more assets than a uniform draw.
For each footprint, record how many sites and links it hit. Draw a
second outage with those counts, then compare the resulting damage.
This separates the effect of clustering from the number of assets lost.

An exposed link might still carry traffic at :doc:`reduced capacity <degradation>`.

.. rst-class:: practice

   **Practice**  :doc:`Generating correlated failures <tutorial-exposure>`
