Node and edge importance
========================

Stations 1 and 3 each have two neighbors on a line of seven stations.
Would closing either station cancel the same number of trips?
Assume one trip between each pair of stations, counting a trip and
its reverse once.

**Degree** counts a station’s direct neighbors. Both 1 and 3 have
degree two. **Degree centrality** divides that count by the six
other stations each could connect to, so both score 2/6 = 1/3.

**Betweenness** asks a different question. How many trips pass
through a station on their shortest route? Exclude trips that start
or end at the station. On a line there is only one route for each
pair, so multiply the number of stations on one side by the number
on the other.

.. figure:: _static/lessons/through-trips.svg
   :alt: Station 1 has one stop to its left and five to its right. Station 3 has three on each side.
   :width: 560px
   :align: center

   Five trips pass through station 1. Nine pass through station 3.

A closure also cancels the six trips that start or end at the
closed station. Of the original 21 trips, closing station 1 leaves
21 − 6 − 5 = **10**. Closing station 3 leaves 21 − 6 − 9 = **6**.

Use ``vertex_score`` on the intact line and ``evaluate`` to check the
effect of each closure. Set ``normalized=False`` for betweenness to
keep the trip counts. The default divides by the 15 pairs among the
other six stations. The normalized scores are 5/15 and 9/15.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.structure import vertex_score

   line = nx.path_graph(7)
   for site in [1, 3]:
       degree = vertex_score(line, site, 'degree')
       through = vertex_score(line, site, 'betweenness', normalized=False)
       result = evaluate(line, metrics='reachable_pairs', scenarios={'remove_nodes': [site]})
       remaining = result['scores']['reachable_pairs']
       print(site, degree, through, remaining)
       assert remaining == 21 - 6 - through

Here every trip through the closed station disappears. On a ring
passengers can switch routes, so a high betweenness score alone
cannot tell us how many trips a closure would cancel.

.. _measures-definitions:

.. raw:: html

   <span id="definitions"></span>

.. _three-worked-measure-definitions:

Counting trips through a site
-----------------------------

How should we count a trip when two routes tie? On the four-station
ring, 0–1–2 and 0–3–2 are equally short in hops. Give stations 1
and 3 half a trip each. With the :doc:`timetable <distances>`, only
the route through 3 is fastest, so station 3 gets the whole trip.

.. _measures-section-1:

.. raw:: html

   <span id="section-1"></span>

Average vertex betweenness
~~~~~~~~~~~~~~~~~~~~~~~~~~

**Average vertex betweenness** gives the mean number of through trips
per station. On our seven-station line the individual counts from left
to right are 0, 5, 8, 9, 8, 5 and 0. The endpoints carry no through trips.
The mean is 35/7 = **5**. That average hides the nine trips at station 3.

For an undirected graph with :math:`n` nodes, let :math:`\sigma_{st}` count
the shortest routes between :math:`s` and :math:`t` and let
:math:`\sigma_{st}(u)` count those passing through :math:`u`. Count each
reachable pair once. Unreachable pairs contribute zero.

.. math::

   b(u) = \sum_{s < t,\,s,t \ne u} \frac{\sigma_{st}(u)}{\sigma_{st}},
   \qquad \bar b = \frac{1}{n}\sum_{u \in V} b(u)

The fraction in the sum gives station :math:`u` its share of a trip.
TIGER averages the unnormalized counts over all stations. The mean can
fall when a shortcut saves transfers or when a closure eliminates trips.
Check reachability alongside the mean.

Which links carry the most trips?
----------------------------------

**Edge betweenness** counts every trip using a link, including the
first and last links of the route. Link 2–3 connects three stations
on the left to four on the right, giving 3 × 4 = **12** trips.
The six link scores are 6, 10, 12, 12, 10 and 6. **Average edge
betweenness** is their mean, 56/6, or about **9.33**.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure
   from graph_tiger.structure import edge_score

   line = nx.path_graph(7)
   count = edge_score(line, (2, 3), 'betweenness', normalized=False)
   edges = run_measure(line, 'average_edge_betweenness')
   vertices = run_measure(line, 'average_vertex_betweenness')
   print(count, edges, vertices)
   assert (count, edges, vertices) == (12, 9.33, 5)

A longer backup route gets no shortest-path credit while a faster one
exists. :ref:`Alternative-path betweenness <sampled-alternative-betweenness>`
can give both routes a share.

What else can make a station important?
---------------------------------------

A passenger choosing where to live might prefer a station close to
many destinations. **Harmonic centrality** adds the reciprocals of the
distances from that station to all others. Unreachable destinations
contribute zero. Station 3 has two stations at each of one, two and
three hops, giving 2 × (1 + 1/2 + 1/3), or about **3.67**. Station 1
scores about **3.28**. Map ``distance`` to minutes to compare travel times.

Now suppose stations share service alerts. Which neighbors can
help an alert spread? A message can follow a **walk**, a sequence
of links that may revisit a station. The next three scores differ
in how they count a neighbor’s contribution.

* **Eigenvector centrality** gives a station a score proportional to
  the sum of its neighbors’ scores. A neighbor with twice the score
  contributes twice as much on an unweighted graph.
* **Katz centrality** gives each station a starting value and adds
  contributions from walks of different lengths. With a discount of
  0.1 per step, a one-step walk contributes 0.1 and a two-step walk
  contributes 0.01.
* **PageRank** describes how often a traveler visits each station
  over many steps, sometimes starting afresh. When following a link,
  a traveler at an endpoint has only one choice. At station 3, each
  neighbor gets half the visits on an unweighted line.

Compare stations 1 and 3 within each row. Each measure has its own
scale, so the size of the scores across rows tells us little.

.. code-block:: python

   import networkx as nx
   from graph_tiger.structure import vertex_score

   line = nx.path_graph(7)
   for kind in ['harmonic', 'eigenvector', 'katz', 'pagerank']:
       print(kind, [round(vertex_score(line, i, kind), 3) for i in (1, 3)])

Station 3 leads on the first three measures. PageRank puts station 1
slightly ahead, **0.168 versus 0.157**. Every traveler who follows a
link from station 0 goes to 1. Neither neighbor of station 3 sends
it all its traffic.

Eigenvector centrality, Katz and PageRank can use ``strength``. To count total interaction directly,
request ``kind='strength'``. Two incident links with strengths 4 and 6
give 10. With that mapping the ``degree`` score divides 10 by 6,
so it can exceed one.

For the corresponding :ref:`link scores <standalone-helpers>`, a
**line graph** treats each link as a node and connects links that
share a station. Link 2–3 touches 1–2 and 3–4, so its degree is two.

Estimating the average on a larger network
-------------------------------------------

To estimate average vertex betweenness, count paths from a sample
of starting sites. How much accuracy do we give up? Try 30
of the 300 sites on a graph grown by preferential attachment.

.. code-block:: python

   from graph_tiger.graphs import graph_loader
   from graph_tiger.measures import run_measure

   G = graph_loader("BA", n=300, m=3, seed=17)
   metric = "average_vertex_betweenness"
   exact = run_measure(G, metric, raw=True)
   approximate = run_measure(G, metric, k=30, seed=17, raw=True)
   print(exact, approximate, abs(exact - approximate))

The three numbers give the full average, the estimate and their
absolute difference. In this run they are about 305, 295 and 10.
:doc:`Vary the sample <approximation>` to see how stable that gap is.

A single link can carry many trips because it connects
:doc:`two otherwise separate groups <communities>`.

.. rst-class:: practice

   **Practice**  :doc:`Identifying critical components <tutorial-importance>`
