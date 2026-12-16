Connectivity and reachability
=============================

If three of four stations are open, can passengers still make
three quarters of their trips? Start with one trip per pair on
the line **0–1–2–3**. Close station 1. Station 0 is open but
isolated. Only stations 2 and 3 can reach one another.

**Reachability** asks whether a route exists for a particular pair.
It is 1 for 2–3 and 0 for 0–3. A **connected** network has a route
between every pair. A single isolated station makes the network
disconnected, even if every other station can reach every other one.

Count stations and pairs separately. The **operating fraction**
(``operating_fraction``) is the share of original stations still open,
or 3/4. The **reachable pair count** (``reachable_pairs``) is just 1.
To express that count as a fraction, first decide which pairs to include.

.. _structural-scores:

.. _choosing-a-population-and-a-structural-score:

Which nodes count after a failure?
----------------------------------

Among the three open stations there are three possible pairs.
Counting all four original stations gives six. The same surviving
trip therefore represents 1/3 of the pairs still present and 1/6
of all original pairs. Three quarters of the stations are open,
yet only one of the six original trips is possible.

What if some pairs never had a route? Start with **two separate lines**,
0–1 and 2–3. Two trips are requested between 0 and 1 and one between
2 and 3. Close station 3. Only 0–1 remains connected.

Choose the denominator that matches the question. A station operator
might count all possible journeys. A passenger survey can instead
give each requested trip one vote.

.. list-table::
   :class: support-table
   :header-rows: 1
   :widths: 37 39 24

   * - Question
     - Measure
     - After station 3 closes
   * - What share of pairs among the open stations can travel?
     - ``reachable_pair_fraction``
     - 1 of 3 pairs among open stations
   * - What share of all original pairs can travel now?
     - ``reference_pair_fraction``
     - 1 of 6 original pairs
   * - What share of the pairs that had a route still have one?
     - ``reachable_pair_retention``
     - 1 of 2 previously connected pairs
   * - What share of requested trips is still possible?
     - ``specified_pair_reachability``
     - 2 of 3 requested trips

Keep both lines in the comparison with the default setting,
``disconnected='by_measure'``. Each triple in ``pairs`` gives the
two endpoints and the number of trips requested between them.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   graph = nx.Graph([(0, 1), (2, 3)])
   pairs = [(0, 1, 2), (2, 3, 1)]
   names = ['reachable_pair_fraction', 'reference_pair_fraction',
            'reachable_pair_retention', 'specified_pair_reachability']
   result = evaluate(graph, metrics=names, scenarios={'remove_nodes': [3]},
                     measure_options={'specified_pair_reachability': {'pairs': pairs}})
   for name in names:
       print(name, result['scores'][name])
   assert [result['scores'][name] for name in names] == [1/3, 1/6, 1/2, 2/3]

Only half of the previously connected pairs can still travel.
That one pair accounts for two thirds of the requests.

What counts as an improvement?
------------------------------

Reopen station 3 and return to the two separate lines. Now build
link 1–2. Four pairs gain a route. **Pair retention** stays at 1
because both original pairs could travel before and still can.

To include the new trips as well as their lengths, give a pair at
distance :math:`d` a score of :math:`1/d` and an unreachable pair zero.
Two measures divide the new sum by the original sum. They differ
in which pairs enter the numerator.

* ``retained_efficiency`` follows only pairs that originally had a
  route. Both still take one hop, so the ratio is 2/2 = 1.
* ``reference_efficiency_ratio`` includes all pairs of original
  stations. There are now three one-hop trips, two two-hop trips
  and one three-hop trip. The ratio is (3 + 2 × 1/2 + 1/3) / 2,
  or about **2.17**.

A ratio above one means the network provides more service on that
scale. Both ratios are undefined if the original sum is zero. A new
station can carry a trip without becoming an endpoint in this count.

How many failures can a route tolerate?
---------------------------------------

The new link joins the lines, but losing it would separate them
again. A **bridge** is a link whose removal increases the number of
components. An **articulation point** is a station whose removal
does the same. The line has three bridges and two articulation
points, stations 1 and 2.

Close the ring by adding 0–3. Can a single failure still split it?

* **Edge connectivity** is the fewest links whose removal disconnects
  the network. One broken link leaves a line. Removing two opposite
  links leaves two separate pairs, so the ring scores 2.
* **Node connectivity** counts stations instead. Removing one station
  leaves a connected line. Removing opposite stations 1 and 3 isolates
  0 and 2, so this score is also 2.

For a specific trip, count **disjoint paths**. The routes 0–1–2 and
0–3–2 share no intermediate station (``kind='vertex'``) and no link
(``kind='edge'``). The endpoints must stay open for the trip to be possible.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.structure import disjoint_paths

   metrics = ['bridges', 'articulation_points', 'edge_connectivity', 'node_connectivity']
   for graph in [nx.path_graph(4), nx.cycle_graph(4)]:
       print(evaluate(graph, metrics=metrics)['scores'])
       print('Routes from 0 to 2', disjoint_paths(graph, 0, 2, kind='vertex'))

Closing the ring removes all three bridges and both articulation
points. It also gives passengers a second route from 0 to 2.
:doc:`How much longer would that route take? <distances>`

.. rst-class:: practice

   **Practice**  :doc:`Measuring network performance <tutorial-measure>` · :doc:`Identifying critical components <tutorial-importance>`
