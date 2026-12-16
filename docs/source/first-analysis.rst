.. _a-first-network-analysis:

Analyzing a network
===================

A **path** connects two nodes through a sequence of links. Two nodes
are **reachable** from one another if such a path exists.
Removing one node can break paths between other nodes that remain in the
network. Counting reachable pairs tells us how much access survives.

On the rail line **0 — 1 — 2 — 3**, each station can reach three others.
Counting each trip and its reverse once gives 4 × 3 / 2 = 6 pairs. Closing
station 1 also cuts off station 0 from the rest of the line.

Represent the stations as nodes and the direct rail links as edges.
NetworkX builds this line with ``nx.path_graph(4)``. Use TIGER’s
``evaluate`` to count the reachable pairs and calculate what fraction of
the original six remain connected.

The first call measures the line as it stands. The second describes the
closure in ``scenarios``. Both return a report with a ``scores`` dictionary,
leaving the original graph unchanged.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   rail = nx.path_graph(4)
   scores = ['reachable_pairs', 'reachable_pair_retention']
   before = evaluate(rail, metrics=scores)
   after = evaluate(rail, metrics=scores, scenarios={'remove_nodes': [1]})
   print(before['scores'], after['scores'])
   assert before['scores']['reachable_pairs'] == 6
   assert after['scores']['reachable_pair_retention'] == 1 / 6

.. figure:: _static/lessons/stations.svg
   :alt: Four stations on a line. After station 1 closes, only 2 and 3 remain linked.
   :align: center

   Station 0 stays open but has no neighbor. Keeping it in the drawing makes that loss visible.

The only remaining trip is between stations 2 and 3. The count falls
from six to one, so retention is one sixth. Among the three open
stations, there are only three possible pairs. The same trip accounts
for :ref:`one third of those pairs <plan-01>`.

The location of the closure matters. Closing station 0 leaves all three
other stations connected, so three of the original six pairs can still
travel. To compare the two closures, change ``[1]`` to ``[0]`` in the
scenario and the expected fraction in the last assertion to ``3 / 6``.

The next step is to :doc:`load a network <network-inputs>` and check which sites it includes.

.. rst-class:: practice

   **Practice**  :doc:`Exploring a network <tutorial-explore>` · :doc:`Measuring network performance <tutorial-measure>`
