.. _a-first-network-analysis:

Analyzing a network
===================

Four stations lie on a line, **0 — 1 — 2 — 3**. Each station
can reach three others. Counting a trip and its reverse once gives
4 × 3 / 2 = 6 pairs. Close station 1. Which pair can still travel?

NetworkX calls the stations **nodes** and their connections **edges**.
``nx.path_graph(4)`` builds the line above. Ask ``evaluate`` for two
numbers, the count of reachable pairs and the fraction of the original
reachable pairs that remain connected.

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
for :doc:`one third of those pairs <reachability>`.

Try closing station 0 instead. Change ``[1]`` to ``[0]`` in the scenario
and the expected fraction in the last assertion to ``3 / 6``. All three
remaining stations can reach one another.

The next step is to :doc:`load a network <network-inputs>` and check which sites it includes.

.. rst-class:: practice

   **Practice**  :doc:`Exploring a network <tutorial-explore>` · :doc:`Measuring network performance <tutorial-measure>`
