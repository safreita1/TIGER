.. _showing-network-changes:

Network snapshots
=================

A **snapshot** records the network at one point in time. Keeping sites in
the same positions across panels lets you trace how routes change when a
link opens or closes.

.. _read-a-changing-network:

Comparing snapshots over time
-----------------------------

Start with five stations in a line. Choose one shortcut to minimize the
diameter, then close station 2 and repair it. The three entries in
``events`` correspond to panels 0, 1 and 2. Set ``trace='graph'`` to
keep the graph after each event for plotting. Use ``trace=True`` for
a smaller event log when you only need counts.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.optimization import optimize
   from graph_tiger.simulations import plot_timeline

   graph = nx.path_graph(5)
   plan = optimize(graph, 'add_edge', 1, 'diameter', 'minimize')
   events = [{'decision': 'initial'}, {'remove_nodes': [2]},
             {'actions': [{'repaired_nodes': [2]}]}]
   report = evaluate(graph, plan, scenarios={'timeline': events}, trace='graph')
   plot_timeline(report, 'recovery.pdf', steps=[0, 1, 2])
   plot_timeline(report, 'recovery.png', steps=[0, 1, 2])
   print('Saved the three snapshots in recovery.pdf and recovery.png')

.. figure:: _static/lessons/recovery.png
   :alt: A shortcut joins the ends of the path. Site 2 is missing in the middle panel and returns in the last panel.
   :align: center

   The shortcut 0–4 stays open throughout the closure and repair.
   The gray point in the middle panel marks the closed station.

The shortcut turns the line into a ring. Even with 2 closed, a
passenger at 1 can reach 3 via 1–0–4–3. Without the shortcut, the
middle panel would show two separate pairs. The final panel restores
the shorter route through 2.

All three events can happen at the same simulation time. Only an
``advance`` event moves the clock.
If you compared several scenarios or repeated a simulation, choose
which sequence to plot with ``case`` and ``trial``.

Reading the symbols
-------------------

In a timeline plot, gray marks a site that is absent at that event
but present at another. In a simulation snapshot a red cross marks
a failed site. Use the station label and position to follow it across
both kinds of plot.

Check for coincident coordinates before plotting. TIGER preserves
supplied positions, so overlapping sites can hide each other.
For dense graphs, read totals from the curve or state counts.

Snapshots and movies show the first run. A curve can average several
runs. For a cascade, larger circles indicate greater capacity and color
shows load relative to capacity. Crucitti frames omit routes whose
efficiency has dropped to zero. In an influence plot with many states,
the legend highlights the tracked state and groups the others together.

For infections or service loss, :doc:`track the changing state <process-plots>` as well as the links.

.. rst-class:: practice

   **Practice**  :doc:`Measuring network performance <tutorial-measure>` · :doc:`Comparing failures and attacks <tutorial-removals>` · :doc:`Comparing attack and defense strategies <tutorial-protection>` · :doc:`Scheduling interventions <tutorial-response>`
