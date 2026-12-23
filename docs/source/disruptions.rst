.. _evaluating-disruption:

Measuring network damage
========================

The damage from a disruption depends on which nodes or edges fail and how
the network connects the survivors. To isolate the effect of location,
compare disruptions of equal size against the same intact network.

Reading a damage curve
----------------------

A **damage curve** records how much service remains as losses
accumulate. Start with the intact network. Here the horizontal
axis counts stations closed. The vertical axis counts pairs that
can still travel, out of the original 5 × 4 / 2 = 10 pairs.

On the line 0–1–2–3–4, compare losing stations 2 and 1 with losing
stations 0 and 4. Here no station is protected. Each row gives the
number of removals so far and the number of pairs still connected.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate

   graph = nx.path_graph(5)
   for order in [[2, 1], [0, 4]]:
       for count in range(3):
           case = {'remove_nodes': order[:count]}
           print(count, evaluate(graph, metrics='reachable_pairs', scenarios=case)['scores'])

The two curves start at ten pairs. Removing the center leaves two
pairs, whereas losing the endpoint leaves six. After both removals,
the first sequence leaves only the pair 3–4. The second leaves three
connected sites and therefore three pairs. The middle closure alone
interrupts **eight trips** and the endpoint closure interrupts
**four**, a difference of four trips.

What belongs on the horizontal axis?
-------------------------------------

Counting attempts measures what a defense prevents. Counting actual
closures compares damage after the same number of losses.

Suppose a barrier prevents one of three attempted closures. At three
**attempts**, the protected line has lost two stations and the
unprotected line has lost three. That comparison measures the benefit
of the barrier. At three **successful closures**, both lines have lost
the same number of stations. Now the comparison asks which locations
matter most. Use the same counting rule for both curves.

An immediate loss and a delayed loss can give the same final point.
Suppose service falls from ten trips per round to six. Five rounds
at six cost twenty trips. If the fall happens only in the last round,
it costs four. Record both the observation horizon and the time of the
initiating event.

A :doc:`random baseline <failures>` shows how much the choice of sites matters.

.. rst-class:: practice

   **Practice**  :doc:`Comparing failures and attacks <tutorial-removals>`
