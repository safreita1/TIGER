.. _formulating-an-intervention:

Intervention planning
=====================

Before a storm, a crew could protect a junction. After the storm,
they could instead repair whichever link actually failed. A plan selected
with advance knowledge of the damage has an advantage that a real crew
might never have.

What can the planner know?
--------------------------

List candidate actions first. A decision slot marks the point in a timeline
where TIGER applies the plan. Give that slot the same name in every
scenario when the planner must commit to one choice in advance. For decisions
based on damage actually observed, introduce a separate response
:doc:`policy <monitoring>` after that observation.

Count the resource the decision consumes. A one-for-one replacement
retires one link and builds another. A degree-preserving swap replaces
two links. For projects with different prices, use a cost budget.

What must survive an edit?
--------------------------

With ``connectivity='preserve'`` previously connected survivors must
remain connected after the complete action. Use ``'require'`` for one
connected graph and ``'allow'`` when splits are permitted. A later
outage can still split the network. The ``disconnected`` argument
governs how the measurement handles that split.

On the line 0–1–2–3, suppose we know station 1 will be targeted. The
budget buys protection for station 1 or 2 before the attack. Count
how many of the six original pairs can still travel.

.. code-block:: python

   import networkx as nx
   from graph_tiger.optimization import optimize

   graph = nx.path_graph(4)
   plan = optimize(graph, 'protect_node', 1, 'reachable_pairs', 'maximize',
                   scenarios={'remove_nodes': [1]}, candidates=[1, 2])
   print(plan['actions'], plan['after'])
   assert plan['spent'] == 1 and plan['after'] == 6

Protecting 1 blocks the closure and preserves all six pairs.
Protecting 2 leaves only 2–3 connected. Knowing the target makes
the choice easy. If either middle station might close, compare
:doc:`both scenarios <scenarios>` before choosing.

On a larger network, checking every group of three sites can take
thousands of comparisons. Can a ranking help us choose? Compare
:doc:`three sites chosen by NetShield with three chosen at random <defenses>`
under the same eight attack attempts.

.. rst-class:: practice

   **Practice**  :doc:`Comparing attack and defense strategies <tutorial-protection>` · :doc:`Optimizing robustness measures <tutorial-choose>`
