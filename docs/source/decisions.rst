.. _formulating-an-intervention:

Intervention planning
=====================

An intervention can use only the information available when the decision
is made. Choosing a plan after seeing the damage can overstate the
protection achievable in advance.

For example, a crew choosing which junction to protect before a storm must
account for several possible failures. A crew dispatched afterward can
repair the junction that actually failed.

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

On the line 0–1–2–3, an attack targets station 1. A defender can protect
either station 1 or station 2 before the attack. The score is the number
of original station pairs that remain connected.

.. code-block:: python

   import networkx as nx
   from graph_tiger.optimization import optimize

   graph = nx.path_graph(4)
   plan = optimize(graph, 'protect_node', 1, 'reachable_pairs', 'maximize',
                   scenarios={'remove_nodes': [1]}, candidates=[1, 2])
   print(plan['actions'], plan['after'])
   assert plan['spent'] == 1 and plan['after'] == 6

Protecting station 1 blocks the closure and preserves all six pairs.
Protecting station 2 leaves only 2–3 connected. This comparison assumes
the defender knows the target. If either middle station might close,
evaluate each choice under :doc:`both scenarios <scenarios>`.

On a larger network, testing every group of three sites can require
thousands of comparisons. One alternative is to rank the sites first. The
next example compares :doc:`NetShield with random protection <defenses>`
under the same budget of three protected sites and eight attack attempts.

.. rst-class:: practice

   **Practice**  :doc:`Comparing attack and defense strategies <tutorial-protection>` · :doc:`Optimizing robustness measures <tutorial-choose>`
