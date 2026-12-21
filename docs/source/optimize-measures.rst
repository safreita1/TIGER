Optimizing robustness measures
==============================

**Optimizing robustness** means choosing feasible changes that best
preserve a specified measure of performance under disruption. When several
failures are possible, a plan that works well on average can still perform
poorly in the worst case.

To optimize average performance, weight each failure by its probability
and compare the resulting scores across plans.

Choosing two rail links
-----------------------

Seven stations lie on a single line, **A – B – C – D – E – F – G**.
You can build two of four proposed links before a closure. Suppose B, D
or F closes, each equally likely. Which two links keep the most pairs of
stations connected on average?

Each **scenario** closes one station. The **objective** is the
measure we want to improve. Use ``reachable_pairs`` to count how
many pairs of open stations have a route between them. Count each
pair once. We want to maximize the mean over the three closures.

* Closing B leaves A alone and five stations together. The group
  of five contributes 5 × 4 / 2 = **10 pairs**.
* Closing D leaves two groups of three. Each contributes three
  pairs, for a total of **6 pairs**.
* Closing F mirrors the first case, giving **10 pairs**.

Before construction, the mean is (10 + 6 + 10) / 3, about **8.67**.
At best, every pair of open stations can travel in every scenario.
That gives 6 × 5 / 2 = **15 pairs**.

A **joint search** tries all six ways to choose two of the four
proposals. Check the winning plan against a second requirement.
Can every trip be made in at most three hops? The **diameter** is
the longest shortest trip, so check its value in each scenario.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   line = nx.path_graph(list('ABCDEFG'))
   links = [('A', 'C'), ('A', 'E'), ('C', 'E'), ('E', 'G')]
   closures = [{'remove_nodes': [station]} for station in 'BDF']

   plan = tiger.optimize(line, 'add_edge', 2, candidates=links,
                         maximize='reachable_pairs', scenarios=closures,
                         aggregate='mean', method='joint', spend='exact')

   print(plan['actions'][0]['added'])
   print(f"Mean connected pairs rose from {plan['before']:.2f} to {plan['after']:.2f}")
   assert plan['after'] == 15

   report = tiger.evaluate(line, plan, metrics=['reachable_pairs', 'diameter'])
   for case in report['cases']:
       print(case['scores'])
       assert case['scores']['reachable_pairs'] == 15
   assert [case['scores']['diameter'] for case in report['cases']] == [3, 4, 3]

**A–E and E–G** raise the average from **8.67 to 15 connected pairs**.
A–E bypasses either B or D, and E–G bypasses F. TIGER stores both
links in one action under ``added``.

The diameters are **3, 4 and 3** for closures B, D and F, respectively.
When D closes, the shortest route from C to F is C–B–A–E–F. Everyone
can still travel, yet this four-hop trip violates the limit. Could another pair of links meet both requirements? E–G is the only
proposal that reconnects G when F closes. With that choice made, the
only remaining link that bypasses both B and D is A–E. To satisfy the
three-hop limit in every case, the railway needs a different proposal
or a larger budget.

.. _the-three-search-methods:

Ranked, greedy and joint search
-------------------------------

The railway has only six pairs of links to compare. With 100 proposed
links, the same budget gives 4,950 pairs. The search method determines
how many of those pairs TIGER needs to score.

* ``ranked`` scores individual actions once, then tries them in that order.
* ``greedy`` scores the remaining choices again after every accepted step.
* ``joint`` scores combinations of actions. If the search checks every
  feasible combination, it finds the best one for that list of candidates
  and those scenarios. With random simulations, the result applies to the
  trials you ran.

Use ``spend='exact'`` to require the full budget, even if gains plateau.
The default ``up_to`` permits an early stop. Supply ``candidates`` to limit
the search to a list of possible changes.

Connectivity constraints
------------------------

Constraints determine which plans are eligible. The objective ranks
those plans. With ``connectivity="require"``, the network must be connected
at the decision, even when the budget allows doing nothing.

Connecting two separate groups requires at least one link. Once they
are connected, every pair of nodes in an undirected network can reach
each other. If the objective is ``reachable_pairs``, every link between
the groups gives the same score.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.Graph([(0, 1), (2, 3)])
   plan = tiger.optimize(graph, "add_edge", 1, maximize="reachable_pairs",
                         connectivity="require")
   assert plan["feasible"] and plan["spent"] == 1
   assert plan["before"] == 2 and plan["after"] == 6

Even if we minimize the number of reachable pairs, the answer is still
six. Leaving the two groups separate would violate the constraint.
For this unrestricted search TIGER connects the groups directly and
checks the result. A distance objective would still require comparing
routes.

Check ``plan["feasible"]`` before using a result. ``True`` means the plan
meets the constraints. ``False`` means TIGER proved that no plan fits.
``None`` means the search ended without finding a plan or ruling one out.
See :ref:`optimization-entry` for the search limits and return values.

.. _edge-monotonicity:

Monotonicity and budget constraints
-----------------------------------

When the original network meets the constraints, an optional budget
lets the optimizer keep it unchanged. For some scores, the direction of
an edge edit alone tells us that no edit can improve the score. This
property is called **monotonicity**.

For example, adding an edge of positive conductance increases or preserves
the ordinary Laplacian’s second eigenvalue, **algebraic connectivity**.
The new edge adds a nonnegative term to the energy of every possible
assignment of values to the nodes. Removing an edge reverses that change.
If the goal is to maximize algebraic connectivity, removing edges can
at best preserve the original score.

On a square with one diagonal, removing the diagonal preserves algebraic
connectivity at 2. Removing a side lowers it to 1. The spending rule
determines which question the optimizer answers.

* ``spend="up_to"`` asks whether a removal can improve the score. TIGER
  issues an ``OptimizationWarning`` and returns the unchanged graph’s
  score with an empty plan. No candidate scores are needed.
* ``spend="exact"`` requires a removal. TIGER searches for the edge whose
  removal leaves the highest score.

.. code-block:: python

   import networkx as nx
   import graph_tiger as tiger

   square = nx.cycle_graph(4)
   square.add_edge(0, 2)
   plan = tiger.optimize(square, "remove_edge", 1, maximize="algebraic_connectivity",
                         spend="exact")
   assert plan["actions"][0]["removed"] == [(0, 2)]
   assert round(plan["after"], 8) == 2

The edge monotonicity column in the :doc:`measure tables <robustness>`
describes single-edge additions with fixed nodes and existing weights.
For example, an added edge preserves every existing path and spanning
tree. Effective resistance can only fall or stay the same.

The shortcut applies to known exact scores on the original graph.
The normalized Laplacian changes the degree scaling when an edge changes,
so its second eigenvalue can move either way. TIGER also skips this
shortcut for rewiring, custom objectives, outages, process events and
performance floors. A decision on its own leaves the network unchanged. A plateau during a greedy search alone does not prove
that no combination of edits can help.

See :doc:`network-design` for ways to account for prices, feasibility
constraints and uncertainty. To screen a large candidate set before
evaluating it, see :doc:`acceleration`.

A structural improvement is immediate. To see how it affects an outbreak or overload, :doc:`follow the process over time <processes>`.

.. rst-class:: practice

   **Practice**  :doc:`Optimizing robustness measures <tutorial-choose>`
