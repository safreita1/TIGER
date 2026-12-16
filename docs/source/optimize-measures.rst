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
   from graph_tiger.optimization import optimize
   from graph_tiger.evaluation import evaluate

   line = nx.path_graph(list('ABCDEFG'))
   links = [('A', 'C'), ('A', 'E'), ('C', 'E'), ('E', 'G')]
   closures = [{'remove_nodes': [station]} for station in 'BDF']

   plan = optimize(line, action='add_edge', budget=2, candidates=links,
                   objective='reachable_pairs', direction='maximize',
                   scenarios=closures, aggregate='mean',
                   method='joint', spend='exact')

   print(plan['actions'][0]['added'])
   print(f"Mean connected pairs rose from {plan['before']:.2f} to {plan['after']:.2f}")
   assert plan['after'] == 15

   report = evaluate(line, plan, metrics=['reachable_pairs', 'diameter'],
                     scenarios=closures, aggregate='mean')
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
The default ``up_to`` permits an early stop. Check ``spent``, ``remaining`` and
``stop_reason`` before comparing results. Infeasible or incomplete spending
can change a comparison. Supply ``candidates`` to bound large searches.

See :doc:`network-design` for ways to account for prices, feasibility
constraints and uncertainty. To screen a large candidate set before
evaluating it, see :doc:`acceleration`.

A structural improvement is immediate. To see how it affects an outbreak or overload, :doc:`follow the process over time <processes>`.

.. rst-class:: practice

   **Practice**  :doc:`Optimizing robustness measures <tutorial-choose>`
