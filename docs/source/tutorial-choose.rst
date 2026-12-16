Optimizing robustness measures
==============================

The best individual links can duplicate each other’s benefit. Compare a ranking made once, a ranking updated after each choice and an exhaustive search of the feasible sets.

.. rst-class:: lesson-start

About 15 minutes · Builds on :doc:`Algebraic connectivity <tutorial-spectra>`

.. _plan-02:

.. _choose-a-set-of-three-edges:

Choose three links to improve connectivity
------------------------------------------

Two plans can keep the same pairs connected yet leave different bottlenecks.
Give each search the same six-node tree and a budget of three links.
Of the 15 possible links, five already exist. Choosing three of the
remaining ten gives 10 × 9 × 8 / 6 = 120 sets because each set can be
listed in six orders. The objective
is algebraic connectivity, the second-smallest eigenvalue of the graph
Laplacian (the diagonal degree matrix minus the adjacency matrix).
A narrow cut between two groups tends to keep this score small.

After choosing the links, the script calculates mean inverse distance
to see how the new links affect trip lengths.
Which choices reinforce one another? In the figure, follow the dashed
links to see which new routes each method creates.

Run ``python 02_choose.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/02_choose.py
   :language: python

:download:`Download 02_choose.py <../../examples/02_choose.py>`

.. image:: _extra/plan-results/selection.svg
   :alt: Initial tree and dashed additions. Ranked and greedy reach 1 while joint enumeration reaches 2.

:download:`Comparison data <_extra/plan-results/selection.csv>`.
To regenerate the comparison, run
``python -m tests.experiments.optimization.plan_figures`` from the
checkout root. It writes ``selection.csv`` and ``selection.svg`` in
``docs/source/_extra/plan-results/``. The downloaded tutorial works
without the checkout.

Checking the result
-------------------

The recorded ranked and greedy choices both give algebraic connectivity 1 and joint
search gives 2. All three have average inverse distance near 0.767.
Why do the distances agree? Each chosen graph has eight direct
links. Its other seven pairs are two hops apart. The mean of the
reciprocals is (8 + 7/2) / 15 ≈ **0.767** in all three graphs,
even though the joint plan does more to connect weakly linked groups.

Use the joint search as the reference for this bounded pool. A tie in the objective need not give the same links. Evaluate ties using passenger service or another outcome of interest.

**Try it.** Set the objective to ``average_inverse_distance`` over the
same triples. Check that the best value is still about 0.767.
Remove the assertion about algebraic connectivity and look up
``algebraic_connectivity`` in each report. In the recorded run the
selected joint plan now scores 1 on that measure. The search has no reason to favor 2
when both plans give the same inverse distance.

**In the guide**  :doc:`optimize-measures` · :doc:`decisions` · :doc:`evaluation` · :doc:`search-methods`

**Applications**  :doc:`study-water` · :doc:`study-power`

**Next**  :doc:`Which endpoints can move? <tutorial-swaps>`
