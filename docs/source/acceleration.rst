Accelerating optimization
=========================

Optimization often spends most of its time scoring similar versions of the
same graph. You can reduce the number of candidates scored in full or
reuse calculations that the candidates share.

Screening and low-rank updates
------------------------------

A **screen** uses an estimate to select candidates for closer study. For
example, rank 100 proposed links and keep the five most promising.
Recomputing their scores exactly can tell us which of those five is best.
A better link could still be among the 95 set aside. In :ref:`a smaller
example <plan-07>`, keeping three of ten proposals drops the best link.

A **low-rank update** changes how we calculate each score. Adding
one link changes just four entries in the graph Laplacian, two
degrees and two neighbor entries. TIGER can reuse its work on the
original matrix to score that change. Used alone, this shortcut
keeps all 100 proposals in the comparison. The
:ref:`spectral comparison <plan-12>` uses both techniques together.

Use ``numerics`` to control how the search compares candidates.
For example, a first-order screen predicts the gain from each link
using the current eigenvectors. :ref:`Random probes <resistance-probes>`
estimate resistance by testing the response to many random inputs.

* To compare candidates with a :ref:`trace estimate <trace-estimators>`
  and check the best five with the full measure, set
  ``numerics={'verify': 'exact', 'keep': 5}``. This also works with
  scenarios. See :ref:`the shortlist example <verify-estimates>`.
* To check the five most promising first-order predictions directly,
  set ``numerics={'screen': {'method': 'first_order', 'keep': 5}}``.
* To rank links with 32 probes and score five finalists with a
  low-rank update, set ``numerics={'screen': {'method': 'probes',
  'probes': 32, 'keep': 5}, 'update': 'low_rank'}``.

The :ref:`search table <search-combinations>` lists the supported
objectives. The first-order and probe screens and low-rank updates require a search without
scenarios. To test the selected plan under outages, pass it to
``evaluate`` with the outage scenarios.

Changing ``k`` in ``measure_options`` can change the objective itself.
For betweenness, ``k`` counts sampled sources. In a betweenness attack,
``approx`` counts sources and ``k`` counts targets. For alternative
paths, ``k`` limits routes per pair and ``q`` limits pairs.
See :doc:`approximation` for comparisons with full scores.

Checking an update against a full calculation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To check a low-rank update, compare it with direct scoring on exactly the
same candidates. This isolates the numerical calculation from any
screening rule.

Consider three proposed links on a six-site line. Which one reduces
effective resistance the most? Run the search once with each method.

.. code-block:: python

   import math
   import networkx as nx
   from graph_tiger.optimization import optimize

   graph = nx.path_graph(6)
   choices = [(0, 2), (0, 5), (2, 4)]
   values = []
   for numerics in [{}, {'update': 'low_rank'}]:
       plan = optimize(graph, 'add_edge', 1, 'effective_resistance', 'minimize',
                       method='greedy', candidates=choices, numerics=numerics)
       print(plan['actions'], plan['after'])
       values.append(plan['after'])
   assert math.isclose(*values)

Both searches connect 0 to 5. On the line, resistances add along
the only route for each pair. Their sum is 5 × 1 + 4 × 2 + 3 × 3
+ 2 × 4 + 5 = **35**. Closing the ring cuts it to **17.5**.
The assertion compares the two
scores within floating-point tolerance. Check the printed actions as
well, since two different links can sometimes tie.

For effective resistance and spanning trees, the update reuses a factorization of the grounded
Laplacian, the matrix obtained by removing one row and its matching
column. TIGER then checks the leading candidate directly. If the
factorization fails, the residual is invalid or the scores disagree,
it scores the candidates directly. Inspect ``metadata['updates']``
and ``metadata['fallbacks']`` to see which calculation ran.

When comparing :ref:`normalized scores <measure-normalization>`, keep
the same reference for every candidate. For example, supply a common
``weight_bound`` for natural connectivity with mapped strengths. For
the logarithm of the weighted spanning-tree count, keep ``weight_unit``
fixed. TIGER validates the intact graph and proposed weights before
screening and verifies the winner in the requested units.

.. _accuracy-and-historical-comparisons:

.. _comparisons-with-published-results:

Screening additions, removals and swaps
---------------------------------------

The objective determines which spectral information helps to rank
edits. Natural connectivity depends on every adjacency eigenvalue.
Algebraic connectivity depends on one Laplacian eigenvalue.

* **Natural connectivity.** For a single link addition or removal,
  ``method='miobi'`` estimates the change in every adjacency eigenvalue.
  It ranks edits by the resulting natural connectivity, checks up to
  five directly and refreshes the spectrum after each decision. See
  :ref:`how TIGER differs from the published MIOBI experiments
  <miobi-reproduction>`, including the unresolved Oregon-I result.
* **Algebraic connectivity.** For degree-preserving swaps,
  ``method='edgerewire'`` uses a Fiedler vector, an eigenvector for
  the second-smallest Laplacian eigenvalue. If that eigenvalue is
  repeated, the ranking depends on the choice of vector. Use direct
  greedy search in that case. If an accepted swap produces a repeated
  eigenvalue, TIGER keeps the swap and reports ``repeated_fiedler``
  when budget remains. See the :doc:`EdgeRewire comparison
  <research-edgerewire>` for the selection rule and its validation.

Even when a ranking avoids scoring every swap, the number of pairs
it examines can still grow with the square of the number of links. Dense
screening and the MIOBI variant support up to 2,000 sites. For larger
searches, :doc:`restrict the candidates <search-methods>` before raising
the default limit of 100,000 evaluations.

When a response depends on detecting a disruption, :doc:`monitor placement
<monitoring>` affects how much time remains to act.

.. rst-class:: practice

   **Practice**  :doc:`Rewiring networks <tutorial-swaps>` · :doc:`Accelerating calculations <tutorial-estimates>`
