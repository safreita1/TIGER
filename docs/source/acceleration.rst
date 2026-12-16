Accelerating optimization
=========================

Suppose a town has 100 proposals for one new link. Computing all
the eigenvalues for each proposal may take longer than the town can
wait. Can we check just five links in detail? Could we check all
100 without repeating most of the calculation?

Screening and low-rank updates
------------------------------

A **screen** ranks all 100 proposals by an estimate and keeps
the five most promising. Verifying those five gives accurate scores
for the finalists. The best link could still be among the 95 set aside.
In :ref:`a smaller example <plan-07>`, keeping three of ten proposals
drops the best link.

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

* To check the five most promising first-order predictions directly,
  set ``numerics={'screen': {'method': 'first_order', 'keep': 5}}``.
* To rank links with 32 probes and score five finalists with a
  low-rank update, set ``numerics={'screen': {'method': 'probes',
  'probes': 32, 'keep': 5}, 'update': 'low_rank'}``.

The :ref:`search table <search-combinations>` lists the supported
objectives. These screens and updates require a search without
scenarios. To test the selected plan under outages, pass it to
``evaluate`` with the outage scenarios.

Changing ``k`` in ``measure_options`` can change the objective itself.
For betweenness, ``k`` counts sampled sources. In a betweenness attack,
``approx`` counts sources and ``k`` counts targets. For alternative
paths, ``k`` limits routes per pair and ``q`` limits pairs.
See :doc:`approximation` for comparisons with full scores.

Checking an update against a full calculation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Suppose three links are available on a six-site line. Which one
reduces total effective resistance the most? Run the same search
twice, first with direct scores and then with a low-rank update.
Keeping the three candidates fixed lets us check the calculation
independently of any screening rule.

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

Comparisons with published results
----------------------------------

Two algorithms can give the same score to a link but choose different
links to test. To reproduce a published result, check how the authors
selected candidates, built the graph and calculated the score.

To optimize natural connectivity by adding or removing edges, the ``miobi`` method uses a variant of the
`MIOBI study <https://www.andrew.cmu.edu/user/lakoglu/pubs/14-sdm-miobi.pdf>`_.
For each proposed addition or removal, it estimates the new eigenvalues,
ranks the proposals by their log-sum-exp, checks up to five directly and
refreshes all modes at each decision. Use the separate experiment scripts
to compare the historical retained-mode statistic. The full score in
TIGER uses the graph order in its normalization. See the
:ref:`MIOBI comparison <miobi-reproduction>` for the differences from the released code
and the unresolved discrepancy in Table 3.

The verified ``edgerewire`` search adapts
`Chan and Akoglu's ordering <https://www.andrew.cmu.edu/user/lakoglu/pubs/16-DAMI-PKDD-rewiring.pdf>`_.
Its degree-preserving swaps aim to raise algebraic connectivity.
The search ranks proposals using a Fiedler vector, an eigenvector for
the second-smallest Laplacian eigenvalue. If that eigenvalue is
repeated, the direction is ambiguous. Start with a simple eigenvalue
or use direct greedy search. If an accepted swap produces a repeated
eigenvalue, TIGER keeps the swap and reports ``repeated_fiedler``
when budget remains.

Even when a ranking avoids scoring every swap, the number of pairs
it examines can still grow with the square of the number of links. Dense
screening and the MIOBI variant support up to 2,000 sites. For larger
searches, :doc:`restrict the candidates <search-methods>` before raising
the default limit of 100,000 evaluations.

A faster search can leave more time to respond after a disruption.
How long does it take to :doc:`detect the disruption <monitoring>` in the first place?

.. rst-class:: practice

   **Practice**  :doc:`Rewiring networks <tutorial-swaps>` · :doc:`Accelerating calculations <tutorial-estimates>`
