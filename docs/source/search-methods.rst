.. _searching-for-an-intervention:

Optimization methods
====================

When the benefit of one change depends on another, the best individual
choices may make a poor combination. **Ranked selection** scores each
candidate once. **Greedy selection** updates the scores after each choice.
**Joint selection** scores whole sets of changes together.

Consider the line **0–1–2–3–4–5–6**. Assume one trip per pair.
We want to add two links to minimize **average distance**, the
total length of the 21 shortest trips divided by 21. On the original
line, six trips take one hop, five take two, and so on up to one
six-hop trip. That adds up to 56 hops.

The town has four proposals. Adding 0–5 alone brings the total down
to 42 hops. The other proposals, 0–4, 2–5 and 0–2, bring it down to
43, 44 and 51 respectively. Should we build the two that save the
most hops individually?

.. code-block:: python

   import math
   import networkx as nx
   from graph_tiger.optimization import optimize

   line = nx.path_graph(7)
   links = [(0, 2), (0, 4), (0, 5), (2, 5)]
   totals = {'ranked': 39, 'greedy': 38, 'joint': 37}
   for method in totals:
       plan = optimize(line, 'add_edge', 2, 'average_distance', 'minimize',
                       candidates=links, method=method, spend='exact')
       print(method, plan['actions'], round(plan['after'], 3))
       assert math.isclose(plan['after'], totals[method] / 21)

* **Ranked** builds 0–5 and 0–4. They help many of the same trips.
  Together they leave **39 hops**.
* **Greedy** builds 0–5 first. Now 0–4 saves only three more hops.
  Either 0–2 or 2–5 saves four, leaving **38 hops**.
* **Joint** tests all six pairs. The best pair, 0–4 and 2–5, leaves
  **37 hops**. It omits the best individual link altogether.

The code prints the mean per trip. Dividing the three totals by 21
gives 1.857, 1.810 and 1.762 hops. The joint choice saves two hops
across all 21 trips compared with the ranked choice. Whether that saving
justifies checking every pair depends on the number of proposals
and what a shorter trip is worth. The :doc:`six-site tree
<tutorial-choose>` shows how to compare the same methods when the
goal is algebraic connectivity.

.. _search-numerics:

.. _choosing-the-search-and-its-numerical-options:

Search methods and approximations
---------------------------------

The station example compares three ways to spend the same two-link
budget. To compare individual links, use ``ranked`` or ``greedy``.
To judge pairs together, use ``joint``. For a spectral objective,
check whether ``miobi`` or ``edgerewire`` supports your proposed edit.

Two techniques reduce the cost of scoring proposed edits. A **screen**
narrows the list of links to score in full. An **update** reuses a
calculation from before the last edit. The last three rows show which
objectives support each technique.

.. list-table:: Search combinations
   :name: search-combinations
   :class: support-table
   :header-rows: 1
   :widths: 26 38 36

   * - Method or option
     - Use with
     - Limits and interpretation
   * - ``ranked``, ``greedy``
     - Direct scoring on fixed graphs, cases or timelines, including
       custom scalar objectives and portfolios
     - Ranked orders the initial pool once. Greedy scores again after
       each accepted edit. Neither certifies the best set.
   * - ``joint``
     - Enumerate simultaneous sets or use ``solver='beam'``. Optional
       ``floors`` constrain each case's trial mean.
     - Only a completed exhaustive search can certify the best set in
       the supplied pool. Check ``metadata['optimal']``. Beam width
       limits partial sets.
   * - ``miobi``
     - Add or remove edges for ``natural_connectivity`` on up to 2,000
       nodes. No scenarios, metric options or additional screen.
     - The full-spectrum refresh and verification of up to five
       finalists follow the :ref:`documented variant <miobi-reproduction>`.
   * - ``edgerewire``
     - Connected graph, ``rewire_edge``, ``mode='degree_preserving'``,
       maximize ``algebraic_connectivity`` on the CPU
     - Uses its own proposals, connectivity check and verification.
       No custom pool, cases, reducers, metric options or largest-component
       projection.
   * - ``first_order`` screen
     - Greedy edge additions, removals or rewires for spectral radius,
       spectral gap, natural connectivity or algebraic connectivity
     - Up to 2,000 nodes. Set positive ``keep``. For the normalized gap,
       the estimate accounts for changes in both the gap and the leading
       eigenvalue. Ambiguous eigenspaces can lead to a full candidate scan.
   * - ``verify="exact"``
     - Recompute a :ref:`shortlist <verify-estimates>` with the full measure
       after ranking by a spectral or probe estimate
     - ``keep`` applies per greedy step, initial ranking or joint search
       layer. A discarded candidate precludes a claim of exact optimality.
   * - ``probes`` screen
     - Greedy edge additions on a connected CPU graph for effective
       resistance, spanning trees or log spanning trees
     - Use positive ``probes`` and ``keep``. The shortlist can miss the
       best candidate. Verify on a small exhaustive reference.
   * - ``low_rank`` update
     - Greedy CPU additions, removals or rewires for the same three
       resistance and tree objectives. Can follow probe screening.
     - Requires ``disconnected='by_measure'``. Check ``updates`` and
       ``fallbacks`` in the metadata. A direct check verifies the winner.

To try another intervention, use a simple Graph or DiGraph without
self-loops. Set the action to ``remove_node``,
``remove_edge``, ``add_edge``, ``rewire_edge``, ``protect_node``,
``protect_edge`` or ``portfolio``. A portfolio accepts explicit, costed
candidate dictionaries. See :ref:`costed-actions` for the action fields.

Enumeration and beam search
~~~~~~~~~~~~~~~~~~~~~~~~~~~

For joint selection, enumeration checks the feasible combinations within
the candidate pool. Beam search keeps only a limited number of partial
sets at each depth. Increasing ``beam_width`` may recover a missed
combination. Inspect ``metadata['optimal']``, the candidate restrictions
and skipped evaluations before making an optimality claim.

If two actions agree to numerical precision, compare their scores
before comparing their labels. Changing the order of tied candidates
can change which one is returned. Check the cost and feasibility of
both. Selection among tied optima is a separate question from whether
the search covered the whole candidate pool.

If the outage itself can change, choose how to :doc:`combine scenarios <scenarios>`.

.. rst-class:: practice

   **Practice**  :doc:`Optimizing robustness measures <tutorial-choose>` · :doc:`Optimizing under constraints <tutorial-investments>`
