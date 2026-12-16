Rewiring networks
=================

Can a network gain a better route without buying more links?
Compare three ways of moving the same number of links. The key
difference is which endpoints are allowed to change.

.. rst-class:: lesson-start

About 15 minutes · Builds on :doc:`Evaluating edits <tutorial-choose>`

.. _plan-03:

.. _pay-for-complete-rewires:

Compare edge rewiring rules
---------------------------

Suppose every new link must replace an old one. A **replacement** removes
one link and adds a previously missing link. A **fixed-endpoint**
replacement keeps one endpoint, such as moving link A–B to A–C.
A **degree-preserving** swap reconnects two links with four distinct
endpoints. For example, A–B and C–D can become A–C and B–D if both new
links are available. Each site keeps its original number of links.
Two replacement units buy two single edits or one complete swap.

Predict the last score before running the script. The eight-site path
has two ends of degree one and six internal sites of degree two.
Keeping these degrees and requiring connectivity leaves only another
path. The site order can change, but algebraic connectivity stays the
same. Here ``spend='exact'`` requires the swap even without a gain.
For a network where a swap can help, see :ref:`the next example <plan-09>`.

Run ``python 03_rewire.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/03_rewire.py
   :language: python

:download:`Download 03_rewire.py <../../examples/03_rewire.py>`

.. _plan-09:

.. _verify-a-spectral-change:

.. _verify-a-degree-preserving-swap-with-edgerewire:

Degree-preserving swaps with EdgeRewire
---------------------------------------

In the first example, swapping two edges used two units of the budget.
With ``budget_unit='swaps'``, the same exchange costs one unit.

Start with ten sites on a line from 0 through 9. Add four short links
near the ends, 0–2, 1–3, 6–8 and 7–9. Now each end has several routes
but every trip between the two halves still passes through 4–5.
Could one swap create a second crossing?

EdgeRewire looks for ways to connect weakly linked groups while
preserving each node's degree. It ranks proposals using the Fiedler
vector, an eigenvector associated with algebraic connectivity. TIGER
uses the coupled ordering described by Chan and Akoglu.

Within each ranked group, TIGER checks possible reconnections in a
fixed order. It accepts the first swap that keeps the graph connected
and raises algebraic connectivity by more than 1e-10. It then recomputes
the Fiedler vector. A later swap might have produced a larger gain.
The metadata reports both the estimate used for ranking and the
measured change after the swap.

Run ``python 09_verified_swaps.py`` in the same folder.

.. literalinclude:: ../../examples/09_verified_swaps.py
   :language: python

:download:`Download 09_verified_swaps.py <../../examples/09_verified_swaps.py>`

Checking the result
-------------------

On the eight-site path, both unrestricted and fixed-endpoint edits
raise algebraic connectivity from about 0.152 to 0.382. The swap
leaves the score at 0.152, as predicted.

On the ten-site example, the predicted gain is about 1.113 and the
verified gain is about 0.563. Look at the selected links. Replacing
0–1 and 7–9 with 0–9 and 1–7 gives the two halves two new crossings
in addition to 4–5. Each endpoint trades one neighbor for another.
The seeded random swap gains about 0.042.
Both preserve all degrees. To estimate a typical random gain, vary
the seed in ``graph_loader`` alone. Check connectivity on each draw
to keep the comparison within the same constraint.

One degree-preserving swap changes two links. Check degrees as well as the objective, since an improved score alone cannot confirm the constraint.

**Try it.** Compare the two budget conventions. In ``03_rewire.py``,
inspect the degree-preserving action purchased with two replacements.
In ``09_verified_swaps.py`` the budget is one swap. In each action,
check that the removed links have four distinct endpoints and each
endpoint appears once among the additions.

**In the guide**  :doc:`rewiring` · :doc:`acceleration` · :doc:`generating-networks`

**Applications**  :doc:`study-internet`

**Next**  :doc:`Which project survives an outage? <tutorial-investments>`
