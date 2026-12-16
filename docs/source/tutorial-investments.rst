Optimizing under constraints
============================

A **worst-case objective** ranks each plan by its performance under the
most damaging scenario for that plan. This is useful when a minimum level
of service must hold across all the scenarios you consider.

First choose one link to protect before you know which link will fail.
Then compare construction plans that must serve a minimum number of
passengers within a fixed budget.

.. rst-class:: lesson-start

About 20 minutes · Builds on :doc:`Budgeted selection <tutorial-choose>`

.. _plan-08:

.. _protect-against-alternative-outages:

Choose one link to protect against two possible outages
-------------------------------------------------------

On a line of four stations, either the middle link or the last link may
fail. You can protect one link. Which choice leaves the most connected
pairs in the worse of the two cases?

Protect the middle link and losing the last one leaves three stations
together, or three of the original six pairs. Protect the last link
and losing the middle one splits the line in half, leaving only two pairs.

The script then tests the chosen link against 50 randomly sampled
outages. Each draw can hit any of the three links, including 0–1,
which was absent from the selection cases. The mean can exceed the
worst case even though the protection stays the same.

Run ``python 08_protect.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/08_protect.py
   :language: python

:download:`Download 08_protect.py <../../examples/08_protect.py>`

The script protects 1–2. At worst three of the six pairs
can travel. Across the 50 new outages the average retention was
0.61. It rises above 0.5 because a hit on the protected link leaves
all six pairs connected.

.. _plan-10:

.. _buy-upgrades-under-a-cost-limit:

.. _balance-travel-time-and-capacity-on-a-budget:

Compare travel time and capacity on two routes
----------------------------------------------

When projects have different costs, a single budget can buy different
combinations of improvements. Here three credits buy either two seat
upgrades or one bypass. The objective is to serve as many passengers as
possible.

Give each link two weights. The ``distance`` role reads ``minutes`` to choose routes.
The ``capacity`` role reads ``seats`` to limit the passengers who can travel.
The trips request four seats from 0 to 2 and four from 1 to 3.
All three links initially take two minutes and have two seats.
Both four-minute paths use link 1–2, which has just two seats. The baseline
therefore serves only two passengers. Each candidate has a cost.
In a capacity action, the first two numbers identify the link and the
third gives the extra seats. Two more seats on 0–1 cost one credit,
and two on 1–2 cost two credits. The three-credit bypass takes one
minute and carries four people directly from 0 to 2. A plan must serve at least four passengers to qualify.

Start with exact enumeration, which checks all affordable combinations.
Then try beam search, which saves work by retaining only two partial plans
at each stage. The script tests the chosen plan under two changes, a
slower bypass and a closure of link 2–3 after construction.

Run ``python 10_portfolio.py`` in the same folder.

.. literalinclude:: ../../examples/10_portfolio.py
   :language: python

:download:`Download 10_portfolio.py <../../examples/10_portfolio.py>`

Checking the result
-------------------

Buying both upgrades raises the middle link to four seats, so each
group can send two passengers. Both searches choose the one-minute bypass. Four passengers travel
directly to 2, leaving both seats on 1–2 for passengers headed to 3.
Delivery rises from two to six. A five-minute bypass attracts nobody
because the original route takes only four minutes.

Closing 2–3 leaves four passengers able to reach 2 and nobody able
to reach 3. A service floor covers only the scenarios you included
when choosing the plan. To require service after a closure, include
that closure in the search.

**Try it.** Set ``floor = 7`` in ``10_portfolio.py``. No project within
budget serves seven. Enumeration reports ``infeasible`` because it
checked every affordable combination. Beam search reports
``incomplete`` because it can discard alternatives during the search.
Both return ``None`` for the selected score. Lower the floor to six
and check that both solvers again find the bypass.

**In the guide**  :doc:`additions` · :doc:`search-methods` · :doc:`scenarios` · :doc:`portfolios`

**Applications**  :doc:`study-roads` · :doc:`study-water`

**Next**  :doc:`When should the crew act? <tutorial-response>`
