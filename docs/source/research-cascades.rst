Cascading failures
==================

A redistribution model determines where traffic goes after a failure. An
overload rule determines what happens when the new traffic exceeds
capacity. Testing each rule separately helps explain why two cascade
models produce different outcomes.

Consider a diamond with two equally short routes between opposite
corners. For one trip between those corners, each intermediate site
starts with half a unit of through load. A reserve of 20% gives each
capacity 0.6. Losing one branch sends a full unit to the other. In
Motter–Lai that site fails on the next update. In Crucitti the site
remains available and its incident links become less efficient. This
one-trip calculation isolates the split before testing all pairs.

What fails after rerouting?
---------------------------

The two routing checks follow `Motter and Lai <https://arxiv.org/abs/cond-mat/0301086>`_ and
`Crucitti, Latora and Marchiori <https://arxiv.org/abs/cond-mat/0309141>`_.
Small graphs allow enumeration of every simple path and exact fractional
sharing between tied shortest routes. The hard-failure checks compare
newly failed sets. The soft model checks reciprocal distances, changing
link efficiencies and two ways to average over pairs. One uses
only surviving sites. The other keeps all original pairs and counts
a lost route as zero. Both are checked over three rounds.
These validate TIGER's synchronous rules. They do not reproduce the
authors' full network ensembles.

For local sharing, account for work awaiting transfer as well as work
already served or lost. Once no transfers are pending, surviving load
plus cumulative lost load equals the initial total. See :doc:`cascades` for the capacity definitions and :doc:`study-power` for a separate grid example.

From a source checkout, run the focused checks with

.. code-block:: console

   python -m pytest tests/reproduction/motter_lai tests/reproduction/crucitti
