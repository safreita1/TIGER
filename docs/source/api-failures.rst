Failure sampling API
====================

Failure sampling generates disruption scenarios under a specified
probability model. Reusing the same scenarios isolates the effect of the
plan from variation in the outages. For a worked example with mapped
locations see :doc:`tutorial-exposure`.

.. _failure-options:

Failure samples
---------------

Pass the original NetworkX graph to ``sample_failures``. Prepared
snapshots are for :doc:`repeated simulations <api-simulations>`.
Choose one sampling rule. Use ``count`` for
a fixed number of outages, ``probability`` for independent failures
or ``regimes`` to draw a shared risk level for each trial.

For different probabilities per node, supply a list in graph order.
If ``risk`` maps node labels to probabilities, use
``probability=[risk[v] for v in graph]``. The same ordering applies to
``weights``. For grouped failures, supply one value per group in group order.

For a :doc:`geographic outage <hazards>`, supply ``positions`` for
every site. Add ``centers`` with either a ``radius`` or a distance
function (``hazard``), or give a ``polygon`` on its own. Use the same
coordinate units throughout. With ``edge_location="route"``, a link
is exposed if any part of its route touches or enters the disk.
A radius of zero includes a route that passes through the center.
Reversing the route leaves its exposure unchanged.

For individual links, set ``asset="edge"``. A mapped ``probability`` gives
each link its own independent chance of failure. With a fixed ``count``,
a mapped ``strength`` instead gives the relative weights for sampling
that many links without replacement.

With ``asset="both"``, each draw contains ``remove_nodes`` and
``remove_edges``. Pass the list to ``scenarios`` or insert one draw
as an event on a :doc:`timeline <timelines>`. Put any scenario weight
on the enclosing scenario.

.. py:module:: graph_tiger.failures

.. tiger-api::

   graph_tiger.failures.nearby_groups
   graph_tiger.failures.sample_failures

A group budget counts groups. For example, if the two selected groups
are ``[0, 1]`` and ``[1, 2]``, three sites fail. Site 1 belongs to
both groups and fails once. To compare two plans, reuse the same
outages for each. With five sampled outages and three process trials
per outage, each plan runs 5 × 3 = 15 times.
