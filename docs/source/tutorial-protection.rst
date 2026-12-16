Comparing attack and defense strategies
=======================================

Protecting a node blocks an attempt to remove it. The effect on the rest
of the network depends on whether the attacker loses that attempt or can
choose a different target. Inspect the event history to see which rule
applied.

.. rst-class:: lesson-start

About 15 minutes · Builds on :doc:`Targeted removals <tutorial-removals>`

.. _plan-04:

.. _observe-blocked-decisions:

Protect a hub from a targeted attack
------------------------------------

On a star, the hub has the highest degree. If both sides target the
highest-degree node, the order of their actions determines whether the hub
survives.

A **timeline** lists events in the order they happen. Both events use
``id_node`` to rank nodes by their initial degree. Node 0 has four
neighbors. Each other node has one. The defense protects node 0 first, so
the attack on it fails.

With ``trace=True``, the second event records ``blocked=[0]`` and an empty
list of failed nodes. All ten pairs remain connected. The second call sets
``budget_rule='successes'``. A blocked attempt now leaves the attack
budget available for another target.

Run ``python 04_policies.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/04_policies.py
   :language: python

:download:`Download 04_policies.py <../../examples/04_policies.py>`

One leaf fails when the attacker can try again. Four sites remain
connected, giving 4 × 3 / 2 = 6 pairs. The original five sites had
ten pairs, so retention falls from 1 to **6/10 = 0.6**.

Checking the result
-------------------

Compare ``blocked`` and ``failed`` in the two attack histories. The hub
appears in ``blocked`` both times. Only the second experiment has a
leaf in ``failed``.

**Try it.** In the first timeline, replace the defense event with
``{'actions': [{'protected_nodes': [1]}]}``. Run just the first comparison
and change its expected values. The hub now fails, the blocked list is
empty and the four isolated leaves retain zero of the ten original
pairs.

**In the guide**  :doc:`attacks` · :doc:`decisions` · :doc:`defenses`

**Applications**  :doc:`study-water` · :doc:`study-households`

**Next**  :doc:`Which three links work best together? <tutorial-choose>`
