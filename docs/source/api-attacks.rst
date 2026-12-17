.. _graph-tiger-attacks:

Attacks API
===========

``graph_tiger.attacks``

Call ``get_attack_methods(directed=True)`` to list the methods that accept
arcs. Pass ``graph=G`` instead to check direction and connectivity on G.
Degree policies rank by total degree. PageRank and eigenvector policies
credit incoming links. Set ``direction="in"`` or ``"out"`` to rank by
one direction, including on the line graph. Betweenness counts ordered trips.
For an arc, the directed line graph connects it to each possible next arc.
Both NetShield variants require an undirected graph. See
:doc:`graph-support` for the connectivity requirements of spectral rankings.

``run_attack_method`` ranks targets without modifying the graph.
The ``Attack`` class records a score after any advance defense and
then after each removal attempt. A protected target can leave the
score unchanged. The :doc:`attack guide <attacks>` explains how each rule selects its next target.

For :ref:`weighted rankings <edge-weight-roles>`, degree uses ``strength``
and shortest-path betweenness uses ``distance``. The
:doc:`attack tutorial <tutorial-removals>` compares fixed and recalculated
targets under the same removal budget.

Choose a method key by the target and the ranking. For example,
``id_node`` ranks stations by their starting degree. Use ``rd_node`` if
the ranking should change after each removal, or ``id_edge`` to target
links. Pass the key to ``run_attack_method`` or as ``attack`` in ``Attack``.

.. raw:: html

   <span id="module-attacks"></span>

.. py:module:: graph_tiger.attacks

.. tiger-api::

   attacks.run_attack_method
   attacks.get_attack_methods
   attacks.get_attack_category
   attacks.get_node_ns
   attacks.get_node_pr
   attacks.get_node_eig
   attacks.get_node_id
   attacks.get_node_rd
   attacks.get_node_ib
   attacks.get_node_rb
   attacks.get_node_rnd
   attacks.get_edge_line_ns
   attacks.get_edge_line_pr
   attacks.get_edge_line_eig
   attacks.get_edge_line_deg
   attacks.get_edge_id
   attacks.get_edge_rd
   attacks.get_edge_ib
   attacks.get_edge_rb
   attacks.get_edge_rnd
   attacks.Attack
   attacks.Attack.reset_simulation
   attacks.Attack.track_simulation
   attacks.Attack.run_single_sim

NetMelt
-------

For an existing link, estimate the effect of removing it on the spectral radius. See the `NetMelt walkthrough <attacks.html#netmelt-spectral-edge-deletion>`_.

.. tiger-api::

   graph_tiger.attacks.get_edge_netmelt
