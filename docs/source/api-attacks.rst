.. _graph-tiger-attacks:

Attacks API
===========

``graph_tiger.attacks``

Call ``get_attack_methods(target="node")`` or ``get_attack_methods(target="edge")``
to list rankings. Use ``target="all"`` for both. Pass ``directed=True`` to limit
the list to directed policies, or ``graph=G`` to check connectivity as well.
Degree policies rank by total degree. PageRank and eigenvector policies
credit incoming links. Set ``direction="in"`` or ``"out"`` to rank by
one direction, including on the line graph. Betweenness counts ordered trips.
For an arc, the directed line graph connects it to each possible next arc.
Both NetShield variants require an undirected graph. See
:doc:`graph-support` for the connectivity requirements of spectral rankings.

``run_attack_method`` ranks targets without modifying the graph.
The ``Attack`` class records a score after any advance defense and
then after each removal attempt. A protected target can leave the
score unchanged. With ``recalculate=True``, blocked targets retain
their connections and are skipped on later attempts in that attack.
See the :ref:`five-node example <initial-and-recalculated-policies>`.

For sampled betweenness, ``attack_samples`` counts source nodes. Use
``approx`` in ``run_attack_method``. Supply a positive integer, with at
least two sources for sampled node betweenness. Omit the setting to use
all sources. TIGER validates it even for a zero attack budget.

For :ref:`weighted rankings <edge-weight-roles>`, ``weighted_degree`` uses
``strength`` and shortest-path betweenness uses ``distance``. The
:doc:`attack tutorial <tutorial-removals>` compares fixed and recalculated
targets under the same removal budget.

.. _named-policies:

Selecting a ranking
-------------------

Use the same names in ``run_attack_method``, ``Attack`` and timeline
events. A fixed ranking scores the original graph once. For degree,
endpoint degree products and betweenness, ``recalculate=True`` selects
the next target on the remaining graph after each selection.

.. list-table::
   :class: support-table
   :header-rows: 1
   :widths: 33 40 27

   * - Target
     - Ranking
     - Original keys
   * - Node connections
     - ``degree``, ``weighted_degree``
     - ``id_node``, ``rd_node``
   * - Node betweenness
     - ``betweenness``
     - ``ib_node``, ``rb_node``
   * - Node influence
     - ``pagerank``, ``eigenvector``, ``netshield``
     - ``pr_node``, ``eig_node``, ``ns_node``
   * - Endpoint degree product
     - ``edge_degree_product``, ``weighted_edge_degree_product``
     - ``id_edge``, ``rd_edge``
   * - Edge betweenness
     - ``edge_betweenness``
     - ``ib_edge``, ``rb_edge``
   * - Edge removal by NetMelt
     - ``netmelt``
     - ``netmelt_edge``
   * - Line graph
     - ``line_degree``, ``line_pagerank``, ``line_eigenvector``, ``line_netshield``
     - ``deg_line_edge``, ``pr_line_edge``, ``eig_line_edge``, ``ns_line_edge``
   * - Random removal
     - ``random_node``, ``random_edge``
     - ``rnd_node``, ``rnd_edge``

The original keys remain available for replay and are listed by
``get_attack_methods()``. The original degree policies use strengths
when mapped. Choose ``degree`` or ``edge_degree_product`` to count links
regardless of the mapping. A recalculated policy ranks a working copy.
Protection can still block an attempted removal.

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
