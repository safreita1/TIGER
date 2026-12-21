.. _graph-tiger-defenses:

Defenses API
============

``graph_tiger.defenses``

Use ``get_defense_methods(target="node")`` for protection or
``get_defense_methods(target="edge")`` for additions and rewiring.
Pass ``directed=True`` to list directed policies or ``graph=G`` to
check connectivity as well. Node protection uses the same
:ref:`rankings <named-policies>` as attacks. With ``recalculate=True``,
degree and betweenness policies remove each selected node from a
temporary copy before ranking the next. The protected nodes stay in
the network. If you call ``run_defense_method`` again, pass the nodes
already covered in ``protected`` to choose additional nodes. NetShield
includes them in the set when scoring each new candidate.

For degree, PageRank and eigenvector policies, ``direction`` changes
the ranking while retaining the orientation of candidate arcs. A missing
arc can be added even when the reverse arc exists. Each entry in
``excluded`` prevents rebuilding a missing link. For rewiring, pass
existing links in ``protected`` to keep them in place. Both options
respect arc direction. See :doc:`graph-support` for policies that require
strong connectivity.

Preferential rewiring keeps one endpoint of a link. That endpoint needs
a new neighbor it can legally connect to. TIGER checks this on the full
network before choosing a link to remove. The random variant keeps the
lower-degree endpoint when possible. If only the other endpoint can
reconnect, it keeps that one instead.

``run_defense_method`` selects nodes to protect or edges to change.
In ``Defense``, set ``k_a`` for the initial attack and ``k_d`` for
the defense. Both budgets default to zero. The first observation
includes the disruption and any node protection. An edge response
then applies one edit per step. If you request three edits and run one
step, ``Defense`` warns and reports ``applied_budget=1``. Set ``steps``
to at least ``k_d`` to observe the entire response. The :doc:`defense
guide <defenses>` distinguishes protection before failure from repair afterward.

For a :ref:`weighted plan <weighted-plans>`, use ``edge_fields`` to name the
attributes on existing links and ``edge_attributes`` to supply values
for new links.

Choose a method key by the change you can make. For example, use
``degree`` to guard high-degree sites, ``add_edge_random`` to build
a random link or ``rewire_edge_random`` to keep the link count fixed.
Pass the key to ``run_defense_method`` or as ``defense`` in ``Defense``.

For edge additions use ``netgel``, ``add_edge_degree``, ``add_edge_pagerank``
or ``add_edge_eigenvector``. The corresponding original keys are
``add_edge_netgel``, ``add_edge_deg``, ``add_edge_pr`` and ``add_edge_eig``.
``get_defense_methods()`` still lists the original keys.

.. raw:: html

   <span id="module-defenses"></span>

.. py:module:: graph_tiger.defenses

.. tiger-api::

   defenses.run_defense_method
   defenses.get_defense_methods
   defenses.get_defense_category
   defenses.get_node_ns
   defenses.get_node_pr
   defenses.get_node_eig
   defenses.get_node_ib
   defenses.get_node_rb
   defenses.get_node_id
   defenses.get_node_rd
   defenses.get_node_rnd
   defenses.get_central_edges
   defenses.add_edge_pr
   defenses.add_edge_eig
   defenses.add_edge_degree
   defenses.add_edge_rnd
   defenses.add_edge_pref
   defenses.get_random_nonedges
   defenses.rewire_edge_rnd
   defenses.rewire_edge_rnd_neighbor
   defenses.rewire_edge_pref
   defenses.rewire_edge_pref_rnd
   defenses.Defense
   defenses.Defense.reset_simulation
   defenses.Defense.track_simulation
   defenses.Defense.run_single_sim

How ties affect link selection
------------------------------

Missing links follow graph node order for seeded draws and centrality ties.
If power iteration stalls on a simple undirected CPU graph, ``add_edge_eig``
computes the leading eigenpair of each connected component. Only components
with the largest spectral radius contribute. When several tie, TIGER projects
the same uniform starting vector onto their leading eigenvectors and
normalizes the result. This keeps equally dominant components in the ranking.

NetGel
------

For a missing link, estimate the effect of adding it on the spectral radius. See the `NetGel walkthrough <additions.html#netgel-spectral-edge-addition>`_.

.. tiger-api::

   graph_tiger.defenses.add_edge_netgel
