Strengthening a network
=======================

An extra link can remove a bottleneck even if neither endpoint is at
risk. If the route already exists and has a queue, compare a capacity
upgrade with new construction. A relay creates a new site. Include its
incident links in the same action and add it before starting a process.

.. _defenses-policies:

.. raw:: html

   <span id="policies"></span>

.. _edge-policies:

.. _adding-and-rewiring-edges:

Choosing a new link
-------------------

.. raw:: html

   <p>An addition connects two sites that lack a direct link, even if there is already a longer route between them. Random addition samples missing links. Degree, PageRank and eigenvector policies prefer prominent endpoints. Preferential addition instead joins low-degree endpoints. NetGel estimates which additions most increase the adjacency spectral radius.</p>
   <p>For a repeatable experiment, keep the graph's node order and the seed fixed. TIGER lists missing links in node order before sampling or breaking ties, even when the labels are strings.</p>
   <p>In a <code>Defense</code> simulation, edge changes act on the surviving graph. Routine additions exclude failed links. Use an <a href="tutorial-response.html#repair-an-observed-failure">explicit repair</a> to restore a failed link. These policies ignore construction cost and geography. See <a href="references.html#ref-beygelzimer2005improving">Beygelzimer et al.</a> and <a href="references.html#ref-tong2012gelling">Tong et al.</a> for the underlying methods.</p>

A defense that adds or rewires links needs values for each mapped field.
For example, pair ``edge_fields={'distance': 'minutes'}`` with
``edge_attributes={'minutes': 3}`` to give every new link a three-minute trip.
Use a function of the endpoints when those times differ. See the
:ref:`edge_fields options <edge-weight-roles>` and the
:ref:`weighted plan example <weighted-plans>`.

.. _defenses-netgel:

.. _netgel-spectral-edge-addition:

Edge addition with NetGel
-------------------------

NetGel ranks missing links by the estimated increase in adjacency
spectral radius. This can help spread useful information. Simulate the
process to check whether the new links improve the outcome you care about.

Each proposed link has strength one by default. With a mapped ``strength``,
supply the proposed values through ``edge_attributes``. NetGel uses the
:ref:`NetMelt scoring rule <netmelt-spectral-edge-deletion>` with the
proposed link’s strength. Existing positive-strength links must
connect all nodes, with strong connectivity for directed graphs. Use a
simple graph without self-loops.

Here we grow a 40-node network by attaching each new node to two
existing nodes. Ask NetGel for 20 missing links (``k=20``). The call
returns proposed edits. Apply them to a copy so we can check whether
the spectral radius actually increases.

.. code-block:: python

   import networkx as nx
   from graph_tiger.defenses import run_defense_method
   from graph_tiger.measures import run_measure

   G = nx.barabasi_albert_graph(40, 2, seed=17)
   edits = run_defense_method(G, "add_edge_netgel", k=20)
   H = G.copy()
   H.add_edges_from(edits["added"])
   print("Links before and after NetGel", G.size(), H.size())
   print("Spectral radius", run_measure(G, "spectral_radius"), run_measure(H, "spectral_radius"))

The link count rises from 76 to 96 and the spectral radius rises from
about 5.49 to 8.42. If the goal is to reach more people, compare
:doc:`message spread <influence>` on the two graphs with the same
starting members and transmission probabilities.

**Which links are considered?** For unit strengths, TIGER adapts
K-EDGEADDITION from `Tong et al. (2012) <references.html#ref-tong2012gelling>`_.
With no exclusions, it keeps up to :math:`k + \Delta + 1` candidates on
each side, where :math:`\Delta` is the maximum degree. This leaves room
for neighbors and the endpoint itself. Directed graphs use maximum
in-degree for sources and maximum out-degree for targets. A mapped
strength can change the order of candidate links, so TIGER checks all
eligible pairs.

A candidate connection needs two operating endpoints at the time it
is built. If a site has already failed, either repair it first or
choose a different endpoint. For a weighted comparison, supply the
same attribute rule to random and targeted proposals so one group
does not receive faster or higher-capacity links by construction.

When the number of links must stay fixed, :doc:`rewire existing links <rewiring>`.

.. rst-class:: practice

   **Practice**  :doc:`Comparing attack and defense strategies <tutorial-protection>` · :doc:`Optimizing under constraints <tutorial-investments>`
