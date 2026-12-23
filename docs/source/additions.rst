Strengthening a network
=======================

Adding a link creates a route between previously separate groups or an
alternative path within a group. If a route already exists but has too
little capacity, compare the new link with an upgrade to an existing one.

A relay adds a new site to the network. Include its incident links in the
same action and add it before starting a process.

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

.. _defenses-defense-snapshots:

.. raw:: html

   <span id="defense-snapshots"></span>

.. _see-the-defense-itself:

.. _five-new-links-in-the-karate-club-network:

Adding links between low-degree nodes
-------------------------------------

.. raw:: html

   <div class="study-introduction" data-study="defense-network-results"><p>A site with one neighbor loses its only route to the network if that neighbor fails. Preferential addition gives such sites another route by favoring endpoints with few neighbors.</p><p>In the 34-member karate club network, the node at the far left represents member 11, the only person with a single neighbor. Give each friendship weight one and add five links with <code>add_edge_preferential</code>. Both drawings use the same positions. Gray lines show existing friendships and dashed orange lines show the additions.</p></div><details class="study-code" data-for-figure="defense-network-results"><summary>Draw the added connections — code</summary><pre><code>import networkx as nx
   import matplotlib.pyplot as plt
   from matplotlib.lines import Line2D
   from graph_tiger.defenses import run_defense_method

   G = nx.karate_club_graph()
   nx.set_edge_attributes(G, 1.0, "weight")
   pos = nx.spring_layout(G, seed=17, weight=None)
   added = run_defense_method(G, "add_edge_preferential", k=5, seed=17)["added"]
   H = G.copy()
   H.add_edges_from(added)
   for graph, title in [(G, "Before defense"), (H, "Five edges added")]:
       fig, ax = plt.subplots(figsize=(8, 6.5))
       nx.draw(graph, pos, ax=ax, node_color="#157a79", node_size=140,
               edge_color="#b6c3c8", width=1.2, with_labels=False)
       if graph is H:
           nx.draw_networkx_edges(H, pos, ax=ax, edgelist=added,
                                  edge_color="#cf6636", style="dashed", width=3)
           ax.legend(handles=[Line2D([], [], color="#cf6636", linestyle="--",
                                     label="Added edge")])
       ax.set_title(title)
       ax.set_aspect("equal")
       path = "defense-before.png" if graph is G else "defense-after.png"
       fig.savefig(path, dpi=180, bbox_inches="tight")
       print("Saved", path)</code></pre></details><figure class="study-figure" id="defense-network-results"><a href="guide-results/defense-before.svg" target="_blank"><img src="guide-results/defense-before.svg" alt="Karate graph before preventive edge addition" loading="lazy"></a><a href="guide-results/defense-after.svg" target="_blank"><img src="guide-results/defense-after.svg" alt="Karate graph with five added edges highlighted" loading="lazy"></a><figcaption>One draw with seed 17, before any removals. <a href="guide-results/preventive-defense.csv">Attack outcomes across runs (CSV)</a> · <a href="guide-results/preventive-defense.json">Study parameters</a> · <a href="reproducibility.html#extended-rerun">Rerun this study</a>.</figcaption></figure><p class="study-interpretation">Two of the five links connect member 11 to members 9 and 12. Every member now has at least two neighbors. Losing one neighbor can no longer isolate anyone, though the network can still split into groups. The <a href="rewiring.html#preventive-results">comparison under a fixed attack</a> tests how many members stay connected after eight removals.</p>

Preferential addition uses a local property, the number of neighbors.
To choose links by their effect on the whole network, we can instead
estimate how each link changes the adjacency spectrum.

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
