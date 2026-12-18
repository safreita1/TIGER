.. _visualization:

Layouts and visual comparisons
==============================

.. raw:: html

   <p>A network drawing shows which sites failed. A plot of component size shows when the network split. Keep the same node positions across snapshots so you can see which links changed. Compare the snapshots for an <a href="study-water.html#road-snapshots">attack</a>, a <a href="additions.html#defense-snapshots">defense</a>, an <a href="study-households.html#epidemic-snapshots">epidemic</a> and a <a href="cascades.html#cascade-snapshots">cascade</a>.</p>

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

.. _visualization-visualization-controls:

.. raw:: html

   <span id="visualization-controls"></span><span id="plotting-options"></span>

.. _tiger-plotting-options:

Plot settings
-------------

Simulations create the output directory only when saving a figure or
animation. To see progress messages, enable Python logging at level
``INFO`` for ``graph_tiger.simulations``.

Decide what the reader needs to follow. To locate a particular failure,
save snapshots with ``plot_transition``. To follow the order of a long
sequence, use ``gif_animation``. The layout and edge settings change how
the same states look in either format.

A **layout** assigns a position to each node. Without supplied positions, TIGER
chooses a layout automatically. You can also request **ForceAtlas2**,
which pulls connected nodes together while all nodes repel one another. **Edge bundling** draws nearby links along
similar curves. This can reveal connections between groups, but
makes individual links harder to trace.

Set the options below when creating the simulation. For ForceAtlas2
or edge bundling, install the
:ref:`visualization extra <environment-and-optional-dependencies>` first.

.. raw:: html

   <div class="table-scroll"><table><thead><tr><th>Option</th><th>Behavior</th></tr></thead><tbody><tr><td><code>plot_transition</code></td><td>Saves selected network snapshots from the first simulation run.</td></tr><tr><td><code>node_style=<wbr>"force_atlas"</code></td><td>Uses the optional ForceAtlas2 layout; <code>fa_iter</code> controls the number of layout iterations.</td></tr><tr><td><code>edge_style=<wbr>"bundled"</code></td><td>Bundles nearby edges when the optional visualization dependencies are installed.</td></tr><tr><td><code>gif_animation</code></td><td>Writes an MP4 through FFmpeg on Linux, macOS and Windows.</td></tr><tr><td><code>gif_snaps</code></td><td>Saves individual animation frames while the animation workflow runs.</td></tr></tbody></table></div>

.. _visualization-visualization-compare:

.. raw:: html

   <span id="visualization-compare"></span>

.. _compare-the-visualization-options:

Layout and drawing examples
---------------------------

.. raw:: html

   <p>The karate graph has 34 nodes and 78 edges. The examples set every edge weight to one so that all links count equally. Only the drawing changes between views. Orange node 0 and purple node 33 are landmarks for following the same nodes between layouts; they are not failed or defended states. For infection and recovery colors, see the <a href="process-plots.html">SIR snapshots</a>.</p>

.. _visualization-visualization-layout-comparison:

.. raw:: html

   <span id="visualization-layout-comparison"></span>

Node positions and layout iterations
------------------------------------

.. raw:: html

   <p>With <code>node_style=None</code>, TIGER tries a spectral layout and then a seeded spring layout if nodes crowd together. When both are crowded, or for graphs with at least 500 nodes or no links, it places nodes on a spiral in breadth-first order. Graphs with fewer than three nodes use a circular layout. <code>node_style="force_atlas"</code> uses ForceAtlas2, and <code>fa_iter</code> sets its iteration count. Complete <code>pos</code> attributes take precedence over either setting: the circular example supplies positions deliberately and is not a map.</p><div class="vis-grid"><figure><a href="guide-results/vis-layout-spectral.svg" target="_blank"><img src="guide-results/vis-layout-spectral.svg" alt="Automatic layout without supplied positions" loading="lazy"></a><figcaption>Automatic layout without supplied positions · <a href="guide-results/vis-layout-spectral.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-layout-provided.svg" target="_blank"><img src="guide-results/vis-layout-provided.svg" alt="Supplied circular positions; retained even with ForceAtlas2 requested" loading="lazy"></a><figcaption>Supplied circular positions; retained even with ForceAtlas2 requested · <a href="guide-results/vis-layout-provided.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-layout-force-20.svg" target="_blank"><img src="guide-results/vis-layout-force-20.svg" alt="ForceAtlas2 after 20 iterations" loading="lazy"></a><figcaption>ForceAtlas2 after 20 iterations · <a href="guide-results/vis-layout-force-20.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-layout-force-200.svg" target="_blank"><img src="guide-results/vis-layout-force-200.svg" alt="ForceAtlas2 after 200 iterations" loading="lazy"></a><figcaption>ForceAtlas2 after 200 iterations · <a href="guide-results/vis-layout-force-200.pdf">PDF</a></figcaption></figure></div><p>Compare the separation of nodes and the ease of tracing connections—not the apparent geographic shape. Spectral positions can place some nodes very close together. More ForceAtlas2 iterations change the layout but do not add links or demonstrate greater robustness. The iteration comparison fixes the initialization with <code>fa2</code> seed 17; TIGER does not pass its simulation seed to the layout engine. Colors, line widths, and titles use common documentation styling rather than TIGER’s default plot formatting.</p><details class="study-code" data-gallery-example="layouts"><summary>Try the node-layout options — code</summary><p>The loop compares the automatic layout with two ForceAtlas2 runs. To try the circle, insert <code>nx.set_node_attributes(G, nx.circular_layout(G), "pos")</code> before the loop. All three drawings will then use those positions.</p><pre><code>from pathlib import Path
   import matplotlib.pyplot as plt
   import networkx as nx
   from graph_tiger.graphs import graph_loader
   from graph_tiger.attacks import Attack

   G = graph_loader(&quot;karate&quot;)
   nx.set_edge_attributes(G, 1.0, &quot;weight&quot;)
   for style, iterations in [(None, 200), (&quot;force_atlas&quot;, 20), (&quot;force_atlas&quot;, 200)]:
       sim = Attack(G.copy(), attack=&quot;rnd_node&quot;, runs=1, steps=3, seed=17,
                    node_style=style, fa_iter=iterations, plot_transition=True)
       sim.save_dir = str(Path(&quot;plots&quot;) / f&quot;layout-{style or 'automatic'}-{iterations}&quot;)
       Path(sim.save_dir).mkdir(parents=True, exist_ok=True)
       sim.run_simulation()
       plt.close(&quot;all&quot;)
       print("Saved plots in", sim.save_dir)</code></pre><p>Each setting saves into its own directory under <code>plots/</code>, retaining all three comparisons. Rerunning a setting replaces its own outputs. The downloadable gallery runner fixes ForceAtlas2 initialization explicitly and saves the coordinates used here.</p></details>

.. _visualization-visualization-edge-comparison:

.. raw:: html

   <span id="visualization-edge-comparison"></span>

Straight versus bundled edges
-----------------------------

.. raw:: html

   <p>Both views below use the same 200-iteration ForceAtlas2 positions and identical axis limits. <code>edge_style=None</code> draws straight links; <code>edge_style="bundled"</code> uses Datashader’s bundling routine to route nearby lines together.</p><div class="vis-grid"><figure><a href="guide-results/vis-edges-straight.svg" target="_blank"><img src="guide-results/vis-edges-straight.svg" alt="Straight links: easier to follow individual edges" loading="lazy"></a><figcaption>Straight links: easier to follow individual edges · <a href="guide-results/vis-edges-straight.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-edges-bundled.svg" target="_blank"><img src="guide-results/vis-edges-bundled.svg" alt="Bundled links: shared visual corridors, unchanged topology" loading="lazy"></a><figcaption>Bundled links: shared visual corridors, unchanged topology · <a href="guide-results/vis-edges-bundled.pdf">PDF</a></figcaption></figure></div><p>Bundling can reduce a dense tangle of lines, but can also make individual links harder to count. Curves joining visually are not new graph junctions: no nodes or edges were added. ForceAtlas2 and bundling require the optional visualization dependencies.</p><details class="study-code" data-gallery-example="edges"><summary>Hold positions fixed and change edge style — code</summary><pre><code>from pathlib import Path
   import matplotlib.pyplot as plt
   import networkx as nx
   from graph_tiger.graphs import graph_loader
   from graph_tiger.attacks import Attack

   G = graph_loader(&quot;karate&quot;)
   nx.set_edge_attributes(G, 1.0, &quot;weight&quot;)
   pos = nx.spring_layout(G, seed=17, weight=None)
   nx.set_node_attributes(G, pos, &quot;pos&quot;)
   for edge_style in [None, &quot;bundled&quot;]:
       sim = Attack(G.copy(), attack=&quot;rnd_node&quot;, runs=1, steps=3, seed=17,
                    edge_style=edge_style, plot_transition=True)
       sim.save_dir = str(Path(&quot;plots&quot;) / f&quot;edges-{edge_style or 'straight'}&quot;)
       Path(sim.save_dir).mkdir(parents=True, exist_ok=True)
       sim.run_simulation()
       plt.close(&quot;all&quot;)
       print("Saved plots in", sim.save_dir)</code></pre><p>This compact example supplies spring positions; the figures use saved ForceAtlas2 positions. In either case, positions stay fixed and the two settings save into separate directories. On directed graphs, arrowheads follow each bundled curve. Opposite arcs have separate arrowheads. Use straight edges to trace individual links in a dense bundle.</p></details>

Use straight links to check whether two sites are connected. For a
map of travel times, :doc:`label the links <drawing-networks>`.
Mapping an attribute with ``edge_fields`` changes the calculation, but
you still choose how to display it.

For :doc:`a sequence of snapshots <snapshots>`, keep positions fixed
so readers can follow the same site from one frame to the next.

.. rst-class:: practice

   **Practice**  :doc:`Exploring a network <tutorial-explore>` · :doc:`Working with weighted networks <tutorial-weights>`
