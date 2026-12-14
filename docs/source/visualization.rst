Visualization
=============

.. raw:: html

   <p>Use network drawings to locate changes and result plots to measure their consequences. This guide covers layouts, node colors, edge styles, snapshots, and animation; complete examples and figures remain with the <a href="attacks.html#road-snapshots">attack</a>, <a href="defenses.html#defense-snapshots">defense</a>, <a href="epidemics.html#epidemic-snapshots">epidemic</a>, and <a href="cascades.html#cascade-snapshots">cascade</a> studies.</p>

.. _visualization-visualization-layouts:

.. raw:: html

   <span id="visualization-layouts"></span>

Layouts and node states
-----------------------

.. raw:: html

   <p>Compare states by keeping the same coordinates in every frame. Use physical coordinates only when supplied by the dataset. A spring layout shows connectivity, not geographic distance. Keep colors consistent and distinguish failed components from functioning links.</p><p>Map colors to explicit states, such as susceptible, infected, and recovered, and use the same mapping at every step. Highlight added edges with a distinct line style; if failed nodes or original edges remain as context, make that clear in the legend. Avoid interpreting a layout’s apparent clusters or edge lengths as measured physical properties.</p>

.. _visualization-visualization-controls:

.. raw:: html

   <span id="visualization-controls"></span><span id="plotting-options"></span>

TIGER plotting options
----------------------

Choose how to draw the graph, then set the options on the simulation constructor. Start with static snapshots if you need to compare particular moments.

.. raw:: html

   <div class="table-scroll"><table><thead><tr><th>Option</th><th>Behavior</th></tr></thead><tbody><tr><td><code>plot_transition</code></td><td>Saves selected network snapshots from the first simulation run.</td></tr><tr><td><code>node_style=<wbr>"force_atlas"</code></td><td>Uses the optional ForceAtlas2 layout; <code>fa_iter</code> controls the number of layout iterations.</td></tr><tr><td><code>edge_style=<wbr>"bundled"</code></td><td>Bundles nearby edges when the optional visualization dependencies are installed.</td></tr><tr><td><code>gif_animation</code></td><td>Writes an MP4 through FFmpeg on Linux, macOS and Windows.</td></tr><tr><td><code>gif_snaps</code></td><td>Saves individual animation frames while the animation workflow runs.</td></tr></tbody></table></div>

.. _visualization-visualization-export:

.. raw:: html

   <span id="visualization-export"></span>

.. _result-plots-and-export:

Save plots and export results
------------------------------

.. raw:: html

   <p>TIGER saves built-in plots under <code>plots/</code> in the current working directory. The Matplotlib study examples in the attack, defense, epidemic and cascade guides write PNG files in the current directory. Start in an empty folder to avoid replacing an earlier figure. You can also use <code>plt.show()</code> in a graphical session. With Matplotlib, call <code>fig.savefig("result.svg", bbox_inches="tight")</code> before displaying the figure for scalable output, or use a <code>.png</code> filename with <code>dpi=180</code>. A simulation trajectory includes <code>steps + 1</code> states; label whether state zero is intact or already attacked, and state the normalization rather than relying on plotting defaults.</p>

.. _visualization-visualization-compare:

.. raw:: html

   <span id="visualization-compare"></span>

Compare the visualization options
---------------------------------

.. raw:: html

   <p>Every drawing below uses the same unweighted karate graph: 34 nodes and 78 edges. The layout and edge-style comparisons change only the drawing, not the network or a robustness measure. Orange node 0 and purple node 33 are landmarks for following the same nodes between layouts; they are not failed or defended states. Colors acquire SIR meanings only in the state examples below.</p>

.. _visualization-visualization-layout-comparison:

.. raw:: html

   <span id="visualization-layout-comparison"></span>

Node positions and layout iterations
------------------------------------

.. raw:: html

   <p>With <code>node_style=None</code>, TIGER tries a spectral layout and then a seeded spring layout if nodes crowd together. When both are crowded, or for graphs with at least 500 nodes or no links, it places nodes on a spiral in breadth-first order. Graphs with fewer than three nodes use a circular layout. <code>node_style="force_atlas"</code> uses ForceAtlas2, and <code>fa_iter</code> sets its iteration count. Complete <code>pos</code> attributes take precedence over either setting: the circular example supplies positions deliberately and is not a map.</p><div class="vis-grid"><figure><a href="guide-results/vis-layout-spectral.svg" target="_blank"><img src="guide-results/vis-layout-spectral.svg" alt="Automatic layout without supplied positions" loading="lazy"></a><figcaption>Automatic layout without supplied positions · <a href="guide-results/vis-layout-spectral.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-layout-provided.svg" target="_blank"><img src="guide-results/vis-layout-provided.svg" alt="Supplied circular positions; retained even with ForceAtlas2 requested" loading="lazy"></a><figcaption>Supplied circular positions; retained even with ForceAtlas2 requested · <a href="guide-results/vis-layout-provided.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-layout-force-20.svg" target="_blank"><img src="guide-results/vis-layout-force-20.svg" alt="ForceAtlas2 after 20 iterations" loading="lazy"></a><figcaption>ForceAtlas2 after 20 iterations · <a href="guide-results/vis-layout-force-20.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-layout-force-200.svg" target="_blank"><img src="guide-results/vis-layout-force-200.svg" alt="ForceAtlas2 after 200 iterations" loading="lazy"></a><figcaption>ForceAtlas2 after 200 iterations · <a href="guide-results/vis-layout-force-200.pdf">PDF</a></figcaption></figure></div><p>Compare the separation of nodes and the ease of tracing connections—not the apparent geographic shape. Spectral positions can place some nodes very close together. More ForceAtlas2 iterations change the layout but do not add links or demonstrate greater robustness. The iteration comparison fixes the initialization with <code>fa2</code> seed 17; TIGER does not pass its simulation seed to the layout engine. Colors, line widths, and titles use common documentation styling rather than TIGER’s default plot formatting.</p><details class="study-code" data-gallery-example="layouts"><summary>Try the node-layout options — code</summary><pre><code>from pathlib import Path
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
       print("Saved plots in", sim.save_dir)</code></pre><p>This compact example supplies spring positions; the figures use saved ForceAtlas2 positions. In either case, positions stay fixed and the two settings save into separate directories. Bundled edges currently require consecutive integer node labels aligned with graph iteration order. Use straight edges when the graph has arbitrary or reordered labels.</p></details>

.. _visualization-visualization-transition-comparison:

.. raw:: html

   <span id="visualization-transition-comparison"></span>

Selected transition snapshots
-----------------------------

Keep the layout fixed and let color show the change in node state. To capture a few key steps, use the transition selector.

.. raw:: html

   <p><code>plot_transition=True</code> saves selected states from the first run; it does not change the layout or dynamics. Here a SIR simulation uses b=0.2, d=0.08, c=0.15, seed 17, and 30 steps on the same karate graph. TIGER’s transition selector chooses steps 0, 1, 2 and 30. It also looks for the first count halfway between the initial and final infected counts. Both counts are five here, so that choice repeats step 0 and adds no extra frame.</p><div class="vis-grid"><figure><a href="guide-results/vis-state-0.svg" target="_blank"><img src="guide-results/vis-state-0.svg" alt="Transition snapshot at step 0" loading="lazy"></a><figcaption>Transition snapshot at step 0 · <a href="guide-results/vis-state-0.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-state-1.svg" target="_blank"><img src="guide-results/vis-state-1.svg" alt="Transition snapshot at step 1" loading="lazy"></a><figcaption>Transition snapshot at step 1 · <a href="guide-results/vis-state-1.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-state-2.svg" target="_blank"><img src="guide-results/vis-state-2.svg" alt="Transition snapshot at step 2" loading="lazy"></a><figcaption>Transition snapshot at step 2 · <a href="guide-results/vis-state-2.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-state-30.svg" target="_blank"><img src="guide-results/vis-state-30.svg" alt="Transition snapshot at step 30" loading="lazy"></a><figcaption>Transition snapshot at step 30 · <a href="guide-results/vis-state-30.pdf">PDF</a></figcaption></figure></div><p>Teal is susceptible, orange infected, and purple recovered. Positions stay fixed, while colors track the process. Fewer orange nodes late in the run can reflect recovery rather than a small total outbreak. The images use TIGER’s recorded states and transition selection with a consistent documentation palette.</p><details class="study-code" data-gallery-example="transition"><summary>Save transition snapshots — code</summary><p>One seeded run records the state at each step. Every snapshot uses the same layout.</p><pre><code>from pathlib import Path
   import matplotlib.pyplot as plt
   import networkx as nx
   from graph_tiger.graphs import graph_loader
   from graph_tiger.diffusion import Diffusion

   G = graph_loader(&quot;karate&quot;)
   nx.set_edge_attributes(G, 1.0, &quot;weight&quot;)
   sim = Diffusion(G, model=&quot;SIR&quot;, b=0.2, d=0.08, c=0.15,
                   seed=17, runs=1, steps=30, plot_transition=True)

   sim.save_dir = str(Path(&quot;plots&quot;) / &quot;sir-transitions&quot;)
   Path(sim.save_dir).mkdir(parents=True, exist_ok=True)
   sim.run_simulation()
   plt.close(&quot;all&quot;)
   print(sim.save_dir)</code></pre></details>

.. _visualization-visualization-animation-comparison:

.. raw:: html

   <span id="visualization-animation-comparison"></span>

Animation and individual frames
-------------------------------

A few selected states can miss intermediate changes. For regularly spaced frames, use the animation exporter instead.

.. raw:: html

   <p>Set <code>gif_animation=True</code> for MP4 output. TIGER uses FFmpeg on your path, then tries the executable from <code>imageio-ffmpeg</code>, included in the Windows visualization extra. Use <code>gif_snaps=True</code> to save PDF frames even when FFmpeg is missing. Diffusion videos include every tenth step and the final step. Other models include every step.</p><div class="vis-grid"><figure><a href="guide-results/vis-state-0.svg" target="_blank"><img src="guide-results/vis-state-0.svg" alt="Animation-frame state at step 0" loading="lazy"></a><figcaption>Animation-frame state at step 0 · <a href="guide-results/vis-state-0.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-state-10.svg" target="_blank"><img src="guide-results/vis-state-10.svg" alt="Animation-frame state at step 10" loading="lazy"></a><figcaption>Animation-frame state at step 10 · <a href="guide-results/vis-state-10.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-state-20.svg" target="_blank"><img src="guide-results/vis-state-20.svg" alt="Animation-frame state at step 20" loading="lazy"></a><figcaption>Animation-frame state at step 20 · <a href="guide-results/vis-state-20.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-state-30.svg" target="_blank"><img src="guide-results/vis-state-30.svg" alt="Animation-frame state at step 30" loading="lazy"></a><figcaption>Animation-frame state at step 30 · <a href="guide-results/vis-state-30.pdf">PDF</a></figcaption></figure></div><details class="study-code"><summary>Play a portable preview of these four states</summary><p>This Pillow-generated GIF uses the same recorded states, slowed to 800 ms per frame for inspection. It is a Windows-compatible preview, not output from TIGER’s native MP4 path. Close this panel to hide playback.</p><img class="vis-playback" src="guide-results/vis-playback.gif" alt="Loop through SIR states at steps 0, 10, 20, and 30" loading="lazy"></details><p>Set both <code>gif_animation=True</code> and <code>gif_snaps=True</code> to save the video and the PDF frames together. Look in the <code>gif_snaps</code> folder for steps 0, 10, 20 and 30.</p><details class="study-code" data-gallery-example="animation"><summary>Native animation and frame export</summary><p>This example requests the native MP4 and individual frame outputs produced by TIGER.</p><pre><code>from pathlib import Path
   import matplotlib.pyplot as plt
   import networkx as nx
   from graph_tiger.graphs import graph_loader
   from graph_tiger.diffusion import Diffusion

   G = graph_loader(&quot;karate&quot;)
   nx.set_edge_attributes(G, 1.0, &quot;weight&quot;)
   sim = Diffusion(G, model=&quot;SIR&quot;, b=0.2, d=0.08, c=0.15,
                   seed=17, runs=1, steps=30, gif_animation=True, gif_snaps=True)

   sim.save_dir = str(Path(&quot;plots&quot;) / &quot;sir-animation&quot;)
   Path(sim.save_dir).mkdir(parents=True, exist_ok=True)
   sim.run_simulation()
   plt.close(&quot;all&quot;)
   print(sim.save_dir)</code></pre></details>

.. _visualization-visualization-gallery-files:

.. raw:: html

   <span id="visualization-gallery-files"></span>

Reproduce these comparisons
---------------------------

.. raw:: html

   <p>Use the <a href="installation.html#environment-and-optional-dependencies">visualization extra</a> for your installation. Save <a href="guide-results/run-visualization-gallery.py">run-visualization-gallery.py</a> in an empty folder, open a terminal there and run <code>python run-visualization-gallery.py</code>. Look under <code>site/guide-results/</code> for the files. Each SIR snapshot is rerun to its own horizon from the same seed, and the runner checks rendered color counts against the scalar trajectory. The <a href="guide-results/vis-gallery.json">gallery settings</a> record dependency versions, graph and simulation settings, exact layout coordinates, selected frame times, and file hashes. The <a href="guide-results/vis-states.csv">state-count CSV</a> lets you compare snapshot colors with simulated counts.</p><script>(function(){const routes={"road-snapshots":"attacks.html#road-snapshots","network-results":"attacks.html#network-results","defense-snapshots":"defenses.html#defense-snapshots","defense-network-results":"defenses.html#defense-network-results","epidemic-snapshots":"epidemics.html#epidemic-snapshots","epidemic-state-results":"epidemics.html#epidemic-state-results","cascade-snapshots":"cascades.html#cascade-snapshots","cascade-state-results":"cascades.html#cascade-state-results","section-1":"visualization.html#plotting-options"};function redirect(){const target=routes[decodeURIComponent(location.hash.slice(1))];if(target)location.replace(target);}addEventListener("hashchange",redirect);redirect();})();</script>

Read a changing network
-----------------------

Check supplied coordinates for coincident sites before plotting. TIGER
preserves their locations, so overlapping sites can hide each other.
For dense graphs, use the result curve or the state counts to read totals.
If a key would be too large for an influence plot, the legend groups
the other states together and highlights the tracked state.

Snapshots and movies use one layout throughout the first run. Edges follow
the edits at each step. A red cross marks a failed site.
Crucitti frames omit routes whose efficiency has dropped to zero. For cascades,
larger circles indicate greater capacity and color shows current load
relative to capacity. The result curve can average multiple runs.
Fractions use a linear scale so extinction remains visible.

To inspect a plan, replay it and retain a graph for each event. This costs
memory proportional to the sum of the snapshot sizes. Use ``trace=True``
for a lighter event log when you only need counts.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.optimization import optimize
   from graph_tiger.simulations import plot_timeline

   graph = nx.path_graph(5)
   plan = optimize(graph, 'add_edge', 1, 'diameter', 'minimize')
   events = [{'decision': 'initial'}, {'remove_nodes': [2]},
             {'actions': [{'repaired_nodes': [2]}]}]
   report = evaluate(graph, plan, scenarios={'timeline': events}, trace='graph')
   plot_timeline(report, 'recovery.pdf', steps=[0, 1, 2])
   print('Saved the three snapshots in recovery.pdf')

Each panel shows the graph **after** its event. Event indices start at
zero. In ``recovery.pdf`` the first panel shows the new shortcut, the
second shows station 2 out of service, and the third shows it repaired.
All three events can happen at the same simulation time. Only an
``advance`` event moves the clock.
Use ``case`` and ``trial`` to select a realization. Gray sites were absent
in that panel and present in another event.
