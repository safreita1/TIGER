Loading graphs
==============

.. raw:: html

   <p>TIGER works with NetworkX graph objects. You can generate a graph, load a named dataset or toy example through <code>graph_loader</code>, or read your own file with NetworkX and pass the resulting graph directly to TIGER. Your own graphs do not need to be registered with the loader.</p>

.. _network-inputs-built-in:

.. raw:: html

   <span id="built-in"></span>

What is supported out of the box?
---------------------------------

.. raw:: html

   <p>Use a toy graph to check a calculation, a generator to vary one property, or a dataset to study a particular network. TIGER 0.9.0 provides eleven generators, fourteen named datasets, and ten toy graphs. Names are case-sensitive. Print the installed version’s catalog rather than guessing a loader key:</p><pre><code>from graph_tiger.graphs import graph_loader, get_graph_options

   print(get_graph_options())
   G = graph_loader(&quot;karate&quot;)
   print(G.number_of_nodes(), G.number_of_edges())</code></pre>

.. _network-inputs-generators:

.. raw:: html

   <span id="generators"></span>

Generate a synthetic network
----------------------------

.. raw:: html

   <p>Generator arguments are passed through to the selected model. Fix the graph seed to hold topology constant while comparing simulation settings. A simulation seed is separate: it controls events on that graph.</p><div class="table-scroll"><table><thead><tr><th>Key</th><th>Model</th><th>Parameters</th><th>Example arguments</th></tr></thead><tbody><tr><td>ER</td><td>Erdős–Rényi independent-edge graph</td><td>n: nodes; p: edge probability</td><td>n=100, p=0.05, seed=17</td></tr><tr><td>WS</td><td>Watts–Strogatz small-world graph</td><td>n: nodes; m: ring neighbors per node; p: rewiring probability</td><td>n=100, m=4, p=0.1, seed=17</td></tr><tr><td>BA</td><td>Barabási–Albert preferential attachment</td><td>n: nodes; m: edges per new node</td><td>n=100, m=3, seed=17</td></tr><tr><td>CSF</td><td>Clustered scale-free graph</td><td>n: nodes; m: edges per new node; p: triangle-formation probability</td><td>n=100, m=3, p=0.3, seed=17</td></tr></tbody></table></div><pre><code>from graph_tiger.graphs import graph_loader

   ER = graph_loader(&quot;ER&quot;, n=100, p=0.05, seed=17)
   WS = graph_loader(&quot;WS&quot;, n=100, m=4, p=0.1, seed=17)
   BA = graph_loader(&quot;BA&quot;, n=100, m=3, seed=17)
   CSF = graph_loader(&quot;CSF&quot;, n=100, m=3, p=0.3, seed=17)
   for name, graph in [("ER", ER), ("WS", WS), ("BA", BA), ("CSF", CSF)]:
       print(name, "nodes", len(graph), "edges", graph.size())</code></pre><p>Use integer sizes and probabilities in [0, 1]. BA and CSF require 1 ≤ m &lt; n. WS uses a ring with 2 floor(m/2) neighbors. Counts of zero or one leave all vertices isolated. Setting m equal to n gives a complete graph for n ≥ 2. No generator downloads data.</p>

To isolate the effect of communities, hold the number of sites and
expected number of links roughly constant. In this example, each site has
59 possible neighbors in its own block and 60 outside. Choose the internal
probability to give each site six neighbors on average.

.. code-block:: python

   from graph_tiger.graphs import graph_loader

   outside = .004
   inside = (6 - 60 * outside) / 59
   p = [[inside, outside], [outside, inside]]
   graph = graph_loader('SBM', sizes=[60, 60], p=p, seed=17)
   print(len(graph), graph.size())

The other generators let you choose which property to hold fixed.

.. list-table::
   :header-rows: 1

   * - Key
     - What varies across draws
     - Arguments
   * - ``GNM``
     - Links vary while their count stays fixed.
     - ``n=120, m=360``
   * - ``SWAP``
     - Rewire a copy of an existing graph while preserving each site's degree.
     - ``graph=graph, swaps=10, max_tries=500``
   * - ``RR``
     - Every vertex has degree ``d``. The product of n and d must be even.
     - ``n=120, d=6``
   * - ``CL``
     - Chung–Lu uses relative degree weights. Excluding loops can reduce expected degrees.
     - ``weights=[2, 10] * 60``
   * - ``RGG``
     - Sample points in a unit cube of dimension ``dim`` and join nearby sites.
     - ``n=120, radius=.14, dim=2``
   * - ``SBM``
     - Each block pair has its own edge probability.
     - ``sizes=[60, 60], p=p``
   * - ``DCSBM``
     - Within each block, vary each site's propensity to form links.
     - ``sizes=[60, 60], p=p, theta=[.5, 1.5] * 60``

TIGER uses a simple Bernoulli variant of the degree correction in
`Karrer and Newman (2011) <https://doi.org/10.1103/PhysRevE.83.016107>`_.
Multiply the block probability by the two endpoint propensities. Their
mean must be one in each block. A probability above one raises an error.

For a random comparison, draw a fresh ``SWAP`` graph from the same input
for each seed. Swaps can cancel or disconnect the graph. Supply
``edge_attributes`` for new links if the input carries edge data.
A finite sequence of swaps does not guarantee uniform sampling.

For a targeted comparison, use the same degree constraint in ``optimize``.
Here each site has two neighbors, and the objective is to shorten the
links without disconnecting the network.

.. code-block:: python

   import networkx as nx
   from graph_tiger.graphs import graph_loader
   from graph_tiger.evaluation import evaluate
   from graph_tiger.optimization import optimize

   graph = nx.cycle_graph([0, 4, 1, 5, 2, 6, 3, 7])
   sample = graph_loader('SWAP', graph=graph, swaps=2, seed=17)
   assert dict(sample.degree()) == dict(graph.degree())

   def length(g):
       return sum(abs(u - v) for u, v in g.edges)

   plan = optimize(graph, 'rewire_edge', 1, length, 'minimize',
                   mode='degree_preserving', budget_unit='swaps', connectivity='require')
   result = evaluate(graph, plan, metrics=length, trace='graph')
   print('Total length before and after', length(graph), result['scores']['length'])
   assert result['scores']['length'] < length(graph)

The toy graphs ``c4_2_bridge`` and ``c4_3_bridge`` preserve parallel links.
For a simple-graph plan, use ``graph_loader('c4_3_bridge', simple=True)``.
This records each count under ``multiplicity``. Set
``edge_fields={'strength': 'multiplicity'}`` when parallel links represent
additive strength. A failure of that projected edge removes all copies.


.. _network-inputs-datasets:

.. raw:: html

   <span id="datasets"></span>

.. _dataset-catalog:

Load a named dataset
--------------------

.. raw:: html

   <p>The same loader reads each dataset below. Except for karate, it fetches the required file when it is absent from the selected dataset directory; subsequent loads reuse the file. Built-in does not mean every dataset is already bundled or that the first load works offline.</p><pre><code>from graph_tiger.graphs import graph_loader

   G = graph_loader(&quot;ky2&quot;)
   power = graph_loader(&quot;electrical&quot;)
   internet = graph_loader(&quot;as_733&quot;)
   for name, graph in [("ky2", G), ("electrical", power), ("as_733", internet)]:
       print(name, "nodes", len(graph), "edges", graph.size())</code></pre><div class="table-scroll"><table><thead><tr><th>Loader key</th><th>Network</th><th>Preprocessing / notes</th></tr></thead><tbody><tr><td>karate</td><td>Zachary’s 34-node karate-club social network</td><td>Available through NetworkX; no download. Preserves its supplied edge weights.</td></tr><tr><td>ky2</td><td>Kentucky water-distribution network</td><td>Junction-to-junction pipe links, node positions, integer relabeling, largest connected component. Not a road network or a hydraulic simulator.</td></tr><tr><td>electrical</td><td>Western-US power-grid topology</td><td>Reads power.gml and retains its largest component; 4,941 nodes in the documented study.</td></tr><tr><td>as_733</td><td>Internet autonomous systems, AS-733 snapshot as19971108</td><td>Largest component; integer relabeling.</td></tr><tr><td>oregon_1</td><td>Internet autonomous systems, Oregon-1</td><td>Largest component; a different dataset from AS-733.</td></tr><tr><td>p2p_gnuetella08</td><td>Gnutella peer-to-peer network</td><td>Converts to undirected; largest component. Use this exact loader spelling.</td></tr><tr><td>wiki_vote</td><td>Wikipedia voting network</td><td>Converts to undirected; largest component. Vote direction is discarded.</td></tr><tr><td>email_eu_all</td><td>EU email network</td><td>Converts to undirected; largest component.</td></tr><tr><td>enron_email</td><td>Enron email network</td><td>Undirected edge list; largest component.</td></tr><tr><td>dblp</td><td>DBLP coauthorship network</td><td>Undirected edge list; largest component.</td></tr><tr><td>ca_grqc</td><td>General relativity / quantum cosmology collaborations</td><td>Undirected edge list; largest component.</td></tr><tr><td>ca_hep_th</td><td>High-energy theory collaborations</td><td>Undirected edge list; largest component.</td></tr><tr><td>ca_astro_ph</td><td>Astrophysics collaborations</td><td>Undirected edge list; largest component.</td></tr><tr><td>cit_hep_th</td><td>High-energy theory citations</td><td>Converts to undirected; largest component. Citation direction is discarded.</td></tr></tbody></table></div><p>Most empirical loaders retain only the largest connected component. That changes the population under study; their returned graphs are not necessarily the complete raw datasets. KY-2 contains 809 nodes in the documented experiments. <a href="guide-results/manifest.json">Recorded dataset fingerprints and preprocessing</a> identify the exact study inputs.</p>

Some source files include links from a node to itself. For example, the
AS-733 loader preserves those links. To use that graph with ``evaluate`` or
``optimize``, remove self-loops on a copy and keep the source graph for
comparison.

.. code-block:: python

   import networkx as nx
   from graph_tiger.graphs import graph_loader

   original = graph_loader("as_733")
   simple = original.copy()
   simple.remove_edges_from(list(nx.selfloop_edges(simple)))
   assert nx.number_of_selfloops(simple) == 0

.. _network-inputs-dataset-files:

.. raw:: html

   <span id="dataset-files"></span>

Dataset files and cache location
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <p>TIGER detects a source checkout by its <code>datasets/ky2.txt</code> file. Installed packages normally cache downloads in <code>~/.graph_tiger/datasets</code>. A download enters the cache only when the transfer completes. Retry a failed transfer by calling the loader again. The chosen directory must be writable for a missing-file download. Inspect the current location and source URLs, or select a writable directory before loading:</p><pre><code>from pathlib import Path
   from graph_tiger import graphs

   print(graphs.graph_dir)
   print(graphs.get_graph_urls()[&quot;ky2&quot;])

   cache = Path(&quot;data/tiger&quot;).resolve()
   cache.mkdir(parents=True, exist_ok=True)
   graphs.graph_dir = str(cache) + &quot;/&quot;
   G = graphs.graph_loader(&quot;ky2&quot;)</code></pre><p><code>get_graph_urls()</code> maps downloadable keys to a file URL and its original source URL. For offline use, put the expected files in the selected directory first; for example, <code>ky2.txt</code> and <code>power.gml</code>. A missing file still requires network access. Dataset loaders do not use generator parameters such as <code>n</code> to select a smaller sample.</p>

.. _network-inputs-toy-graphs:

.. raw:: html

   <span id="toy-graphs"></span>

Load a small toy graph
----------------------

.. raw:: html

   <p>These examples require no downloads and are useful for checking a measure or following individual simulation steps.</p><div class="table-scroll"><table><thead><tr><th>Key</th><th>Structure</th></tr></thead><tbody><tr><td>o4</td><td>Four isolated nodes</td></tr><tr><td>p4</td><td>Four-node path</td></tr><tr><td>s4</td><td>Four-node star</td></tr><tr><td>c4</td><td>Four-node cycle</td></tr><tr><td>k4-1</td><td>Four-node complete graph minus one edge</td></tr><tr><td>k4-2</td><td>Four-node complete graph</td></tr><tr><td>c4_no_bridge</td><td>Two disconnected four-node cycles</td></tr><tr><td>c4_1_bridge</td><td>Two cycles joined by one link</td></tr><tr><td>c4_2_bridge</td><td>Two cycles joined by two links</td></tr><tr><td>c4_3_bridge</td><td>Two cycles joined by three parallel links; returns a MultiGraph</td></tr></tbody></table></div><pre><code>from graph_tiger.graphs import graph_loader

   G = graph_loader(&quot;p4&quot;)
   print(list(G.edges()))</code></pre><p>The parallel-link example <code>c4_3_bridge</code> is an exception to the simple-graph convention. For unweighted vertex betweenness, parallel links represent one neighbor. Average edge betweenness divides the total by the number of individual links. Other measures, attacks and simulations may require a simple graph. Use a simple undirected graph for the main workflows in these guides.</p>

.. _network-inputs-your-own:

.. raw:: html

   <span id="your-own"></span>

.. _network-file:

.. _load-your-own-network:

Load a graph from a file
------------------------

For file input, choose a reader that preserves the information you will need. A list of links is enough for reachability. Travel times, node locations or isolated sites need extra fields or a richer file format.

Try the file readers on a small example
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you already have data, skip to the reader for your format and replace
its filename. Otherwise, run this once in an empty directory. It writes
the same three stops and two links in five formats. Run the readers from
that directory so Python can find the files.

.. code-block:: python
   :name: example-input-files

   from pathlib import Path
   import networkx as nx

   line = nx.path_graph(["001", "002", "003"])
   nx.write_edgelist(line, "network.edgelist", data=False)
   Path("edges.csv").write_text("source,target\n001,002\n002,003\n")
   nx.set_edge_attributes(line, {("001", "002"): 2.0, ("002", "003"): 1.0}, "weight")
   nx.write_weighted_edgelist(line, "weighted.edgelist")
   nx.write_graphml(line, "network.graphml")
   nx.write_gml(line, "network.gml")
   print("Sample files in", Path.cwd())

The first two files contain only connections. The last three also store
the travel time in minutes. Keeping the labels as strings preserves the
leading zeros in station codes.

.. _network-inputs-edge-list:

.. raw:: html

   <span id="edge-list"></span>

Read a two-column edge list
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <p>For a whitespace-separated file with one pair of node labels per line, use <code>nx.read_edgelist</code>. This example treats links as unweighted and keeps every component represented in the file. An edge list cannot represent isolated nodes unless you load those node IDs separately and add them with <code>G.add_nodes_from(node_ids)</code>.</p><pre><code>import networkx as nx
   from graph_tiger.measures import run_measure
   from graph_tiger.attacks import Attack

   G = nx.read_edgelist(&quot;network.edgelist&quot;, create_using=nx.Graph(),
                        nodetype=str, data=False)
   print(G.number_of_nodes(), G.number_of_edges())
   print(&quot;Self-loops:&quot;, nx.number_of_selfloops(G))
   print(&quot;Largest component:&quot;, run_measure(G, &quot;largest_connected_component&quot;))

   sim = Attack(G, attack=&quot;rnd_node&quot;, steps=min(5, len(G)), runs=1, seed=17)
   trajectory = sim.run_single_sim()
   print("Largest group from the initial state onward", trajectory)</code></pre><p>The simulation example assumes a nonempty simple graph without self-loops. Inspect your input before selecting a process; do not silently drop components or change edge meaning to make a method run. Labels remain strings here, so the original identifiers are retained.</p>

.. _network-inputs-other-formats:

.. raw:: html

   <span id="other-formats"></span>

Read CSV, weighted edges, GraphML, or GML
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. raw:: html

   <p>Choose the reader that matches the file’s actual format. For a CSV with headers <code>source,target</code>, preserve identifier text explicitly:</p><pre><code>import pandas as pd
   import networkx as nx

   edges = pd.read_csv(&quot;edges.csv&quot;, dtype={&quot;source&quot;: str, &quot;target&quot;: str})
   G = nx.from_pandas_edgelist(edges, source=&quot;source&quot;, target=&quot;target&quot;,
                              create_using=nx.Graph())
   print("Links read from CSV", list(G.edges()))</code></pre><p>With the sample CSV, the first station should still be <code>001</code>. If you have a separate site register, add those labels with <code>G.add_nodes_from</code> before counting stations. See <a href="measures.html#disconnected-graphs-and-singletons">how an isolated stop changes the answer</a>.</p><p>The following are alternative readers, not consecutive preprocessing steps. A weighted edge list contains three columns: source, target, and numeric weight. GraphML and GML can retain node and edge attributes, and may return directed or multigraph objects depending on the file.</p><pre><code>import networkx as nx

   weighted = nx.read_weighted_edgelist(&quot;weighted.edgelist&quot;, nodetype=str)
   graphml = nx.read_graphml(&quot;network.graphml&quot;)
   gml = nx.read_gml(&quot;network.gml&quot;)
   for graph in [weighted, graphml, gml]:
       print(list(graph.edges(data=True)))</code></pre><p>If you already have a NetworkX graph—from another generator, a database, or your own code—use that object directly. Preserve a node-order list such as <code>node_order = list(G.nodes())</code> when interpreting saved state arrays. For spatial figures, store physical coordinates as node attributes, for example <code>G.nodes["A"]["pos"] = (x, y)</code>, and state their units.</p>

.. _network-inputs-representation:

.. raw:: html

   <span id="representation"></span>

Check representation before analysis
------------------------------------

Before measuring the graph, compare its node count, edge count and direction with the data you started from. A change in any of these can alter what a score means.

.. raw:: html

   <p>Directed-to-undirected conversion discards direction; collapsing parallel edges discards multiplicity and needs an explicit rule for combining weights. Retaining only the largest component discards other nodes. Make these choices because they fit the study, not because the loader happens to do them. Disconnected graphs are valid inputs for some measures, but not for all path-based quantities.</p>

.. _network-inputs-section-1:

.. raw:: html

   <span id="section-1"></span>

.. _graph-weights:

Which operations read weights?
------------------------------

A rail link can have both a duration and a passenger count. Map the
attribute names once with ``edge_fields={'distance': 'minutes', 'strength': 'traffic'}``.
Routing then minimizes minutes and an adjacency spectrum uses traffic.
For a file read with ``read_weighted_edgelist``, choose the role explicitly,
for example ``edge_fields={'distance': 'weight'}``. Check that every link
has the selected attributes. See :ref:`weighted-plans` for the role table,
model defaults and a complete example of adding a new link.

.. raw:: html

    <p><a href="api-graphs.html">Graph loader API and source</a> · <a href="measures.html">Robustness measures</a></p>
