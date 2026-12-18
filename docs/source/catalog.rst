Network datasets and small graphs
=================================

Select a loader by the population and kind of relationship it represents.
Check :doc:`network-inputs` for component selection. Use the full graph
unless the analysis explicitly calls for a restriction. To build a
comparison network, :ref:`choose a generator <choosing-a-generator>`.

.. _network-inputs-datasets:

.. raw:: html

   <span id="datasets"></span>

.. _dataset-catalog:

.. _load-a-named-dataset:

Network datasets
----------------

Selecting the largest connected component changes the population in the
study. For example, the full general relativity collaboration network
includes **5,242 researchers** in 355 connected groups. The largest group
alone contains **4,158**.

.. code-block:: python

   from graph_tiger.graphs import graph_loader

   full = graph_loader("ca_grqc")
   largest = graph_loader("ca_grqc", largest_component=True)
   print(len(full), len(largest))
   assert (len(full), len(largest)) == (5242, 4158)

.. _preparing-the-karate-club-and-as-733-graphs:

.. _using-an-empirical-graph:

Selecting the largest component at load time excludes 1,084 researchers.
To keep everyone in the experiment, load all components and measure
the largest one afterward. By default, ``graph_loader`` removes the
12 self-loops in this dataset and keeps all 5,242 researchers.

.. code-block:: python

   from graph_tiger.evaluation import evaluate
   from graph_tiger.graphs import graph_loader

   graph = graph_loader("ca_grqc")
   report = evaluate(graph, metrics="largest_connected_component")
   assert (len(graph), graph.size()) == (5242, 14484)
   assert report["scores"]["largest_connected_component"] == 4158

To measure a quantity such as diameter only within the largest group,
set ``disconnected="largest_component"``. See
:ref:`which nodes count after a failure <choosing-a-population-and-a-structural-score>`.

For another experiment, choose a network by what one link represents.
For example, use ``ky2`` to study pipe connections or ``ca_grqc`` for
coauthorship. Check the component count and preprocessing before you
compare a result with the source data.

The counts below use the defaults for ``graph_loader``. They include
every node and component, count each undirected link once and exclude
self-loops. Use ``remove_self_loops=False`` to retain loops. For datasets
that record ordered pairs, use ``directed=True`` to preserve direction.

NetworkX supplies the karate club graph. TIGER includes five more
datasets in the Python package and downloads the rest on first use.

.. raw:: html

   <div class="table-scroll"><table id="dataset-sources">
   <thead><tr><th>Loader key</th><th>Network</th><th>Source</th><th>Nodes</th><th>Edges</th><th>Components</th><th>Preprocessing</th></tr></thead>
   <tbody>
   <tr><td><code>karate</code></td><td>Zachary’s karate club</td>
   <td><a href="https://networkx.org/documentation/stable/reference/generated/networkx.generators.social.karate_club_graph.html" aria-label="NetworkX dataset for Zachary’s karate club">NetworkX</a><br>Zachary (1977)</td>
   <td>34</td><td>78</td><td>1</td>
   <td>Keeps all 34 members, club labels and edge weights.</td></tr>
   <tr><td><code>ky2</code></td><td>Kentucky water distribution system KY 2</td>
   <td><a href="https://uknowledge.uky.edu/wdst/4/" aria-label="University of Kentucky dataset for Kentucky water distribution system KY 2">University of Kentucky</a><br>Hoagland (2016)</td>
   <td>809</td><td>1,110</td><td>1</td>
   <td>Keeps junctions, their coordinates and the pipes between them. Relabels junctions with integers.</td></tr>
   <tr><td><code>electrical</code></td><td>Western US power grid</td>
   <td><a href="https://konect.unamur.be/networks/opsahl-powergrid/" aria-label="KONECT dataset for Western US power grid">KONECT</a><br><a href="references.html#ref-watts1998collective">Watts and Strogatz (1998)</a></td>
   <td>4,941</td><td>6,594</td><td>1</td>
   <td>Reads transmission lines from <code>power.gml</code>.</td></tr>
   <tr><td><code>as_733</code></td><td>Internet autonomous systems, AS-733</td>
   <td><a href="https://snap.stanford.edu/data/as-733.html" aria-label="Stanford SNAP dataset for Internet autonomous systems, AS-733">Stanford SNAP</a></td>
   <td>3,015</td><td>5,156</td><td>1</td>
   <td>November 8, 1997 snapshot. Relabels nodes with integers and removes 383 self-loops.</td></tr>
   <tr><td><code>oregon_1</code></td><td>Internet autonomous systems, Oregon-1</td>
   <td><a href="https://snap.stanford.edu/data/oregon1.html" aria-label="Stanford SNAP dataset for Internet autonomous systems, Oregon-1">Stanford SNAP</a></td>
   <td>10,670</td><td>22,002</td><td>1</td>
   <td>Uses the March 31, 2001 snapshot.</td></tr>
   <tr><td><code>p2p_gnuetella08</code></td><td>Gnutella file sharing</td>
   <td><a href="https://snap.stanford.edu/data/p2p-Gnutella08.html" aria-label="Stanford SNAP dataset for Gnutella file sharing">Stanford SNAP</a></td>
   <td>6,301</td><td>20,777</td><td>2</td>
   <td>August 8, 2002 snapshot. Use <code>directed=True</code> for host-to-host arcs.</td></tr>
   <tr><td><code>wiki_vote</code></td><td>Wikipedia adminship votes</td>
   <td><a href="https://snap.stanford.edu/data/wiki-Vote.html" aria-label="Stanford SNAP dataset for Wikipedia adminship votes">Stanford SNAP</a></td>
   <td>7,115</td><td>100,762</td><td>24</td>
   <td>Use <code>directed=True</code> for voter to candidate.</td></tr>
   <tr><td><code>email_eu_all</code></td><td>Email at a European research institution</td>
   <td><a href="https://snap.stanford.edu/data/email-EuAll.html" aria-label="Stanford SNAP dataset for Email at a European research institution">Stanford SNAP</a></td>
   <td>265,214</td><td>364,481</td><td>15,836</td>
   <td>Removes 1,089 self-loops. Use <code>directed=True</code> for sender to recipient.</td></tr>
   <tr><td><code>enron_email</code></td><td>Enron email</td>
   <td><a href="https://snap.stanford.edu/data/email-Enron.html" aria-label="Stanford SNAP dataset for Enron email">Stanford SNAP</a></td>
   <td>36,692</td><td>183,831</td><td>1,065</td>
   <td>Reads undirected links between email addresses.</td></tr>
   <tr><td><code>dblp</code></td><td>DBLP coauthorship</td>
   <td><a href="https://snap.stanford.edu/data/com-DBLP.html" aria-label="Stanford SNAP dataset for DBLP coauthorship">Stanford SNAP</a></td>
   <td>317,080</td><td>1,049,866</td><td>1</td>
   <td>Reads undirected links between coauthors.</td></tr>
   <tr><td><code>ca_grqc</code></td><td>General relativity and quantum cosmology collaborations</td>
   <td><a href="https://snap.stanford.edu/data/ca-GrQc.html" aria-label="Stanford SNAP dataset for General relativity and quantum cosmology collaborations">Stanford SNAP</a></td>
   <td>5,242</td><td>14,484</td><td>355</td>
   <td>Removes 12 self-loops.</td></tr>
   <tr><td><code>ca_hep_th</code></td><td>High-energy physics theory collaborations</td>
   <td><a href="https://snap.stanford.edu/data/ca-HepTh.html" aria-label="Stanford SNAP dataset for High-energy physics theory collaborations">Stanford SNAP</a></td>
   <td>9,877</td><td>25,973</td><td>429</td>
   <td>Removes 25 self-loops.</td></tr>
   <tr><td><code>ca_astro_ph</code></td><td>Astrophysics collaborations</td>
   <td><a href="https://snap.stanford.edu/data/ca-AstroPh.html" aria-label="Stanford SNAP dataset for Astrophysics collaborations">Stanford SNAP</a></td>
   <td>18,772</td><td>198,050</td><td>290</td>
   <td>Removes 60 self-loops.</td></tr>
   <tr><td><code>cit_hep_th</code></td><td>High-energy physics theory citations</td>
   <td><a href="https://snap.stanford.edu/data/cit-HepTh.html" aria-label="Stanford SNAP dataset for High-energy physics theory citations">Stanford SNAP</a></td>
   <td>27,770</td><td>352,285</td><td>143</td>
   <td>Removes 39 self-loops. Use <code>directed=True</code> for citing to cited paper.</td></tr>
   </tbody></table></div>

The `dataset manifest <guide-results/manifest.json>`_ records file
fingerprints for the four network files in the :ref:`experiment download <core-rerun>`.
The case study scripts record which components and links they keep.

.. _network-inputs-dataset-files:

.. raw:: html

   <span id="dataset-files"></span>

Dataset files and cache location
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Python package includes ``ky2``, ``electrical``, ``as_733``, ``oregon_1``
and ``p2p_gnuetella08``. On first use, TIGER copies the requested file
to ``~/.graph_tiger/datasets`` without contacting the network. A source
checkout uses its own ``datasets`` directory.

To use a different directory, set ``graph_dir`` before loading a graph.
It accepts a path object or a string with or without a trailing separator.
For offline use, put the files you need in that directory first.
The first URL for each key gives the expected filename.

.. code-block:: python

   from pathlib import Path
   from graph_tiger import graphs

   print(graphs.graph_dir)
   print(graphs.get_graph_urls()["ky2"])

   cache = Path("data/tiger").resolve()
   cache.mkdir(parents=True, exist_ok=True)
   graphs.graph_dir = cache
   G = graphs.graph_loader("ky2")

TIGER downloads missing files in a custom directory. Only completed,
nonempty downloads enter the cache. Call the loader again to retry a
failed transfer. If a file already in the cache is empty, replace it
or remove it before retrying.

.. _network-inputs-toy-graphs:

.. raw:: html

   <span id="toy-graphs"></span>

.. _load-a-small-toy-graph:

Small example graphs
--------------------

.. raw:: html

   <p>Small networks provide known outcomes for checking a calculation. On a path (<code>p4</code>), losing any link splits the network. On a cycle (<code>c4</code>), the other three links still connect all four sites. To see how a single link holds two groups together, compare <code>c4_no_bridge</code> with <code>c4_1_bridge</code>. All the examples below work offline.</p><div class="table-scroll"><table><thead><tr><th>Key</th><th>Structure</th></tr></thead><tbody><tr><td>o4</td><td>Four isolated nodes</td></tr><tr><td>p4</td><td>Four-node path</td></tr><tr><td>s4</td><td>Four-node star</td></tr><tr><td>c4</td><td>Four-node cycle</td></tr><tr><td>k4-1</td><td>Four-node complete graph minus one edge</td></tr><tr><td>k4-2</td><td>Four-node complete graph</td></tr><tr><td>c4_no_bridge</td><td>Two disconnected four-node cycles</td></tr><tr><td>c4_1_bridge</td><td>Two cycles joined by one link</td></tr><tr><td>c4_2_bridge</td><td>Two cycles joined by two parallel links (MultiGraph)</td></tr><tr><td>c4_3_bridge</td><td>Two cycles joined by three parallel links (MultiGraph)</td></tr></tbody></table></div><pre><code>from graph_tiger.graphs import graph_loader

   G = graph_loader(&quot;p4&quot;)
   print(list(G.edges()))</code></pre><p>The three links form the path 0–1–2–3. Change the key to <code>c4</code> and trace the cycle 0–1–3–2–0. Both graphs have four sites. Only the cycle gives every site two neighbors.</p><p>Both <code>c4_2_bridge</code> and <code>c4_3_bridge</code> preserve parallel links. For a plan that needs a simple graph, pass <code>simple=True</code> to <code>graph_loader</code>. Each projected edge records its original link count in <code>multiplicity</code>. Removing that edge removes the entire connection.</p>
