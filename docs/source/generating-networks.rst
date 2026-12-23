.. _generating-networks:

Synthetic networks
==================

A **generative model** specifies how nodes and links form. Generating
many networks under the same rules lets us test which patterns those
rules can explain and how much the results vary by chance.

Two networks with the same number of nodes and links can look quite
different. In one, most nodes have about the same number of neighbors.
In the other, a few nodes have many more neighbors than the rest.
These highly connected nodes are called **hubs**.

.. _network-inputs-generators:

.. raw:: html

   <span id="generators"></span>

.. _generate-a-synthetic-network:

Synthetic graph generators
--------------------------

To compare networks of the same size, start with the fixed edge
count model (``GNM``). It places ``m`` links among ``n`` nodes by choosing
distinct pairs uniformly at random. Pass the model key and its
parameters to ``graph_loader``.

.. code-block:: python

   from graph_tiger.graphs import graph_loader

   graph = graph_loader("GNM", n=100, m=200, seed=17)
   print(graph.number_of_nodes(), graph.number_of_edges())

Reuse the same ``seed`` to repeat a draw or change it to sample
another network. Every draw has 100 nodes and 200 links, but each
node’s **degree** (its number of neighbors) can differ across draws.

For one-way links, pass ``directed=True`` to ``ER``, ``GNM``, ``SBM``
or ``DCSBM``. With ``GNM`` the same 100 nodes now allow 9,900 ordered
pairs. In a block model, row *i*, column *j* gives the probability of
an arc from block *i* to block *j*. The reverse probability can differ.
The ``SWAP`` generator follows the input graph’s direction.

Block sizes can come from a NumPy array. TIGER widens each count
before adding them. For example, two blocks of 150 nodes produce
300 nodes even if the array stores each count as an 8-bit integer.

.. _what-should-stay-the-same:

.. _choosing-a-generator:

Choosing a generator
--------------------

Choose a model according to what you want to hold fixed and what
you want to explain.

* To study how the arrangement of links affects a network with
  **known hubs**, use ``SWAP``. It exchanges link endpoints in a copy
  of the network while preserving each node’s degree.
* To study **how hubs form**, try preferential attachment (``BA``).
  Each new node is more likely to connect to nodes that already
  have many neighbors.

The table lists the models available through ``graph_loader``.
Use the key in parentheses with the arguments in the last column.
The ``SWAP`` example uses ``graph`` from above.

.. raw:: html

   <div class="table-scroll"><table id="generator-models" aria-label="Choosing a network generator">
   <colgroup><col style="width:30%"><col style="width:44%"><col></colgroup>
   <thead><tr><th scope="col">Model and source</th><th scope="col">When to use it</th><th scope="col">Example arguments</th></tr></thead>
   <tbody>
   <tr><td>Fixed edge count (<code>GNM</code>)<br><a href="references.html#ref-erdos1959random">Erdős and Rényi (1959)</a></td>
   <td>Keep the <strong>number of links</strong> fixed. Choose exactly <code>m</code> pairs of nodes uniformly at random.</td>
   <td><code>n=100</code>, <code>m=200</code></td></tr>
   <tr><td>Degree-preserving swaps (<code>SWAP</code>)<br><a href="references.html#ref-maslov2002specificity">Maslov and Sneppen (2002)</a></td>
   <td>Keep <strong>each node’s degree</strong> fixed. Swap link endpoints at random in a copy of the input graph.</td>
   <td><code>graph=graph</code>, <code>swaps=30</code>, <code>max_tries=500</code></td></tr>
   <tr><td>Erdős–Rényi (<code>ER</code>)<br><a href="references.html#ref-gilbert1959random">Gilbert (1959)</a></td>
   <td>Give each pair the <strong>same chance</strong> <code>p</code> of connecting independently. The link count can vary.</td>
   <td><code>n=100</code>, <code>p=0.05</code></td></tr>
   <tr><td>Random regular (<code>RR</code>)<br><a href="references.html#ref-steger1999generating">Steger and Wormald (1999)</a></td>
   <td>Give all <code>n</code> nodes the <strong>same degree</strong> <code>d</code>. The product of <code>n</code> and <code>d</code> must be even.</td>
   <td><code>n=100</code>, <code>d=6</code></td></tr>
   <tr><td>Expected degree (<code>CL</code>)<br><a href="references.html#ref-chung2002connected">Chung and Lu (2002)</a></td>
   <td>Model <strong>unequal degrees</strong> without fixing them. Give higher weights to nodes likely to have more links.</td>
   <td><code>weights=[2, 10] * 50</code></td></tr>
   <tr><td>Preferential attachment (<code>BA</code>)<br><a href="references.html#ref-barabasi1999emergence">Barabási and Albert (1999)</a></td>
   <td>Study how <strong>hubs emerge</strong>. Each newcomer adds <code>m</code> links, favoring well-connected nodes.</td>
   <td><code>n=100</code>, <code>m=3</code></td></tr>
   <tr><td>Clustered scale-free (<code>CSF</code>)<br><a href="references.html#ref-holme2002growing">Holme and Kim (2002)</a></td>
   <td>Model <strong>triangle formation during growth</strong>. Newcomers add <code>m</code> links and try to close triangles with probability <code>p</code>.</td>
   <td><code>n=100</code>, <code>m=3</code>, <code>p=0.3</code></td></tr>
   <tr><td>Small world (<code>WS</code>)<br><a href="references.html#ref-watts1998collective">Watts and Strogatz (1998)</a></td>
   <td>Test how <strong>shortcuts</strong> affect travel. Start with an even number <code>m</code> of neighbors per node on a ring. Rewire each link with probability <code>p</code>.</td>
   <td><code>n=100</code>, <code>m=4</code>, <code>p=0.1</code></td></tr>
   <tr><td>Random geometric (<code>RGG</code>)<br><a href="references.html#ref-penrose2003random">Penrose (2003)</a></td>
   <td>Model a <strong>distance limit</strong> such as radio range. In two dimensions, place nodes at random in a unit square and link pairs within <code>radius</code>.</td>
   <td><code>n=100</code>, <code>radius=0.14</code>, <code>dim=2</code></td></tr>
   <tr><td>Stochastic block model (<code>SBM</code>)<br><a href="references.html#ref-holland1983stochastic">Holland et al. (1983)</a></td>
   <td>Model <strong>groups</strong>. The diagonal of <code>p</code> sets link probabilities within groups. Other entries apply between groups.</td>
   <td><code>sizes=[50, 50]</code>,<br><code>p=[[.1, .01], [.01, .1]]</code></td></tr>
   <tr><td>Degree-corrected block model (<code>DCSBM</code>)<br><a href="references.html#ref-karrer2011stochastic">Karrer and Newman (2011)</a></td>
   <td>Allow <strong>hubs within groups</strong>. Multiply the group probability by the two members’ weights in <code>theta</code>.</td>
   <td><code>sizes=[50, 50]</code>,<br><code>p=[[.1, .01], [.01, .1]]</code>,<br><code>theta=[.5, 1.5] * 50</code></td></tr>
   <tr><td>Company network (<code>ENT</code>)<br><a href="api-graphs.html#graph_tiger.graphs.enterprise">TIGER model</a></td>
   <td>Model <strong>directed connections to shared servers</strong> for <a href="lateral.html">lateral movement</a>. The server selection probability halves at rank <code>hubs</code>. Each node also draws <code>peers</code> random neighbors.</td>
   <td><code>n=500</code>, <code>servers=0.03</code>,<br><code>hubs=9</code>, <code>peers=2</code></td></tr>
   </tbody></table></div>

For ``ENT``, ``largest_component=True`` keeps the largest weakly
connected component. TIGER ignores direction when finding that
component and preserves the directions of its links.

.. rst-class:: practice

   **Practice**  :doc:`Compare clustering and degrees across models <tutorial-generate>`
