Generating networks
===================

The karate club has 34 members and 78 friendships. Pick a member and
look at their friends. How many of those friends also know each other?
The club's friendship map gives us an answer. To tell whether that
answer is unusually high, we need other clubs to compare it with.

A **generative model** is a set of rules for building a network.
One simple rule is to assign the 78 friendships to randomly chosen
pairs of members. We can generate hundreds of clubs this way and see
how often tight circles of friends arise by chance.

What should stay the same?
--------------------------

To measure how tightly a member's friends cluster, count the fraction
of pairs among them who are also friends. This is the member's
**clustering coefficient**. With three friends there are three possible
pairs. If two of those pairs are friends, the score is 2/3. Members
with fewer than two friends score zero.

The club average is **0.57**. What we expect by chance depends on
which features of the club we keep.

* **Keep the number of friendships.** The ``GNM`` model picks 78 pairs
  at random from all possible pairs of members. Anyone could end up
  with many friends or just a few.
* **Also keep each member's friend count.** One member has 17 friends
  and another has just one. To see how much that variation matters,
  ``SWAP`` exchanges partners between pairs of friendships. Each member
  keeps the same number of friends, called their **degree**.

Use ``graph_loader`` to generate 50 networks under each rule. Vary
the random ``seed`` to get a new draw and reuse it to repeat that draw.
For ``GNM``, take the number of members (``n``) and friendships (``m``)
from the club.

For ``SWAP``, start each time from the original club and allow up to
1,000 attempts to complete 100 swaps. Swaps can disconnect the graph.
Here we choose them at random. If the goal is to improve a score, you
can :doc:`choose which links to swap <rewiring>`.

We count every friendship equally, regardless of how often the members
interact. That lets us leave new links unweighted with
``edge_attributes={}``.

.. code-block:: python

   from statistics import mean
   import networkx as nx
   from graph_tiger.graphs import graph_loader

   club = graph_loader("karate")
   random_scores = []
   swap_scores = []
   for seed in range(50):
       random_club = graph_loader("GNM", n=len(club), m=club.size(), seed=seed)
       rewired = graph_loader("SWAP", graph=club, swaps=100, max_tries=1000,
                              edge_attributes={}, seed=seed)
       random_scores.append(nx.average_clustering(random_club))
       swap_scores.append(nx.average_clustering(rewired))

   print("Club", nx.average_clustering(club))
   print("GNM", mean(random_scores), "SWAP", mean(swap_scores))

Clustering averaged **0.14** with random pairs and **0.36** when we
kept each member's degree. Preserving the friend counts closed about
half the gap between 0.14 and the club's **0.57**. What else might
bring friends together?

.. _network-inputs-generators:

.. raw:: html

   <span id="generators"></span>

.. _generate-a-synthetic-network:

Synthetic graph generators
--------------------------

A friend might introduce you to another friend. To explore that idea,
grow two clubs to 100 members each. In the ``BA`` model, newcomers are
more likely to meet popular members. In ``CSF``, a newcomer can also
befriend a friend of someone they just met, forming a triangle.

Compare those growth rules with two models that start with all 100
members. In ``ER``, each pair has the same chance of meeting. In ``WS``,
members start out linked to their neighbors on a ring, then some
links move to random destinations.

.. code-block:: python

   import networkx as nx
   from graph_tiger.graphs import graph_loader

   ER = graph_loader("ER", n=100, p=0.05, seed=17)
   WS = graph_loader("WS", n=100, m=4, p=0.1, seed=17)
   BA = graph_loader("BA", n=100, m=3, seed=17)
   CSF = graph_loader("CSF", n=100, m=3, p=0.3, seed=17)
   for name, graph in [("ER", ER), ("WS", WS), ("BA", BA), ("CSF", CSF)]:
       score = nx.average_clustering(graph)
       print(name, "edges", graph.size(), "clustering", round(score, 3))

In this draw, clustering was **0.14** for ``BA`` and **0.21** for
``CSF``. The clubs had nearly the same number of friendships, 291
and 289. The ring model (``WS``) had even higher clustering, **0.365**
with just 200 links. Random pairs (``ER``) gave **0.028** with 213 links.
Neighbors on the ring already share friends before rewiring.

Introductions and proximity can both produce tight circles. These
four draws have different link counts, so repeat the comparison at
:doc:`similar densities <tutorial-generate>` before attributing the
difference to a particular rule.

.. _choosing-a-generator:

Choosing a generator
--------------------

Suppose the 100 members of our simulated club train in two classes
of 50, one in the morning and one in the evening. People in the same
class meet more often. Could that alone produce tight circles of friends?

To explore this idea, use a **stochastic block model** (``SBM``).
Each class is a group, or *block*. Give two members a 10% chance of
becoming friends if they attend the same class and a 1% chance if
they attend different classes. These are assumptions we can vary.
If some members also make friends more easily than others in their
class, try the degree-corrected model (``DCSBM``).

For a comparison with an existing network, start with what you want
to keep fixed, as we did with ``GNM`` and ``SWAP``. To test an explanation
for a pattern, look for a rule that could produce it, such as growth,
proximity or group membership.

Use the abbreviation in parentheses as the key for ``graph_loader``.
Pass the example arguments from the same row.
Where a model takes ``n``, it specifies the number of nodes.
For the two classes, the call is
``graph_loader("SBM", sizes=[50, 50], p=[[.1, .01], [.01, .1]])``.

.. raw:: html

   <div class="table-scroll"><table id="generator-models" aria-label="Choosing a network generator">
   <colgroup><col style="width:30%"><col style="width:44%"><col></colgroup>
   <thead><tr><th scope="col">Model and source</th><th scope="col">When to use it</th><th scope="col">Example arguments</th></tr></thead>
   <tbody>
   <tr><td>Fixed edge count (<code>GNM</code>)<br><a href="references.html#ref-erdos1959random">Erdős and Rényi (1959)</a></td>
   <td>Keep the <strong>number of links</strong> fixed. Choose exactly <code>m</code> pairs of nodes uniformly at random.</td>
   <td><code>n=34</code>, <code>m=78</code></td></tr>
   <tr><td>Degree-preserving swaps (<code>SWAP</code>)<br><a href="references.html#ref-maslov2002specificity">Maslov and Sneppen (2002)</a></td>
   <td>Keep <strong>each node’s degree</strong> fixed. Swap link endpoints at random in a copy of <code>club</code> from the first example.</td>
   <td><code>graph=club</code>, <code>swaps=100</code>, <code>max_tries=1000</code>, <code>edge_attributes={}</code></td></tr>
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
   <td>Model <strong>introductions through friends</strong>. Newcomers add <code>m</code> links and try to close triangles with probability <code>p</code>.</td>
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
   </tbody></table></div>

Two draws can have similar clustering and still put the triangles in
different places. A :doc:`network drawing <drawing-networks>` shows which
sites share links and which ones stand apart.

.. rst-class:: practice

   **Practice**  :doc:`Generating networks <tutorial-generate>`
