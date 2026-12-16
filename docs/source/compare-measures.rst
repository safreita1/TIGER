Comparing robustness measures
=============================

Eight passengers need to get from 0 to 3 on the line 0–1–2–3 while
station 1 is closed. Either proposed bypass reconnects all three open
stations and has eight seats. Which one should the operator build?

Each original link takes six minutes and has four seats. The bypass
to station 2 takes four minutes, followed by the six-minute train to
station 3. The direct bypass to station 3 takes twelve minutes.
Use three measures to compare the two proposals.

* **Pair retention** is the share of previously connected pairs that
  can still travel. Either bypass connects the three open stations,
  so three of the six original pairs remain connected.
* **Trip time** adds the minutes along the fastest available route
  from 0 to 3. Going via 2 takes 4 + 6 = **10 minutes**.
* **Delivery fraction** divides the number who can board by the
  number who want to travel. The train from 2 to 3 has only four
  seats. The direct bypass has room for all eight passengers.

.. list-table:: Eight passengers traveling from 0 to 3
   :header-rows: 1

   * - Bypass
     - Original pairs retained
     - Minutes
     - Delivery fraction
   * - 0–2
     - 3 of 6
     - 10
     - 4/8 = 50%
   * - 0–3
     - 3 of 6
     - 12
     - 8/8 = 100%

The two-minute saving helps the people who board. If everyone must
travel, the direct link wins. The connectivity tie hides both effects.
Report the quantity you want to improve and one that could get worse.

``evaluate`` applies the closure to a temporary copy. To check how many
passengers the trains can carry, close station 1 on the graph passed
to ``delivery`` as well. Read the trip time from the route it selects.

.. code-block:: python

   import networkx as nx
   from graph_tiger.service import delivery
   from graph_tiger.evaluation import evaluate

   line = nx.path_graph(4)
   nx.set_edge_attributes(line, 6, 'minutes')
   nx.set_edge_attributes(line, 4, 'seats')
   fields = {'distance': 'minutes', 'capacity': 'seats'}
   for stop, minutes, seats in [(2, 4, 8), (3, 12, 8)]:
       graph = line.copy()
       graph.add_edge(0, stop, minutes=minutes, seats=seats)
       report = evaluate(graph, scenarios={'remove_nodes': [1]}, metrics='reachable_pair_retention')
       graph.remove_node(1)
       result = delivery(graph, [(0, 3, 8)], edge_fields=fields)
       time = nx.path_weight(graph, result['paths'][0], 'minutes')
       fraction = result['delivery_fraction']
       print(stop, report['scores'], time, fraction)
       assert report['scores']['reachable_pair_retention'] == .5
       assert (time, fraction) == ((10, .5) if stop == 2 else (12, 1))

.. _measures-measure-reference:

.. raw:: html

   <span id="measure-reference"></span>

.. _measure-conventions-at-a-glance:

Measure definitions
-------------------

For the bypass decision, the trip from 0 to 3 mattered. Now suppose
the operator wants to know the longest trip between **any** two open
stations. The **diameter** with the 0–2 bypass is ten minutes.
With the 0–3 bypass, the longest trip is now 0–3–2, which takes
12 + 6 = **18 minutes**. The bypass that seats everyone also
leaves the network with the longer worst-case trip.

Choose a measure below to see a worked example. Pass its key to
``run_measure``. Check how it handles disconnected graphs and which
:ref:`role to map in edge_fields <edge-weight-roles>`. Without a mapping, each
link contributes one. To include passenger counts and seat limits,
see :doc:`service`.

.. raw:: html

   <div class="table-scroll"><table>
   <thead><tr><th>Measure key</th><th>What it measures</th><th>Disconnected graphs</th><th style="width: 7.5rem">Edge role</th></tr></thead>
   <tbody>
   <tr><td><a href="measures.html#when-a-link-closes"><code class="literal">largest_connected_component</code></a></td><td>Number of nodes in the largest component</td><td>Largest remaining component</td><td>None</td></tr>
   <tr><td><a href="reachability.html#how-many-failures-can-a-route-tolerate"><code class="literal">node_connectivity</code></a> / <a href="reachability.html#how-many-failures-can-a-route-tolerate"><code class="literal">edge_connectivity</code></a></td><td>Fewest stations or links whose loss disconnects the network</td><td>0 when already disconnected</td><td>None</td></tr>
   <tr><td><a href="distances.html#one-site-all-sites-or-the-worst-trip"><code class="literal">diameter</code></a></td><td>Maximum shortest-path distance</td><td>Undefined</td><td><code>distance</code></td></tr>
   <tr><td><a href="measures.html#measuring-delays-on-a-weighted-graph"><code class="literal">average_distance</code></a></td><td>Mean shortest-path distance</td><td>Undefined</td><td><code>distance</code></td></tr>
   <tr><td><a href="measures.html#when-a-link-closes"><code class="literal">average_inverse_distance</code></a></td><td>Mean reciprocal shortest-path distance (global efficiency)</td><td>Unreachable pairs contribute 0</td><td><code>distance</code></td></tr>
   <tr><td><a href="centrality.html#average-vertex-betweenness"><code class="literal">average_vertex_betweenness</code></a></td><td>Mean unnormalized vertex betweenness</td><td>Unreachable pairs contribute 0</td><td><code>distance</code></td></tr>
   <tr><td><a href="centrality.html#which-links-carry-the-most-trips"><code class="literal">average_edge_betweenness</code></a></td><td>Mean unnormalized edge betweenness</td><td>Unreachable pairs contribute zero</td><td><code>distance</code></td></tr>
   <tr><td><a href="communities.html#do-collaborators-know-one-another"><code class="literal">average_clustering_coefficient</code></a></td><td>Mean local clustering, in [0,1]</td><td>Nodes with fewer than two neighbors contribute zero</td><td><code>strength</code></td></tr>
   <tr><td><a href="adjacency.html#what-changes-when-a-link-breaks"><code class="literal">spectral_radius</code></a></td><td>Largest absolute value of an adjacency eigenvalue</td><td>Defined, but not a connectivity indicator alone</td><td><code>strength</code></td></tr>
   <tr><td><a href="adjacency.html#what-changes-when-a-link-breaks"><code class="literal">spectral_gap</code></a></td><td>Largest minus second-largest adjacency eigenvalue</td><td>Can remain positive despite disconnection</td><td><code>strength</code></td></tr>
   <tr><td><a href="adjacency.html#what-changes-when-a-link-breaks"><code class="literal">natural_connectivity</code></a></td><td>Natural log of the mean of the exponentiated adjacency eigenvalues</td><td>Defined across all components</td><td><code>strength</code></td></tr>
   <tr><td><a href="adjacency.html#spectral-scaling"><code class="literal">spectral_scaling</code></a></td><td>Log-scale residual for odd closed walks</td><td>Requires connected positive-strength links and an odd cycle</td><td><code>strength</code></td></tr>
   <tr><td><a href="adjacency.html#spectral-scaling"><code class="literal">generalized_robustness_index</code></a></td><td>Spectral scaling with a selectable rank</td><td>Same conditions as spectral scaling</td><td><code>strength</code></td></tr>
   <tr><td><a href="laplacian.html#algebraic-connectivity"><code class="literal">algebraic_connectivity</code></a></td><td>Second-smallest Laplacian eigenvalue</td><td>Zero</td><td><code>conductance</code></td></tr>
   <tr><td><a href="laplacian.html#counting-alternative-trees"><code class="literal">number_spanning_trees</code></a></td><td>Tree count or sum of the products of edge conductances in each tree</td><td>0 when disconnected</td><td><code>conductance</code></td></tr>
   <tr><td><a href="laplacian.html#effective-graph-resistance"><code class="literal">effective_resistance</code></a></td><td>Sum over unordered-pair resistances</td><td>Infinite for disconnected graphs, zero for a singleton</td><td><code>conductance</code></td></tr>
   </tbody></table></div>

See the `measure reference <references.html#ref-ellens2013graph>`_ for
definitions and :ref:`accuracy and runtime <approximation-and-runtime>`
for measures that support sampling or a partial spectrum.

As a sensitivity check, double every trip time and leave seat counts
alone. Reachability stays fixed and every inverse travel time halves.
Double the population by copying the network as a second disconnected
line and the number of reachable pairs doubles, but the fraction falls.
A comparison across cities needs both units and a population.

With a choice of outcomes and a budget, we can :doc:`select a plan <optimize-measures>`.

.. rst-class:: practice

   **Practice**  :doc:`Measuring network performance <tutorial-measure>` · :doc:`Modeling network service <tutorial-bottlenecks>`
