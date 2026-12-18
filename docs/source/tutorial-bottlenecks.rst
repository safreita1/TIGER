Modeling network service
========================

A **bottleneck** is a link whose limited capacity restricts service along
the routes that use it. Increasing that capacity can let more passengers
travel even when the set of routes stays the same.

On the line **0–1–2–3**, six passengers travel from 0 to 2 and four from 1
to 3. Both groups need link 1–2, which has just five seats. Increase its
capacity while keeping every route open.

.. rst-class:: lesson-start

About 10 minutes · Builds on :doc:`Route choice and seats <tutorial-weights>`

How many passengers can actually travel?
----------------------------------------

Each trip is an origin, a destination and a passenger count.
The first loop changes only the seats on link 1–2. The attribute
``capacity`` sets that limit without a separate mapping. Links without
it have no seat limit. Then the script
adds a bypass, lists a primary and a backup route for each group,
and blocks 1–2. Both groups must now use the same seven-seat bypass.

Run ``python route_capacity.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/route_capacity.py
   :language: python

:download:`Download route_capacity.py <../../examples/route_capacity.py>`

Checking the result
-------------------

For five, eight and ten seats the reachable demand stays at ten.
Delivery rises from five to eight to ten. The groups share the
bottleneck in proportion to their requests. With five seats, the
first gets 5 × 6/10 = 3 and the second gets 5 × 4/10 = 2.
TIGER treats demand as divisible, so eight seats give shares of 4.8
and 3.2. Read these as amounts of service.
When the primary link closes,
both trips take the bypass. The seven seats there cap their combined
delivery at seven.

**Try it.** To test a station limit, insert two lines after the loop and
before adding the bypass. Use ``nx.set_node_attributes(graph, 10,
'places')`` to give each station ten places, then set
``graph.nodes[1]['places'] = 4``. Call ``delivery(graph, trips,
node_capacity='places')``. Both groups need station 1, so only four
passengers travel despite the ten seats on the middle link.

**In the guide**  `Distances and alternative routes <measures.html#distances-and-alternative-routes>`__ · :doc:`service`

**Applications**  :doc:`study-roads` · :doc:`study-supply`

**Next**  :doc:`Which network survives the first few closures? <tutorial-removals>`
