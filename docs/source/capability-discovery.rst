Capability discovery
====================

Use TIGER’s discovery functions to explore the datasets and methods
available in your installed version. Once you have a network, you can
check which measures, attacks, defenses, and simulations support its structure.

Available datasets and methods
------------------------------

Each function returns a list of names. For example, ``tiger.get_datasets()``
includes ``"karate"``. Use ``tiger.load_graph("karate")`` to load Zachary’s
karate club network.

.. list-table::
   :header-rows: 1

   * - Function
     - What it lists
     - Example
   * - ``tiger.get_datasets()``
     - :doc:`Built-in datasets <catalog>`
     - ``"karate"``
   * - ``tiger.get_generators()``
     - Models for :doc:`generating synthetic networks <generating-networks>`
     - ``"BA"``
   * - ``tiger.get_measures()``
     - :doc:`Measures <robustness>` of networks, nodes, and edges
     - ``"degree"``
   * - ``tiger.get_attacks()``
     - :doc:`Attacks <attacks>` that remove nodes or edges
     - ``"random_node"``
   * - ``tiger.get_defenses()``
     - :doc:`Defenses <defenses>` that protect nodes, add edges, or rewire connections
     - ``"add_edge_random"``
   * - ``tiger.get_simulations()``
     - :doc:`Models <processes>` you can run with ``tiger.simulate``
     - ``"SIR"``

You can browse datasets, generators, and simulations before loading a network.

.. code-block:: python

   import graph_tiger as tiger

   print(tiger.get_datasets())
   print(tiger.get_generators())
   print(tiger.get_simulations())

Filtering by graph
------------------

By default, ``get_measures``, ``get_attacks``, and ``get_defenses`` list
methods for undirected networks. Pass a NetworkX graph to account for
edge direction and connectivity.

Use ``target="node"`` or ``target="edge"`` to narrow the list further.
For measures, ``target="graph"`` lists scores for the network as a whole.

In the directed network **A → B → C**, each arrow represents a one-way
connection. The following calls list methods that apply to individual nodes.

.. code-block:: python
   :class: example-sequence

   import networkx as nx
   import graph_tiger as tiger

   graph = nx.DiGraph([("A", "B"), ("B", "C")])

   print(tiger.get_measures(graph, target="node"))
   print(tiger.get_attacks(graph, target="node"))
   print(tiger.get_defenses(graph, target="node"))
   assert "diameter" not in tiger.get_measures(graph)

All three lists include ``"pagerank"`` but omit ``"eigenvector"``. On a
directed graph, TIGER offers eigenvector ranking only when every node can
reach every other node by following the arrows. Adding **C → A** creates
the missing return path. This also makes the diameter well defined,
since every ordered pair now has a finite distance.

.. code-block:: python
   :class: example-sequence

   graph.add_edge("C", "A")
   print("eigenvector" in tiger.get_measures(graph, target="node"))  # True
   assert "diameter" in tiger.get_measures(graph)

Checking required inputs
------------------------

A method can support your graph and still need more information.
For instance, a delivery calculation needs the trips people want to
make. All six functions accept ``details=True`` to return a dictionary
of descriptions keyed by name.

.. code-block:: python
   :class: example-sequence

   measures = tiger.get_measures(graph, details=True)
   print(measures["delivered"]["required"])      # ('trips',)
   print(measures["delivered"]["edge_roles"])    # ('distance', 'capacity')
   print(measures["weighted_degree"]["target"])  # node
   print(measures["degree"]["scalar_required"])  # ('node',)

``required`` lists arguments you supply. ``edge_roles`` lists the
:ref:`edge weights <graph-weights>` a method can use. For example,
distance determines the shortest route and capacity limits how much
demand that route can serve. When you pass ``edge_fields``, defenses that
add or rewire links list ``edge_attributes`` as required so new links
receive weights. See :doc:`graph-support` for conditions that depend
on your data or settings.

``tiger.measure(graph, "degree")`` returns a value for every node.
Evaluation and optimization need a single value for each trial.
``scalar_required`` lists the inputs for that calculation. For degree,
select a node with ``metrics={"degree": {"node": "B"}}``. TIGER supplies
the original graph when a measure needs a reference.

Some measures accept more than one type of target. For
``alternative_betweenness``, supply ``k`` and choose one of the selectors
in ``scalar_one_of``, either ``node`` or ``edge``. It appears in both
target lists. Filtering by edge gives ``target="edge"`` while ``targets``
lists both choices. Without a selector, ``measure`` returns the node scores.

Finding simulations
-------------------

Use ``get_simulations(graph)`` for models you can run directly. To
schedule changes while a process runs, use ``timeline=True`` to list
the processes you can start on a :doc:`timeline <timelines>`.

.. code-block:: python
   :class: example-sequence

   models = tiger.get_simulations(graph, details=True)
   print(models["attack"]["attack_budget"])        # 3
   print(models["SIR"]["timeline"])                 # True
   print(models["SIR"]["default_output"])           # recovered_count
   print(models["SIR"]["outcomes"])
   print(models["voter"]["required"])               # ('initial_state',)
   print("coupled" in tiger.get_simulations(graph, timeline=True))  # True

``default_output`` is the score a standalone simulation records with
its default settings. Use ``metrics="process"`` in ``evaluate`` to select
that same score on a timeline. For SIR, this counts recoveries. To count
current infections instead, choose ``"infected_count"`` from ``outcomes``.
A coupled process has no default score. Select a graph measure or a
solver output.

The default standalone attack budget fits the network. On this three-node
graph an attack can target at most three nodes. On a timeline, attacks
have their own events, so process details omit ``attack_budget``.

For a weighted network,
pass the same ``edge_fields`` to ``get_simulations`` and ``simulate``.
Discovery checks the mapping against every edge and leaves out standalone
models that reject it. For example, lateral movement uses topology alone.
It remains available on a timeline where other events or measures use weights.

An attack can run on its own or occur as an event during another
process. On a timeline, use ``tiger.attack`` for the event. See
:ref:`simulation-names` for the full list of models and event helpers.

.. rst-class:: practice

   **Practice**  :doc:`tutorial-explore`
