Graph support by operation
==========================

Graph support depends on the operation. Check the direction of the edges,
the meaning of their weights and whether the graph must stay connected. A
failure can change which measures are defined even if the original graph
met every requirement.

A directed link connects its source to its target. This distinction
matters even when every node belongs to the same group. **Weak
connectivity** ignores the arrows when identifying groups. **Strong
connectivity** means every node can reach every other node following
the arrows. TIGER uses weak components by default. Set
``connectivity_kind="strong"`` for component scores, plan constraints
and largest-component selection. Routes always follow the arrows.
Finite all-pairs distance and diameter require strong connectivity.

Use these tables for **simple NetworkX graphs without loops on the CPU**.
The registries list which methods accept directed input. Check the
conditions in the tables before applying a method to a particular graph.

.. code-block:: python

   from graph_tiger.attacks import get_attack_methods
   from graph_tiger.defenses import get_defense_methods
   from graph_tiger.measures import get_measures

   scores = get_measures(target="node", directed=True)
   attacks = get_attack_methods(directed=True)
   defenses = get_defense_methods(directed=True)
   assert "pagerank" in scores and "pr_node" in attacks and "pr_node" in defenses

To check a specific graph, pass ``graph=`` instead. On a one-way
path, PageRank is defined but an eigenvector ranking requires a
return route. Include ``edge_fields`` when a strength of zero can
remove that route. The budget and available edits still depend on
the state at each decision.

.. code-block:: python

   import networkx as nx
   from graph_tiger.defenses import get_defense_methods

   graph = nx.DiGraph([("A", "B"), ("B", "C")])
   choices = get_defense_methods(graph=graph)
   assert "pr_node" in choices and "eig_node" not in choices

Unsupported directions raise ``ValueError``. TIGER never adds reverse
edges to make a calculation work. See :doc:`gpu` for backend restrictions.

* **Both** accepts a ``Graph`` or ``DiGraph``. **Undirected** requires a ``Graph``.
* **Edge roles** name the keys in ``edge_fields``. A dash means topology
  alone determines the result, or that weights enter through the specified
  objective. A combined mapping is valid. Every mapped value is checked,
  and each operation uses only its listed roles. A missing or invalid
  mapped value raises ``ValueError``. Mapping ``capacity`` alone leaves
  shortest paths in hops.
* **After a split** describes the result on the whole graph. Only choose
  a component explicitly if you want to change the population. An
  undefined diameter means at least one pair lacks a route. The same
  split gives infinite effective resistance. An unsupported graph type
  raises an error before either score can be used.

.. contents:: On this page
   :local:
   :depth: 1

Scores on the whole network
----------------------------

For example, one directed link with a travel time of four minutes gives
one reachable trip out of two. Its reciprocal distance contributes
1/4 and the return trip contributes zero. The mean is 1/8 per minute.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   graph = nx.DiGraph()
   graph.add_edge("A", "B", minutes=4)
   fields = {"distance": "minutes"}
   score = run_measure(graph, "average_inverse_distance", edge_fields=fields, raw=True)
   print(score)  # 0.125

The table covers the default ``get_measures()`` list. For the other
keys in ``run_measure``, see :ref:`directed-measure-rules` and the
:ref:`additional scores <additional-scores-in-evaluate>`. For disconnected
distance or diameter, the dispatcher returns ``None`` by default.
Direct calls and ``raw=True`` raise ``NetworkXError`` in that case.
An unsupported direction always raises ``ValueError``, even with
the default error handling. See :ref:`directed-measure-rules` for
the normalization bounds.

.. list-table::
   :header-rows: 1
   :class: support-table

   * - Measure
     - Direction
     - Edge roles
     - After a split
   * - ``average_distance``, ``diameter``
     - Both
     - distance
     - Undefined if any ordered pair lacks a route
   * - ``average_inverse_distance``
     - Both
     - distance
     - Unreachable pairs contribute zero
   * - ``spectral_radius``
     - Both
     - strength
     - Largest radius among positive-strength components, using strong components for arcs
   * - ``node_connectivity``, ``edge_connectivity``
     - Both
     - —
     - Zero without strong connectivity on a digraph
   * - ``largest_connected_component``
     - Both
     - —
     - Largest component (weak by default), or its share with normalization
   * - ``average_vertex_betweenness``, ``average_edge_betweenness``
     - Both
     - distance
     - Only reachable pairs contribute paths
   * - ``average_clustering_coefficient``
     - Both
     - strength
     - Includes isolates with coefficient zero
   * - ``spectral_gap``
     - Undirected
     - strength
     - Use all components. Tied positive leading radii give zero. Normalization needs a positive radius and at least two nodes.
   * - ``natural_connectivity``
     - Undirected
     - strength
     - Score the whole graph, including all components
   * - ``spectral_scaling``, ``generalized_robustness_index``
     - Undirected
     - strength
     - Undefined. Also undefined on bipartite positive-strength support
   * - ``number_spanning_trees``
     - Both
     - conductance
     - Directed trees require a root. If it cannot reach every node in the chosen direction,
       the count is zero and its logarithm (``log=True``) is negative infinity.
   * - ``algebraic_connectivity``
     - Undirected
     - conductance
     - Zero
   * - ``effective_resistance``
     - Undirected
     - conductance
     - Positive infinity between disconnected components, hence also for the total or mean

With fewer than two vertices no pair average is available from the data.
TIGER returns zero for singleton distance and diameter and ``None``
for those two scores on an empty graph. The largest component size of
the empty graph is zero. A singleton has a largest component fraction
of one. See :doc:`api-measures` for the distinction between raw,
normalized and reference scores.

.. _direction-options:

Incoming and outgoing links
----------------------------

A node can receive many links and send very few. In-degree counts the
links it receives, out-degree counts those it sends and total degree
adds the two. Strength sums the corresponding edge weights. On a
directed graph with three nodes, a node that receives both possible
incoming links has in-degree centrality 1.

.. code-block:: python

   import networkx as nx
   from graph_tiger.measures import run_measure

   G = nx.DiGraph([("A", "B"), ("C", "B"), ("B", "C")])
   for direction in ("in", "out", "total"):
       score = run_measure(G, "degree", node="B", direction=direction, normalized=True)
       print(direction, score)  # in 1.0, out 0.5, total 0.75

Each direction has two possible links, so the total divides three
links by four. The same graph has one weak component and two strong
components. A can reach B and C, but neither can reach A.

* **Scores.** Degree and weighted degree default to ``"total"``. Harmonic,
  PageRank, Katz and eigenvector scores default to ``"in"``.
  See :doc:`api-structure` for divisors and directed cuts.
* **Rankings.** Pass ``direction`` to a degree, PageRank or eigenvector
  policy. On a timeline each attack or defense can choose its own
  direction. The selected links keep their original orientation.
* **Simulation.** Set ``direction`` for the active ranking in ``Attack``,
  ``Defense``, ``Diffusion`` or ``Cascading``. A disabled policy cannot
  use this setting. Local load sharing also uses it for degree or
  strength. Transmission and load transfers follow outgoing links.

For a plan, put the score's direction in ``measure_options``.
The optimizer's own ``direction`` specifies whether to maximize or
minimize the score. Here the only way to increase B's outgoing
centrality is to add the arc from B to A.

.. code-block:: python

   import networkx as nx
   from graph_tiger.optimization import optimize
   from graph_tiger.evaluation import evaluate

   G = nx.DiGraph([("A", "B"), ("C", "B"), ("B", "C")])
   options = {"degree": {"node": "B", "direction": "out", "normalized": True}}
   plan = optimize(G, "add_edge", 1, "degree", "maximize", measure_options=options)
   report = evaluate(G, plan, metrics="degree")
   assert plan["before"] == 0.5 and report["scores"]["degree"] == 1

Routes and individual scores
-----------------------------

Use the functions in ``service`` and ``structure`` directly to check
a trip, a site or a group. For example, a return trip from B to A
would receive zero service on the one-way link above. Even with
routes in both directions, the number who can travel depends on
:ref:`whether the two directions share capacity <sharing-capacity-by-direction>`.

.. list-table::
   :header-rows: 1
   :class: support-table

   * - Function
     - Direction
     - Edge roles
     - After a split
   * - ``delivery``
     - Both
     - distance, capacity
     - Unreachable requests receive zero. A reachable route can still lack capacity.
   * - ``alternative_paths``
     - Both
     - distance
     - Empty list for separated endpoints
   * - ``pair_service``
     - Both, matching reference
     - distance
     - Counts access and detours over original reachable pairs. Lost routes contribute zero efficiency.
   * - ``specified_pair_reachability``
     - Both
     - —
     - Missing or separated endpoints contribute zero. Trip weights come from the requests.
   * - ``node_disjoint_paths``, ``edge_disjoint_paths`` (formerly ``disjoint_paths``)
     - Both
     - —
     - Zero for separated endpoints
   * - ``modularity``
     - Both
     - strength
     - Scores the given partition across all components. Undefined at zero total strength.
   * - ``degree``, ``core_number``
     - Both
     - —
     - Degree counts incoming, outgoing or all links. Core number uses total degree.
   * - ``weighted_degree``, ``eigenvector``, ``katz``, ``pagerank``
     - Both
     - strength
     - Directed eigenvector centrality needs strong connectivity through positive strengths.
   * - ``harmonic``, ``betweenness``, ``edge_betweenness``
     - Both
     - distance
     - Unreachable pairs contribute zero.
   * - ``edge_degree``, ``edge_degree_product``, ``edge_degree_sum``, ``edge_degree_min``, ``edge_degree_max``
     - Both
     - —
     - Use the same direction at both endpoints. Missing edges return ``None``.
   * - ``weighted_edge_degree``, ``weighted_edge_degree_product``, ``weighted_edge_degree_sum``, ``weighted_edge_degree_min``, ``weighted_edge_degree_max``
     - Both
     - strength
     - Use the endpoint strengths. Normalizing mapped weights requires a common ``weight_bound``.
   * - ``vertex_score``, ``edge_score``
     - Both
     - Depends on ``kind``
     - Compatibility keys. See :ref:`node and edge measures <node-edge-measures>` for equivalent calls.
   * - ``alternative_betweenness``
     - Both
     - distance
     - Uses available paths within components
   * - ``conductance``
     - Both
     - strength
     - Zero for separated groups of positive volume. Undefined without a positive denominator.
   * - ``k_core_size``, ``k_shell_size``
     - Both
     - —
     - Directed cores and shells use total degree.
   * - ``k_truss_size``, ``k_vertex_connected_size``, ``k_edge_connected_size``
     - Undirected
     - —
     - Count the nodes in the truss or largest qualifying region. The original ``subgraph_size`` selector still works.
   * - ``fault_tolerant_routes``
     - Both
     - —
     - Every ordered pair of survivors must still meet the hop limit.

In ``delivery`` the two directions share capacity on an undirected
edge. Opposite arcs have separate capacities unless ``shared_capacity=True``
and their limits agree. Without a mapping, ``delivery`` uses the
``capacity`` attribute when present and otherwise imposes no limit.
A trip can have a route yet receive no service. For time series,
``service_over_time`` takes demand and service records directly.

Selectors and simulations
--------------------------

A selector returns a choice on the current graph. A simulation also
updates and scores the network. **PageRank** follows outgoing links
and credits the nodes they lead to. It works across components and
redistributes the share of a node with no outgoing weight. Degree
rankings use incoming plus outgoing degree by default. A directed line graph joins
two arcs when the first ends where the second starts.

**Connectivity can change during a run.** NetMelt and NetGel require a
nonempty connected graph or a strongly connected digraph after discarding
zero-strength links. Directed node eigenvector rankings require the
same connectivity. Edge eigenvector rankings check the line graph,
where isolated nodes of the original graph have no effect. A policy that was valid at the start can therefore fail
after an edit. TIGER checks the graph at selection time, including at
zero budget. NetGel excludes failed arcs in their original direction.

.. list-table::
   :header-rows: 1
   :class: support-table

   * - Selector keys
     - Direction
     - Edge roles
     - After a split
   * - ``netmelt_edge`` (attack), ``add_edge_netgel`` (defense)
     - Both
     - strength
     - Reject
   * - ``ns_node`` (both), ``ns_line_edge`` (attack)
     - Undirected
     - strength for nodes
     - NetShield uses a symmetric adjacency matrix
   * - ``eig_node`` (both), ``add_edge_eig`` (defense)
     - Both
     - strength
     - Directed inputs require strong connectivity through positive strengths
   * - Both policies use ``pr_node``, ``id_node``, ``rd_node``
     - Both
     - strength
     - Rank across components
   * - Both policies use ``ib_node``, ``rb_node``
     - Both
     - distance
     - Rank by paths that exist
   * - ``rnd_node`` (both), ``rnd_edge`` (attack)
     - Both
     - —
     - Draw from all eligible targets
   * - ``id_edge``, ``rd_edge``
     - Both
     - strength
     - Use current endpoint scores
   * - ``ib_edge``, ``rb_edge``
     - Both
     - distance
     - Use paths that exist
   * - ``pr_line_edge``, ``eig_line_edge``, ``deg_line_edge``
     - Both
     - —
     - Rank the unweighted line graph. Directed eigenvectors require a strongly connected line graph.
   * - ``add_edge_pr``, ``add_edge_deg``, ``add_edge_preferential``
     - Both
     - strength
     - May join components
   * - ``rewire_edge_preferential``, ``rewire_edge_preferential_random``
     - Both
     - strength
     - Require eligible replacements
   * - ``add_edge_random``, ``rewire_edge_random``, ``rewire_edge_random_neighbor``
     - Both
     - —
     - Require eligible links for the requested edits

A ranking can be defined even when multiple components tie for the
largest eigenvalue. A leading eigenvector need not be unique in that
case. For a sparse adjacency input to ``get_node_ns``, supply symmetric
finite nonnegative entries directly. New links need values for every
mapped role, including roles used only for later scoring. Supply
``edge_attributes`` to the defense dispatcher.

Direction also matters for the update itself. If A can send a message
to B but B cannot reply, a cascade starting at A can activate B. A
cascade starting at B cannot reach A along that link. Check the model
below before reusing a graph with one-way contacts.

.. list-table::
   :header-rows: 1
   :class: support-table

   * - Simulation
     - Direction
     - Edge roles for dynamics
     - After a split
   * - ``Diffusion`` with ``SIS`` or ``SIR``
     - Both
     - probability or scalar ``b``
     - Contacts follow outgoing arcs. No contact crosses a gap between components.
   * - ``Influence`` with ``independent_cascade`` or ``competitive_cascade``
     - Both
     - probability or model probability
     - Activation follows outgoing arcs
   * - ``linear_threshold``
     - Both
     - strength
     - Contributions arrive along incoming arcs
   * - ``voter``
     - Both
     - strength
     - Copy an incoming neighbor. A node with no eligible predecessor keeps its state.
   * - ``LateralMovement``
     - Both
     - None
     - :ref:`Prefer directed links <lateral-direction>`. Undirected links allow both directions and automatic placement treats every site as a workstation.
   * - ``Attack``, ``Defense``
     - Both
     - Selected policy and measure
     - Apply the policy on the graph at decision time. Check its own requirements again.
   * - ``Cascading`` with ``motter_lai`` or ``legacy_redistribution``
     - Both
     - distance for path loads
     - Route loads use ordered paths on digraphs. Redistribution follows outgoing links.
   * - ``crucitti``
     - Both
     - efficiency
     - Unreachable pairs contribute zero. Routing uses reciprocal efficiency.
   * - ``local_load_sharing``
     - Both
     - strength for default load and degree allocation, capacity for transfers
     - Transfer along outgoing arcs to functioning neighbors. Unallocated load is lost.

Local sharing also supports greedy, proportional and maximum-flow
allocation. A link can limit how much work reaches a site even if
the site has room for more. For example, if six units have only one
route and the link can carry four, two units are lost. Set link limits
with ``edge_fields`` and node limits separately with ``capacities``.

In all models, a selected policy and an output
measure must each accept the current graph. For instance, a directed
contact process can run without an intervention, but an undirected
node-selection policy cannot be applied to its arcs.

Failures, plans and searches
-----------------------------

Use ``evaluate`` and ``optimize`` on directed or undirected graphs
with fixed outages, standalone plans or timelines. A timeline starts
at most one process. Scenarios in the same comparison can use
different processes when they report a common score.

On a digraph, ``sample_failures`` treats opposite arcs separately.
The same rule applies to removal, blocking, protection and repair.
The ``nearby_groups`` function follows outgoing hops. A fixed-endpoint
rewire keeps the source or the target in place. Degree-preserving
swaps exchange two targets, preserving each node's incoming and
outgoing degrees separately. The ``SWAP`` generator uses the same
rule. See :doc:`catalog` for dataset projections.

* **Failures.** Ordinary fixed-count edge sampling uses ``strength``
  when supplied. Independent edge failures use ``probability``.
  Node, mixed, grouped, regime and spatial events use their own
  sampling inputs. Nearby groups use hops and stop at component
  boundaries. Random degree-preserving swaps require feasible edges
  and replacement attributes for attributed graphs.
* **Observations.** In ``evaluate``, ``disconnected="by_measure"``
  uses each score's rule. Check ``cases[i]["status"]`` for ``ok``,
  ``undefined``, ``infinite`` or ``timeout``. An undefined contribution
  makes the aggregate undefined. Use ``"raise"`` to reject empty or
  split observations. Use ``"largest_component"`` to restrict the
  observed graph. Equal sizes favor the first component in node
  order. Reference-based denominators can still include omitted vertices.
* **Timelines.** Lateral movement reports ``reached``, ``caught`` and
  ``compromised_count``.
  SIS and SIR report infected and recovered counts and fractions, plus
  ``peak_infected``. Influence models report ``active_count`` and
  ``active_fraction`` for the tracked state. See :ref:`timeline-results`
  for the score names. Local load sharing reports
  ``served_load``, ``lost_load`` and ``pending_load``. Crucitti reports
  ``network_efficiency``. Use graph scores for Motter–Lai. Each process
  uses the edge roles listed above. Combine scenario scores using the
  weighted mean, minimum or maximum.
* **Edits.** The separate ``connectivity`` option checks each complete
  action. ``"allow"`` permits splits, ``"preserve"`` keeps previously
  connected surviving vertices together, and ``"require"`` demands
  a connected, nonempty result. These rules concern the edited graph
  before any restriction to a component for scoring.
* **Search.** Ranked, greedy, joint enumeration and beam search can
  evaluate node or edge removal, protection, addition of edges,
  rewiring and portfolios.
  Replacements, fixed-endpoint rewires and degree-preserving swaps
  have distinct candidate sets. The objective determines the weight
  role. An edge cost budget requires ``cost``. The baseline must be
  finite and defined. Candidates with nonfinite or undefined objectives
  are skipped. An explicit rejection policy can stop the search.

.. _additional-scores-in-evaluate:

Structural and service scores
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A count of reachable pairs gives equal weight to each pair. A service
measure can account for differences in demand and capacity. Use
``reachable_pairs`` to count pairs with a route and ``delivered`` to count
passengers who can travel with the seats available. Reference graphs must match the current graph’s
direction. For a comparison with the original network,
pass ``reference`` to ``run_measure``. Detection delay requires an
event history and is available through plan evaluation.

On a directed graph, the pair scores below count ordered pairs.
Group boundaries and edge expansion count both directions by default.
Use ``direction="in"`` or ``"out"`` for one side of a directed cut.
Bridges, articulation points, triangle support, transitivity, the
remaining cut indices and symmetric spectral scores require undirected
graphs.

.. list-table::
   :header-rows: 1
   :class: support-table

   * - Metric keys
     - Edge roles
     - After a split
   * - ``binary_connectivity``, ``component_count``, ``largest_connected_component`` with ``normalized=True``
     - —
     - Zero for connectivity, all components for the count, largest size divided by current population for the fraction
   * - ``reachable_pairs`` (count or ``normalized=True``), ``reference_pair_fraction``, ``reachable_pair_retention``
     - —
     - Count within components. Denominators are all current pairs, all original pairs or originally reachable pairs, respectively, for the three shares.
   * - ``operating_fraction``, ``operating_edge_fraction``
     - —
     - Count surviving original vertices or edges
   * - ``available_capacity_fraction``
     - capacity required
     - Remaining original capacity capped per edge. Undefined for zero installed capacity.
   * - ``reference_efficiency_ratio``, ``retained_efficiency``, ``detour_fraction``
     - distance
     - Lost routes contribute zero. A zero reference denominator gives ``None``.
   * - ``requested``, ``delivered``, ``lost_demand``, ``reachable_demand``, ``delivery_fraction``
     - distance, capacity
     - Use the delivery rule above
   * - ``detection_delay``
     - —
     - Requires a finite miss penalty for undetected events
   * - ``radius``, ``eccentricity``
     - distance
     - Eccentricity requires routes from the chosen node to all others. Radius needs at least one such node. Use ``direction="in"`` for paths to the node.
   * - ``bridges``, ``articulation_points``, ``triangle_support``, ``transitivity``
     - —
     - Count or score the remaining graph
   * - ``weighted_transitivity``, ``boundary_size``, ``edge_expansion``
     - strength
     - Use surviving edges. A cut between components has zero boundary.
   * - ``toughness``, ``scattering_number``, ``vertex_integrity``, ``vertex_tenacity``
     - —
     - Use all remaining components in the bounded cut search
   * - ``spectral_gap`` with ``relative=True``
     - strength
     - Defined for positive radius and at least two vertices. Multiply by (n − 1)/n to obtain the normalized gap.
   * - ``algebraic_connectivity`` with ``laplacian="normalized"``
     - conductance
     - Zero
   * - ``effective_resistance`` with ``source`` and ``target``, ``relative_conductance``, ``resistance_decrease``
     - conductance
     - Infinite resistance between components, undefined relative conductance and resistance decrease

Numerical helpers
~~~~~~~~~~~~~~~~~

Check the matrix before reusing a calculation. For example, the
same link can have a high interaction strength and a long travel time.
The adjacency matrix reads the first value and a shortest path reads
the second.

* ``get_sparse_graph`` preserves arc directions and uses strength.
  ``get_shortest_path_statistics`` supports both directions on CPU
  and uses distance. ``get_largest_component_size`` counts vertices in the
  largest component, weak by default on digraphs.
* ``get_adjacency_spectrum``, ``natural_bounds`` and MIOBI use
  undirected strengths, including on split graphs. MIOBI searches
  edge additions or removals for natural connectivity. ``get_laplacian``
  and ``get_laplacian_spectrum`` use undirected conductances.
  ``cut_indices`` uses strength for edge expansion. Separate
  components remain in these calculations.
* ``leading_eigenpair`` and ``get_edge_spectral_scores`` have the
  NetGel connectivity requirement. ``spectral_candidates`` requires
  a connected undirected graph, uses conductance for the Laplacian
  and distance for replacement paths.
* ``resistance_bounds``, ``resistance_estimates`` and probe screening
  require a connected undirected graph and use conductance. Low-rank
  updates can fall back to direct evaluation when a graph splits.
  First-order screening uses the objective's strength or conductance
  and needs a suitable spectrum. Spectral screening and low-rank updates require
  undirected graphs. EdgeRewire requires a connected undirected graph and preserves degrees. Its objective uses conductance.

See the :ref:`edge weight table <edge-weight-roles>` for allowed values and :doc:`testing`
for the executable input checks.
