Lateral movement
================

**Lateral movement** is the spread of a compromise from one computer
to another. Network connectivity sets an upper bound on that spread.
A shared account can grant access across several computers, but a
move still requires a connection.

TIGER estimates the probability of reaching a target within a given
number of moves. It works entirely on a graph. Its accounts are
synthetic labels with two sets of nodes. ``stored`` lists where the
account is available and ``opens`` lists where it grants access.

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

.. _lateral-direction:

Choosing the graph type
-----------------------

**Use a directed graph** (``nx.DiGraph``) for lateral movement. A
connection from A to B says nothing about whether B can connect to A.
Keep both directions if both are possible. The ``ENT`` generator and
the :ref:`LANL comparison <lateral-lanl>` both use directed graphs.

Use an undirected graph (``nx.Graph``) for an abstract experiment
where every connection works both ways. Account permissions still
apply at each destination. Supply ``credentials`` to specify the
account layout directly, since :ref:`automatic placement <lateral-credentials>`
relies on link direction to distinguish servers from workstations.

.. _lateral-rules:

How the attacker moves
----------------------

Each run starts at a specified ``source`` or a randomly selected
nontarget workstation with a stored account. At each newly
visited node, the model acquires each available account independently
with probability ``steal``. A move requires both an outgoing connection
from a visited node and access through an acquired account.

One step visits at most one new node. Eligible targets take priority.
Within the eligible group, ``method`` gives uniform probability
(``random_node``) or weights each choice by its degree (``degree``) or
PageRank (``pagerank``) in the original graph. With probability
``detection`` the run ends before the move completes. Reaching a target
or exhausting all possible moves also ends the run.

In this four-node example, the target ``dc`` represents a domain
controller. The laptop connects to it, but the account available at
the starting node grants access only to the first three nodes.

.. code-block:: python

   import networkx as nx
   from graph_tiger.lateral import LateralMovement

   office = nx.DiGraph([("desk", "laptop"), ("laptop", "files"),
                        ("laptop", "dc"), ("files", "dc")])
   logins = {"user": {"stored": {"desk", "laptop"}, "opens": {"desk", "laptop", "files"}},
             "admin": {"stored": {"files", "dc"}, "opens": {"files", "dc"}}}
   attack = LateralMovement(office, credentials=logins, source="desk",
                            targets={"dc"}, steal=1, runs=1, steps=4)
   curve = attack.run_single_sim()
   print(curve, attack.sim_info[4]["compromised"])
   assert curve == [0, 0, 0, 1, 1]

The first entry reports the state at time zero. The target is first
reached on move three. The curve stays at one thereafter. The values
in ``sim_info`` describe this one run. Use ``reset_simulation()`` before
starting a fresh run.

.. _lateral-timeline:

Evaluating a defense during a run
----------------------------------

A site can remain connected while a restriction prevents movement
through it. A timeline lets you measure both effects on the same graph.
Each ``advance`` continues from the last visit and keeps the access
already acquired.

Consider a four-node line with one-way links. Every node is accessible
under the same synthetic label, so a visit takes exactly one step.
After one step, blocking the first link is too late. A block on the
second link can still prevent arrival. Give the planner a budget of
one block and compare the two choices.

.. code-block:: python

   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.optimization import optimize

   graph = nx.path_graph(4, create_using=nx.DiGraph)
   access = {"a": {"stored": [0], "opens": [0, 1, 2, 3]}}
   events = [{"start": "lateral_movement", "source": 0, "targets": [3],
              "credentials": access, "steal": 1},
             {"advance": 1}, {"decision": "response"}, {"advance": 2}]
   scenario = {"timeline": events}
   choices = [{"blocked_edges": [(0, 1)]}, {"blocked_edges": [(1, 2)]}]
   plan = optimize(graph, "portfolio", 1, "reached", "minimize",
                   candidates=choices, scenarios=scenario, seed=17)
   result = evaluate(graph, plan, scenarios=scenario, trace="graph",
                     metrics=["reached", "compromised_count"])
   print(plan["before"], result["scores"])
   assert plan["before"] == 1 and result["scores"]["reached"] == 0
   assert result["scores"]["compromised_count"] == 2
   assert result["cases"][0]["trace"][-1]["graph"].size() == 3

The second block stops movement after two visits. All three physical
links remain. In a stochastic experiment, set ``trials`` in ``optimize``
to compare mean outcomes. Replay the plan with the same scenario
to check its score.

Use :doc:`attack and defense events <timelines>` to remove or protect
sites, add links or rewire the graph. Protection prevents removal.
A block prevents movement. A monitor records the first visit it
observes. The :ref:`timeline API <timeline-results>` explains what
happens when a site goes offline or returns.

A one-way graph can have many unreachable pairs. PageRank, degree
and betweenness still give rankings on these graphs. NetShield
requires undirected links. NetMelt, NetGel and directed eigenvector
rankings need strong connectivity at selection time, which ``ENT``
does not guarantee. Check :doc:`graph-support` before choosing a policy.

.. _lateral-generate:

Starting from a generated network
---------------------------------

To study how account sharing affects the probability of reaching a
target, keep the network fixed and vary the rate of sharing. The
:doc:`ENT generator <generating-networks>` draws a directed graph of
500 computers. The **hygiene** setting controls the placement rates
for each new run.

.. code-block:: python

   from graph_tiger.graphs import graph_loader
   from graph_tiger.lateral import LateralMovement

   network = graph_loader("ENT", n=500, seed=17)
   for hygiene in ["low", "medium", "high"]:
       attack = LateralMovement(network, hygiene=hygiene, detection=0.01, runs=200, seed=17)
       print(hygiene, attack.run_simulation()[-1])

Each result is the fraction of 200 runs that reach a target within
100 moves. The default target is the node with highest unweighted
PageRank. Use ``n_jobs`` to :doc:`split independent runs across CPU
workers <parallelism>`. The mean curve includes time zero and stays
between zero and one.

If no eligible workstation exists, specify ``source`` explicitly.
A source that is itself a target gives a value of one from time zero.

.. _lateral-credentials:

Where the logins go
-------------------

When TIGER generates an account layout, it classifies a computer as
a **server** if it has more incoming links than outgoing links.
It treats the remaining computers as workstations.

On an undirected graph, TIGER treats every computer as a workstation.
Changing ``server_logons`` has no effect because there are no inferred
servers. The support and administrator settings still affect placement.

The table describes how TIGER places each type of account.
Targets receive only the administrator account.

.. list-table::
   :header-rows: 1

   * - Account
     - Where its login is stored
     - What it opens
   * - One user per workstation
     - Their workstation, often a few others and sometimes a server
     - Those computers and up to three servers that the workstation connects to
   * - Support staff, 0.2% of computers
     - A random share of computers
     - The same computers
   * - Domain administrator
     - Every target and a random share of the other computers
     - Every computer

The hygiene settings control the chances and proportions below.
All shares exclude targets. TIGER rounds each positive share to a
whole number of nodes with a minimum of one when eligible nodes
exist. A zero share assigns none.

.. list-table::
   :header-rows: 1

   * - Setting
     - Low
     - Medium
     - High
   * - ``server_logons``: chance that a user logs on to a server
     - 25%
     - 12%
     - 3%
   * - ``support_logons``: share of computers holding each support login
     - 0.7%
     - 0.35%
     - 0.15%
   * - ``admin_logons``: share of computers holding the administrator login
     - 4.5%
     - 1.4%
     - 0.2%

A custom ``hygiene`` mapping must supply all three rates in [0, 1].
To hold placement fixed across runs, pass the output of
``place_credentials`` as ``credentials``. See the :doc:`API <api-lateral>`
for the full input and output formats.

.. _lateral-limits:

Interpreting the estimates
--------------------------

The model draws on the graph approach of
`Freitas et al. (2020) <references.html#ref-freitas2020d2m>`_.
Its placement rates are assumptions for comparing scenarios. Use
several graph seeds to measure variation across networks. To isolate
variation within one network, reuse the graph and vary the simulation seed.

.. _lateral-lanl:

Comparing account layouts on the LANL graph
--------------------------------------------

Changing where accounts are available can change the arrival rate
even when the connections stay fixed. We repeated a simulation on a
30-day graph derived from the `Los Alamos laboratory dataset
<references.html#ref-kent2015cyber>`_. All four conditions used the
same 14,813 nodes, 223,399 directed links and nine targets. One used
a fixed layout inferred from the anonymized records. The other three
drew new layouts under each hygiene setting.

.. list-table:: Arrival by step 3,000
   :header-rows: 1

   * - Layout
     - Arrivals / trials
     - Arrival rate
     - Standard deviation across batches
   * - Inferred
     - 1,133 / 3,600
     - 31.5%
     - 5.3 percentage points
   * - Low
     - 1,392 / 3,600
     - 38.7%
     - 7.1 percentage points
   * - Medium
     - 698 / 3,600
     - 19.4%
     - 9.3 percentage points
   * - High
     - 4 / 3,600
     - 0.1%
     - 0.3 percentage points

The inferred and medium layouts differ by 12.1 percentage points.
The last column measures variation across 12 batches. For the generated
layouts it includes variation in placement as well as in movement.
These are simulated arrivals. The records alone cannot establish the
probability of an actual incident.

Each batch used 100 trials per movement rule, with ``steal=0.5`` and
``detection=0.01``. The three rules received equal weight. The
:download:`study script <../../tests/reproduction/lateral/lanl.py>`
uses the public TIGER APIs and preserves the study's random draws.
It requires the directed graph, target set and anonymized layout.
The repository includes aggregate counts and a synthetic test. The
underlying records and node assignments stay local.

.. rst-class:: practice

   **Practice**  :doc:`Compare clustering and degrees across models <tutorial-generate>`
