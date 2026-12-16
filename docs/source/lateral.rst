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
(``rnd_node``) or weights each choice by its degree (``id_node``) or
PageRank (``pr_node``) in the original graph. With probability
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

The model accepts simple directed and undirected graphs. If no
eligible workstation exists, specify ``source`` explicitly. A source
that is itself a target gives a value of one from time zero.

.. _lateral-credentials:

Where the logins go
-------------------

A computer that receives more connections than it makes counts as a
**server**. The others are workstations. An undirected graph has no servers.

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
Its placement rates are assumptions for comparing scenarios. The
examples generate their own graphs and account labels. They do not
reproduce the `Los Alamos study data <references.html#ref-kent2015cyber>`_
or estimate the risk to a particular organization.

Use several graph seeds to measure variation across networks. To
isolate variation within one network, reuse the graph and vary the
simulation seed.

.. rst-class:: practice

   **Practice**  :doc:`Compare clustering and degrees across models <tutorial-generate>`
