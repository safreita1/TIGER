.. _graph-tiger-graphs:

Graphs and datasets API
=======================

``graph_tiger.graphs``

``graph_loader`` removes self-loops and keeps all nodes by default. Set
``remove_self_loops=False`` to keep the loops. The individual dataset
readers, such as ``as_733()``, retain the loops in the source data.
``evaluate`` and ``optimize`` require graphs without self-loops.

Use ``directed=True`` with the four :doc:`directed datasets <catalog>` to
retain arc directions. With ``largest_component=True``, directed graphs
use weak components unless you specify ``connectivity_kind="strong"``.

For networks with parallel links, ``simple=True`` replaces each group of
links with one edge and records its ``multiplicity``. The default
``simple=False`` keeps the parallel links. Pass Boolean values for loader
flags. Quoted strings such as ``"False"`` raise ``TypeError``.

Each loader key identifies a dataset, a toy network or a rule for
generating a network. Print ``get_graph_options()`` to see the keys by category.
Pass one of these case-sensitive keys to ``graph_loader``. Some older
function names differ from the keys. To load the Oregon-1 snapshot,
use ``graph_loader("oregon_1")`` even though the underlying function
is spelled ``oregeon_1()``. The :doc:`dataset catalog <catalog>` lists
the keys, sources and preprocessing for each network.

For synthetic networks, :ref:`choose a generator <choosing-a-generator>`
and try its example arguments. See :ref:`network-file` for a CSV example.

.. raw:: html

   <span id="module-graphs"></span>

.. py:module:: graph_tiger.graphs

.. tiger-api::

   graphs.graph_loader
   graphs.download_dataset
   graphs.get_graph_urls
   graphs.get_graph_options
   graphs.erdos_reyni
   graphs.watts_strogatz
   graphs.barabasi_albert
   graphs.clustered_scale_free
   graphs.wdn_ky2
   graphs.as_733
   graphs.p2p_gnuetella08
   graphs.ca_grqc
   graphs.cit_hep_th
   graphs.wiki_vote
   graphs.email_eu_all
   graphs.dblp
   graphs.ca_astro_ph
   graphs.ca_hep_th
   graphs.enron_email
   graphs.karate
   graphs.oregeon_1
   graphs.electrical
   graphs.o4_graph
   graphs.p4_graph
   graphs.s4_graph
   graphs.c4_graph
   graphs.k4_1_graph
   graphs.k4_2_graph
   graphs.two_c4_0_bridge
   graphs.two_c4_1_bridge
   graphs.two_c4_2_bridge
   graphs.two_c4_3_bridge

Controlled graph ensembles
--------------------------

An ensemble is a set of graphs drawn under the same rules. To check
whether a result depends on one particular draw, keep the arguments
fixed and vary ``seed``. Use ``fixed_edges`` to keep the total link
count or ``rewired_graph`` to keep every node’s degree. For a comparison
of all the rules, see :ref:`choosing-a-generator`.

.. tiger-api::

   graph_tiger.graphs.rewired_graph
   graph_tiger.graphs.fixed_edges
   graph_tiger.graphs.random_regular
   graph_tiger.graphs.expected_degree
   graph_tiger.graphs.geometric
   graph_tiger.graphs.block_model
   graph_tiger.graphs.degree_corrected_block
   graph_tiger.graphs.enterprise
