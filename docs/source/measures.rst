Structural measures
===================

A network’s **structure** determines which nodes can reach one another
and how much they depend on the same links and junctions. Two paths
between a pair of nodes offer little protection if both pass through
the same junction. If they share only their endpoints, no single
intermediate node failure can block both paths.

Measures of `connectivity <#connectivity-and-reachability>`__ and
`distance <#distances-and-alternative-routes>`__ describe the routes
available to each pair. :ref:`Node and edge centrality <node-edge-measures>`
identifies the nodes and links those routes depend on. Measures of
`cohesion <#communities-and-cohesive-subgraphs>`__ describe how tightly
groups are connected, while `cuts <#cuts-and-fragmentation>`__ identify
where the network can split.

.. measure-table::

.. rst-class:: practice

   **Practice**  :doc:`Measuring network performance <tutorial-measure>` · :doc:`Identifying critical components <tutorial-importance>`
