.. _ii-measuring-vulnerability-and-robustness:

Vulnerability and robustness
============================

If the train stops running, does a replacement bus restore service?
A **measure** turns one part of that question into a number.
For example, **reachability** asks whether there is a route between
two stations. On a four-station line all six pairs can travel again
once the bus arrives. How much longer do the trips take? Measure
**distance** in minutes and compare the fastest routes before and
after the change.

Start with those two questions. Then look at which stations carry the
most trips, where the network could split and how much traffic the
remaining routes can handle. The last example uses a measure to
decide where to build two new rail links.

.. toctree::
   :maxdepth: 1

   measures
   reachability
   distances
   centrality
   communities
   fragmentation
   adjacency
   laplacian
   service
   approximation
   compare-measures
   optimize-measures
