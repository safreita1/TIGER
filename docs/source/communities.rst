Communities and cohesive subgraphs
==================================

A project has two teams of four people. Everyone works with every
other member of their own team. Only people 3 and 4 work across
teams. How can everyone have several collaborators while the project
depends on just one link?

.. figure:: _static/lessons/team-links.svg
   :alt: Two complete groups of four. The only link between the groups joins 3 and 4.
   :width: 536px
   :align: center

   Each team has six internal collaborations. All 16 pairs of people
   on opposite teams rely on the link between 3 and 4.

A **community** is a group whose members connect more densely to one
another than to outsiders. Here each team is also a **clique**, a
group in which every pair is linked. We can measure how much the
teams depend on each other and how closely their members work together.

How well connected are the teams?
----------------------------------

The **boundary size** counts the links from a group to the rest of
the network. Either team has a boundary of one. To judge whether
that is a large share of its connections, sum its members’ degrees.
This **volume** counts the six internal links twice and the shared
link once, giving 2 × 6 + 1 = 13.

**Cut conductance** divides the boundary size by the smaller of the
two sides’ volumes. Both sides have volume 13, so the score is
**1/13**, about 0.077. A small value means few links cross the
boundary relative to activity on the smaller side. For weighted
collaborations use ``strength`` in both sums. The ``conductance``
edge role is for electrical networks.

Do the two teams explain the pattern of links? **Modularity** compares
the fraction of links inside the proposed groups with the fraction
expected from their members’ degrees. There are 12 internal links out
of 13. Each team accounts for half of all link ends. If the two ends
were sampled independently, the chance of both falling in the same team
would be 1/2 × 1/2 + 1/2 × 1/2 = 1/2. Subtracting this expectation
gives **12/13 − 1/2 = 11/26**. The positive score tells us that
collaborations stay inside the teams more often than expected.

Use ``nx.barbell_graph(4, 0)`` for two four-person cliques with no
intermediate nodes on the bridge. Give ``modularity`` the complete
division into teams. The two boundary measures need only one team.

.. code-block:: python

   import math
   import networkx as nx
   from graph_tiger.evaluation import evaluate

   graph = nx.barbell_graph(4, 0)
   teams = [list(range(4)), list(range(4, 8))]
   options = {'boundary_size': {'group': teams[0]},
              'conductance': {'group': teams[0]},
              'modularity': {'communities': teams}}
   scores = evaluate(graph, metrics=list(options), measure_options=options)['scores']
   print(scores)
   assert scores['boundary_size'] == 1
   assert math.isclose(scores['conductance'], 1/13)
   assert math.isclose(scores['modularity'], 11/26)

Do collaborators know one another?
----------------------------------

A member’s **clustering coefficient** is the fraction of pairs of
their neighbors who are linked. Member 0 has three neighbors. All
three pairs collaborate, so the score is 1. Member 3 has four
neighbors, but only three of the six pairs collaborate. The extra
contact across teams brings the score down to 1/2.

* **Average clustering** gives each member equal weight. Six members
  score 1 and two score 1/2. The mean is 7/8, or **0.875**.
* **Transitivity** gives each neighbor pair around a member equal
  weight. There are 6 × 3 + 2 × 6 = 30 such pairs. Eight members
  each have three linked pairs, giving 24/30, or **0.8**.

The two bridge endpoints contribute more pairs to transitivity.
Their lower local scores therefore pull it down more. With a
``strength`` mapping, average clustering also accounts for the
intensity of the three collaborations in each triangle. See
:ref:`normalizing across graphs <measure-normalization>` to use
the same strength scale for both teams.

Finding a cohesive region
-------------------------

Suppose we lose the team labels. Can we recover the groups by
requiring everyone to have at least three collaborators?

A **k-core** is what remains after repeatedly removing members with
fewer than k neighbors. All eight people belong to the 3-core. No
4-core survives, because removing the six members with degree three
leaves just the bridge. Each member’s **core number** is therefore
three. Members with core number three form the **3-shell**.

Now look at links. **Triangle support** counts the neighbors shared
by both endpoints. An internal link belongs to two triangles and the
bridge belongs to none. A **k-truss** repeatedly removes links with
fewer than k − 2 triangles. The 3-truss removes just the bridge.

.. code-block:: python

   import math
   import networkx as nx
   from graph_tiger.evaluation import evaluate
   from graph_tiger.structure import subgraph_size

   graph = nx.barbell_graph(4, 0)
   metrics = ['average_clustering_coefficient', 'transitivity', 'triangle_support']
   options = {'triangle_support': {'edge': (3, 4)}}
   scores = evaluate(graph, metrics=metrics, measure_options=options)['scores']
   print(scores)
   assert math.isclose(scores['average_clustering_coefficient'], 7/8)
   assert math.isclose(scores['transitivity'], 24/30)
   assert scores['triangle_support'] == 0
   print(subgraph_size(graph, 'core', 3), subgraph_size(graph, 'truss', 3))

Both counts are eight. ``subgraph_size`` counts people, and removing
the bridge leaves everyone in a triangle. To distinguish the two
separate teams from one intact group, :doc:`count the pieces and
measure their sizes <fragmentation>`.

.. rst-class:: practice

   **Practice**  :doc:`Generating networks <tutorial-generate>` · :doc:`Identifying critical components <tutorial-importance>`
