Random failures
===============

A fixed failure count lets you compare which sites fail while holding the
size of the disruption constant. Independent failures let the size vary
from run to run, even when every site faces the same risk.

On a ten-site network, exactly two failures and a one-in-five failure
probability per site both give two failures on average. Only the first
guarantees two in every run.

By default, ``sample_failures`` samples nodes. With ``count=2`` it chooses
two distinct nodes uniformly. With ``probability=.2`` it draws a separate
yes or no for each node. Probabilities of zero and one exclude or
include every eligible node, respectively. TIGER converts NumPy
scalars to Python numbers before comparing probabilities with
random draws or adding sampling weights.

.. code-block:: python

   import networkx as nx
   from graph_tiger.failures import sample_failures
   from graph_tiger.evaluation import evaluate

   g = nx.path_graph(10)
   for rule in [{'count': 2}, {'probability': .2}]:
       cases = sample_failures(g, trials=50, seed=17, **rule)
       report = evaluate(g, metrics='reachable_pairs', scenarios=cases, aggregate='mean')
       print([len(case['remove_nodes']) for case in cases[:6]], report['scores'])

The list shows failure counts for the first six cases. In the
fixed-count sample every entry is two. With independent failures
there is even a chance all ten stations stay open, about
:math:`0.8^{10}` = 0.107. In that case all 10 × 9 / 2 = **45 pairs** can travel.
The printed score averages the reachable pair count over the 50 cases. Keep those cases
and pass them to every plan you compare. A
separate ``trials`` argument in ``evaluate`` repeats a process within
each of those cases. Ten cases with five trials each give 50 runs per plan.

Selecting assets
----------------

Set ``asset='edge'`` to fail links. For individual links a mapped
``probability`` sets independent failure chances. In a fixed-count
sample, ``strength`` sets relative selection weights. A zero chance
excludes a link from the draw. Use ``asset='both'`` for a mixed
population of tagged sites and links. See :ref:`failure-options`.

Suppose one of two links must fail. Relative weights 3 and 1 give
selection chances of 3/4 and 1/4. Independent failure probabilities
of .75 and .25 give the same expected number of failures. They also
give a .75 × .25 chance that both links fail. Save the sampled node
and edge lists together if a later comparison needs the same joint
outage.

When assets share an exposure, use :doc:`a common cause or footprint <hazards>`.

.. rst-class:: practice

   **Practice**  :doc:`Comparing failures and attacks <tutorial-removals>` · :doc:`Generating correlated failures <tutorial-exposure>`
