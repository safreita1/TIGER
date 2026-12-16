.. _experiment-guide:

.. _choosing-an-experiment:

.. _designing-an-experiment:

.. _comparing-plans-across-outages:

Experimental comparisons
========================

A town can protect one junction. If the crew always tests its choice
against the same closures it used to select the junction, it may
overestimate how well the plan will work next time. Decide which
disruptions to use for selection and which to use for evaluation.

Selecting and testing a plan
----------------------------

On the line **0–1–2–3–4**, use three equally likely closures to choose
a junction. These are the **training cases**. Close site 1, 2 or 3,
one at a time. Protection keeps the chosen site open if it is targeted.
Which site saves the most trips?

The intact line has ten pairs. Closing site 2 leaves two pairs
connected, one on each side. Closing site 1 or 3 leaves three pairs
connected in the longer segment. Protecting site 2 saves eight pairs
when it is targeted, compared with seven for either alternative.
As each site is targeted once, site 2 wins on average.

Keep that choice fixed. The **test cases** close sites 0, 1, 3 and 4,
one at a time. This changes the mix of failures by including the
endpoints and leaving out the center. Compare each closure with and
without protection. Each entry of ``gains`` counts the extra pairs that
can travel because of protection.

.. code-block:: python

   import networkx as nx
   from graph_tiger.optimization import optimize
   from graph_tiger.evaluation import evaluate

   line = nx.path_graph(5)
   training = [{'remove_nodes': [v]} for v in [1, 2, 3]]
   plan = optimize(line, 'protect_node', 1, 'reachable_pairs', 'maximize',
                   scenarios=training, aggregate='mean')
   gains = []
   for v in [0, 1, 3, 4]:
       case = {'remove_nodes': [v]}
       baseline, defended = [evaluate(line, choice, metrics='reachable_pairs',
                                      scenarios=case)['scores']['reachable_pairs']
                             for choice in [None, plan]]
       gains.append(defended - baseline)
   print(plan['actions'], gains)
   assert gains == [0, 0, 0, 0]

The training cases favored site 2. None of the four test closures
targets it, so protection saves zero pairs in this comparison. This is
a deliberate change in the mix of failures. To estimate performance
under a fixed probability model, draw fresh cases from that model
instead. A fresh draw may include a previously seen site.

For a generated network, draw multiple graphs, then repeat the process
on each graph. Record both seeds. A hundred outbreaks on one graph
tell us about that graph. To estimate performance on new graphs,
summarize the outbreaks within each graph before comparing graph means.
Vary repair delay or transmission probability separately and check
whether the preferred action changes. See :doc:`study-water` for a
comparison using a separate set of attack rankings.

Designing a comparison
-----------------------

To test whether the crew chose well, compare two plans under the
same closures. To ask whether the choice travels well to another town,
change the network while keeping the failure rule fixed. Each row
below pairs a question with a worked example and the conditions needed
for a fair comparison.

.. list-table::
   :class: support-table
   :header-rows: 1
   :widths: 30 30 40

   * - Question
     - Where to start
     - What to check
   * - How sensitive is a result to graph structure?
     - :doc:`network-inputs`, :doc:`api-graphs` and :doc:`measures`
     - Record the projection, component selection, size and generator seed.
       Repeat across graph realizations using a
       :ref:`generator suited to the question <choosing-a-generator>`.
   * - Can an approximation change a decision?
     - :ref:`Screening loss <plan-07>` and :ref:`large candidate pools <plan-12>`
     - Rescore a shortlist with the exact objective. On a small graph,
       compare the winner with exhaustive search.
   * - How much do changes to several edges help together?
     - :ref:`Edge sets <plan-02>`, :ref:`rewiring <plan-03>` and :ref:`verified swaps <plan-09>`
     - Compare ranked, greedy and joint search on the same candidate pool.
       Specify which endpoints or degrees a rewire must preserve.
   * - Which intervention slows a process?
     - :doc:`epidemics`, :doc:`influence` and :doc:`cascades`
     - Match initial states and seeds. Compare the full trajectory and
       the termination condition. Compare :ref:`cascade timing <plan-05>` and :ref:`epidemic timing <plan-06>`.
   * - What happens when failures are correlated?
     - :ref:`Failure samples <failure-options>` and :ref:`protection under outages <plan-08>`
     - Keep a common set of scenarios. Compare independent failures with
       a shared risk or a spatial outage.
   * - Which defense protects the most service?
     - :ref:`Protection <plan-08>`, :ref:`swaps <plan-09>`, :ref:`investment <plan-10>` and :ref:`repair <plan-11>`
     - Fix the budget and compare an advance decision with a response
       chosen after observing the outage.
   * - How soon can a monitor detect a disruption?
     - :ref:`Detect or interrupt spread <plan-13>`
     - Evaluate each placement against the same trajectories and specify
       how missed detections affect the score.
   * - Do different backends agree?
     - :doc:`api-utils` and :doc:`gpu`
     - Compare unrounded values and selected actions before measuring speed.
       Check approximation error separately against a direct reference.

.. _running-a-study:

Running experiments from the command line
-----------------------------------------

From a :doc:`source checkout with test dependencies <testing>`, use
``tests/experiments/`` for network studies and ``tests/reproduction/``
for comparisons with published results. To repeat the policy, planning
and worker comparisons across twelve network profiles, run

.. code-block:: console

   python -m tests.experiments.scenarios.profiles

To compare the time taken by three search methods, run the next command on five
seeded graphs. Choose a new file name for each run.

.. code-block:: console

   python -m tests.performance.search_cost search-cost.csv

Here **regret** measures the fraction of the best possible improvement
that the selected link missed. If resistance starts at 100, the best
link lowers it to 80 and the chosen link lowers it to 85, the search
missed 5 of the 20 available units. Its regret is 5/20 = **0.25**.
The CSV
includes the chosen candidate, exact evaluation count, regret,
elapsed time and peak traced allocation. Compare times on the same hardware.
The :download:`test and experiment guide <../../tests/README.md>`
lists the other comparisons and their inputs. See :doc:`combinations`
for event order and :doc:`parallelism` for running trials in parallel.

Counting reachable pairs gives every pair equal importance. What if
the trip to a hospital matters more? You can :doc:`define a measure
for that destination <callbacks>`.

.. rst-class:: practice

   **Practice**  :doc:`Optimizing under constraints <tutorial-investments>` · :doc:`Running reproducible experiments <tutorial-workers>`
