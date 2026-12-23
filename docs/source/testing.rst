Tests and installation checks
=============================

The quick check and the full installed suite use the same tests as the
source checkout. Start with ``python -m graph_tiger.tests``.

.. _installed-package-checks:

Testing an installed package
----------------------------

The :ref:`installation check <load-a-graph-and-measure-it>` runs a small
selection of TIGER's tests. To run the full package suite, use

.. code-block:: console

   python -m graph_tiger.tests --full

TIGER includes pytest, the package tests used in CI and the data they
need to run offline. For example, the suite checks attack rankings on
small graphs, compares optimized plans with exhaustive search and
replays outages on the Oregon and Gnutella networks.

Add ``-v`` to see each test result. The summary lists skipped tests and
their reasons. For example, CPU and GPU comparisons need a CUDA device,
and video export needs FFmpeg.

.. _experiment-tests:

.. _checkout-tests:

.. _checking-the-results:

Accuracy and regression tests
-----------------------------

The repository also contains checks for the documentation and its figures.
To include them, run these commands from the repository root.

.. code-block:: console

   python -m pip install -e ".[test]"
   python -m pytest tests

To run individual suites, use the first two commands below. The last
command lists the MIOBI options without loading any datasets.

.. code-block:: console

   python -m pytest tests/accuracy tests/experiments tests/performance
   python -m pytest tests/reproduction
   python -m tests.reproduction.miobi.run --help

The accuracy suite uses small constructed graphs and stored dataset values.
The AS-733 test checks that the loader removes 383 self-loops, keeps all
3,015 nodes and passes the resulting graph directly to an epidemic simulation.
The Gnutella outage test uses all 6,301 nodes. The historical spectral
benchmarks use ``largest_component=True`` to reproduce the original
6,299-node graph and check its edge list against the recorded fingerprint.
The scenario tests check feasible edits and intervention ordering. Performance
tests check the number of exact evaluations for each search strategy.

The profile tests use twelve networks. Each network
uses its own names for the seven edge roles. The tests reload it from GraphML,
compare scores with reference calculations and follow an outage through ten
process models. One profile also checks every attack–defense pair.

.. code-block:: console

   python -m pytest tests/experiments/scenarios/test_profiles.py

To run all twelve profiles and print the number of policy pairs and
simulations checked, use the following command from the checkout root.

.. code-block:: console

   python -m tests.experiments.scenarios.profiles

The :download:`test and experiment guide <../../tests/README.md>`
lists the other comparisons and their inputs, including the
:ref:`search timing study <running-a-study>`.

Checking graph support in a source checkout
-------------------------------------------

Run ``python -m pytest tests/accuracy/test_graph_support.py`` for the
regular CPU matrix. It covers connected and split graphs, isolated vertices,
one-way routes and cycles. It checks scores, rejection of unsupported
graphs, invalid fields and preservation of the caller's graph.
The same file runs every attack and defense pair in both orders on
plain graphs and graphs with all seven roles mapped. It checks the
second selector against the graph left by the first move.

The integration tests in ``tests/integration/test_directed.py`` check
PageRank against its stationary equations, compare connectivity with
explicit cuts and replay directed edits. The lateral movement tests in
``tests/integration/test_lateral_timelines.py`` run every policy pair in
both orders with all three movement rules on directed and undirected
graphs. They also check expected rejections for NetShield on digraphs.

Extended checks on pull requests
--------------------------------

The extended checks run on Python 3.12 for each pull request. To match
CI, install the reference versions from the repository root.

.. code-block:: console

   python -m pip install -e ".[test]" -c tests/constraints.txt

The scientific job checks how direction, component selection and edge
weights interact. Seven tests make 206,752 comparisons, including
PageRank against a direct linear solve, small searches against all
feasible plans in the candidate set, and serial against parallel replay.

.. code-block:: console

   python -m pytest tests/accuracy/directed_matrix.py -q

The graph support job expands the regular matrix from 11 to 130 field
configurations. It tests every subset of the seven roles plus plain
and unit-weight controls. The ``graph-support`` artifact contains a CSV
with 330,720 outcomes across eight graphs and 318 operations. Each row
records a result, an expected rejection, an undefined score or an
infinite value. The ``check`` column tells you what evidence each
row provides.

* ``support`` checks whether TIGER handles the input as expected.
* ``reference`` also compares the result with an independent calculation.
* ``reference+equivalence`` checks the score independently and verifies
  that replaying a plan gives the same score.

The audit computes reference values once per graph and weight configuration.
For example, it uses the Floyd–Warshall algorithm to calculate distances
and a Laplacian determinant to count spanning trees. Direct calls and
evaluation share these references. Normalized scores use the corresponding
reference scale.

For exact one-edit searches, the test also enumerates the best attainable
pair count independently. A plan can replay correctly and still leave
a better edit unused. For heuristics, the checks cover the edit, budget
and resulting score without assuming that the search found an optimum.

To generate the same file locally, run

.. code-block:: console

   python -c "from tests.accuracy.test_graph_support import write_audit; write_audit('graph-support.csv')"

Checking combinations and regressions
-------------------------------------

Two equivalent descriptions of an experiment should lead to the same
decision. For example, changing the units of demand and capacity together
should preserve the chosen upgrade. The pull request tests check these
relationships against small networks with independently calculated answers.
They also test inputs just below, at and above an activation threshold
and compare every round of the simulation with a timeline replay.

The scientific job compares the six discovery functions with the list of
capabilities under test. Its ``correctness.json`` report names the checks
that ran for each entry, including the separate set of processes available
in timelines. Use the graph support CSV to distinguish an independent
calculation from a successful call.

The job checks every required test ID against passing results. The graph
matrix checks its operations against a separate inventory, including
first-order screens, probe screens and low-rank updates. The controls
remove a whole family, drop an independent answer, downgrade a check
and omit a test result to verify that each omission fails CI.

Run the numerical checks locally with

.. code-block:: console

   python -m pytest tests/accuracy/test_approximation.py tests/accuracy/test_spectral_estimates.py

These compare full-rank calculations across interfaces and node orders,
check both sides of the dense and sparse solver cutoff, and verify
resistance using edge cuts on trees and spanning forests on small graphs.

Reproducing a generated failure
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The generated experiments use small graphs so that the tests can enumerate
routes, compute dense matrix references and reconstruct the network after
each event. For example, an intervention can leave the number of infections
unchanged while changing which sites are still connected. The tests check
the graph and the process outcomes at each step.

Pull requests exercise every pair of settings in each generator. The
nightly run covers four settings at a time and adds random draws.
The first argument gives the number of extra draws and the second sets
the seed. To repeat a run, use the seed printed in the job log.

.. code-block:: console

   python -m tests.accuracy.test_interactions 256 17
   python -m tests.accuracy.test_properties 256 17

When a generated case fails, CI saves the original input and a smaller
case in the job artifacts. The reducer removes edges and events while
the same check still fails. To replay both inputs, pass the downloaded
JSON file to ``python -m tests.accuracy.test_properties``. For local runs,
set ``TIGER_FAILURE_DIR`` to a directory where TIGER can save the cases.

Checking the tests themselves
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On pull requests and each week, the mutation job checks whether the tests
detect deliberate errors. It first runs the original tests, then changes
one line at a time in a temporary copy of TIGER. Each change must make
the selected test fail an assertion. An assertion raised by TIGER itself
counts as an unexpected exception. Use ``--extended`` to run the additional
comparisons that the weekly job checks at decision boundaries.

.. code-block:: console

   python -m tests.regression.mutations

Checking approximate scores and decisions
------------------------------------------

The trace tests compare scores to dense matrix calculations, check
sampling error against repeated trials, and replay the chosen edits.
They also cover repeated eigenvalues, changing edge sets and exhausted
Lanczos budgets. Run them together from a checkout.

.. code-block:: console

   python -m pytest tests/accuracy/test_approximation.py tests/integration/test_trace_measures.py

Checking the documentation
--------------------------

From the checkout root, install the test, visualization and documentation
dependencies. Use Python 3.11 to match the hosted documentation build.
Then build the HTML and check the links, script downloads and tables.

.. code-block:: console

   python -m pip install -e ".[test,visualization]"
   python -m pip install -r docs/requirements.txt
   python -m sphinx -W -b html docs/source docs/_build/html
   python docs/check_build.py docs/_build/html
   python docs/check_examples.py docs/_build/html --full

The last command runs the examples in temporary folders. It includes
the longer network studies and skips optional GPU examples unless
you request ``--gpu`` on a supported device.
