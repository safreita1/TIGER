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

To export the expanded :doc:`graph-support` matrix from the repository
root, run the following command. It checks every subset of the seven
edge roles, plus plain and mapped unit-weight controls. A row records
one call, including expected rejections, undefined scores and infinities.

.. code-block:: console

   python -c "from tests.accuracy.test_graph_support import write_audit; write_audit('graph-support.csv')"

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
