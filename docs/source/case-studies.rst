Case studies
============

A case study tests whether a choice of model or intervention changes an
outcome that matters for a particular network. Each study defines that
outcome, compares alternatives on the same inputs and explains what the
results can establish.

For example, a road can stay open despite a long detour. A pump can be
working at the end of a shift after hours without service. The studies
measure travel time and time without service to capture those differences.

:doc:`study-roads`
   How many trips become impractical when roads close?

:doc:`study-water`
   Protect a junction or build a bypass?

:doc:`study-power`
   Can a different sharing rule prevent an overload?

:doc:`study-internet`
   Does a fixed degree sequence determine damage?

:doc:`study-social`
   Do five well-connected authors reach more readers?

:doc:`study-households`
   Does vaccinating the most connected people reduce persistence?

:doc:`study-supply`
   How early must a repair crew arrive?

:doc:`study-monitoring`
   Which monitor limits the longest wait?

.. toctree::
   :maxdepth: 1
   :hidden:

   study-roads
   study-water
   study-power
   study-internet
   study-social
   study-households
   study-supply
   study-monitoring

Running the studies
-------------------

`Download the study bundle <tiger-studies.zip>`_ and extract it. With
:doc:`TIGER 0.9.0 <installation>` installed, run one comparison from
that directory. Omit ``--full`` for a shorter check or omit ``--study roads``
to run all eight. Use a fresh output directory to keep the bundled
observations available for comparison.

.. code-block:: console

   python studies.py results --full --study roads

Each run produces two comparisons. The first establishes the baseline.
The second changes an assumption that could affect the decision.
For roads, ``roads.csv`` records network-wide disruption and
``detours.csv`` tests one bypass from a single origin. Each page links
both datasets.

The `runner <study-results/studies.py>`_ writes a CSV and a chart per
comparison, a junction map for Seattle and `settings.json <study-results/settings.json>`_.
A row is one observation. The ``value`` column supplies the plotted outcome.
Dots mark group means and lines span observed minima and maxima. Some
groups vary a model setting instead of repeating the same conditions.
Use the columns identifying those settings to separate their effects.
A single deterministic observation has no range.

The settings file records software versions, elapsed seconds per
comparison and SHA-256 hashes of the runner and its inputs. All sixteen
comparisons took about seventy seconds on the recorded Windows CPU with
the data available locally. Downloads and hardware can change that time.

The `road <study-results/seattle.csv>`_ and `contact <study-results/contacts.csv>`_
inputs ship with the runner. Read the `sources and licenses <study-results/sources.txt>`_
before reusing them. KY-2, the Western grid, Oregon-1 and CA-GrQc use
the :doc:`dataset loaders <catalog>` and may require a download on first
use. The last two studies construct their graphs in the script. Check
the `download checksums <checksums.txt>`_ when comparing installations.
