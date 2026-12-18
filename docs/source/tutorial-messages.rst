Simulating information diffusion
================================

An influence model specifies when a node adopts a message and whether it
can later change its mind. A single contact may be enough, or adoption may
require support from several neighbors.

Start a recommendation at one end of a five-person line. Compare two
adoption rules, then allow people to switch opinions or receive competing
messages.

.. rst-class:: lesson-start

About 10 minutes · Builds on :doc:`State changes over time <tutorial-epidemic>`

What happens when messages meet?
--------------------------------

For the first two rules, adoption is permanent. In the independent
cascade each attempt succeeds because ``probability=1``. In the threshold
model each active neighbor contributes one unit. The threshold of 0.5
is an amount of influence, so a single neighbor suffices. Raising it
to two would stop the message at the first site.

In the voter model, only person 0 starts with opinion 1. Each step
selects one person to copy a neighbor’s opinion. In the last run messages 1 and 2 start at opposite ends. The
first message in ``priority`` wins a simultaneous arrival. The returned
count tracks message 1.

Run ``python messages.py`` from the :doc:`tutorial folder <plans>` after extracting the scripts.

.. literalinclude:: ../../examples/messages.py
   :language: python

:download:`Download messages.py <../../examples/messages.py>`

Checking the result
-------------------

In the first round the cascade and threshold processes each add
one neighbor. The two competing messages reach the middle in round
two. The priority list gives message 1 three sites in total. The
voter count can move in either direction because each update replaces
one opinion.

**Try it.** Reverse the priority list. The second message now wins the middle site in round two. The first message ends at two adopters. Change the competitive cascade check to ``assert curve[-1] == 2``
and compare the printed curves.

**In the guide**  :doc:`simulations` · :doc:`influence` · :doc:`process-plots`

**Applications**  :doc:`study-social` · :doc:`study-monitoring`

**Next**  :doc:`How much reserve prevents a second failure? <tutorial-cascades>`
