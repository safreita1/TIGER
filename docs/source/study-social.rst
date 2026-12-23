Social networks
===============

The starting nodes of a spreading process determine who can receive a
message in the first round. Choosing nodes with many neighbors can
increase that initial audience, but their contacts may overlap.

**Do five well-connected authors reach more readers?**

Use a coauthorship link as a possible route for a message. Place the same number of initial copies in two ways and count the readers reached in twelve rounds.

Comparison
----------

We use the largest connected component of CA-GrQc. The loader removes
self-loops so that each link represents two distinct coauthors.
Of the 4,158 authors, give the message to the five with the most
coauthors or to five chosen uniformly at random. These starting
authors are the seeds. Redraw only the random group in each of
twenty trials.

Run an independent cascade for twelve rounds. Each newly reached
author has one attempt to pass the message to each unreached
coauthor, with an 8% chance of success per attempt. Count everyone
reached by round twelve, including the seeds.

Results
-------

The high-degree starts reach **140.2 authors** on average, including the seeds. Random starts reach **23.85**. One random start reaches 151, above the targeted mean.

.. figure:: _extra/study-results/social.svg
   :alt: The high-degree starts reach 140.2 authors on average, including the seeds. Random starts reach 23.85. One random start reaches 151, above the targeted mean.
   :align: center

   Dots mark the mean. Lines span observed values within each group.

The observed spread reflects both seed placement and the random transmission attempts. Coauthorship supplies possible contact. The activation probabilities are assumptions. Results apply only to the selected component.

When does the difference appear?
--------------------------------

After one round the mean audiences are already 31.45 and 7.00, including
the five starting authors. Subtract those five to count new readers.
The high-degree seeds reach **26.45** new readers on average in
round one, compared with **2** for the random seeds. Several authors
can recommend the message to the same reader. Count that reader
once, even when both recommendations succeed.

When does spreading the seeds help?
-----------------------------------

The author network mixes differences in degree and group structure.
Isolate the role of reinforcement with two groups of six. Everyone in
each group is connected. One bridge joins sites 5 and 6. Place two
seeds either together at 0 and 5 or apart at 0 and 11.

Under independent cascade, each attempt succeeds with probability 0.3.
Over forty runs of eight rounds, starting together reaches **5.80**
sites on average, including only 0.875 in the other group. Starting
apart reaches **8.775** in total, split 4.5 and 4.275.

Now require two active neighbors, each contributing one unit. Seeding
one person per group stalls at two. Together the seeds activate all
six on their side. The bridge contributes only one unit on the other
side, so the process stops there. The preferred placement reverses.

So far we have counted everyone who adopted a single message. If two
messages compete, can one early tie decide who reaches more people?
Start A at 5 and B at 11 with certain transmission.
Both reach 6 in the first round. Giving A priority brings its count
to seven. Giving B priority leaves A with six.

.. figure:: _extra/study-results/communities.svg
   :alt: The cascade reaches more people with separate seeds, while the threshold rule favors seeds together. A wins one extra site if it has priority.
   :align: center

   The first four rows count all adopters. The final two count message A only, with ties decided by the named message.


Only the two independent cascade rows (first and third) use repeated
random trials. The threshold and priority rules give a single outcome
for each setting. All three models use assumed rules for adoption.

Recreating the comparison
-------------------------

Extract the `study bundle <tiger-studies.zip>`_ as described in :doc:`case-studies`. Run the command from the extracted folder.

.. code-block:: console

   python studies.py results --full --study social

`Observations <study-results/social.csv>`_ · `Figure <study-results/social.svg>`_ · `Follow-up data <study-results/communities.csv>`_ · `Follow-up figure <study-results/communities.svg>`_ · `Settings <study-results/settings.json>`_ · `Sources <study-results/sources.txt>`_

**Related tutorials**  :doc:`tutorial-generate` · :doc:`tutorial-importance` · :doc:`tutorial-messages` · :doc:`tutorial-choose` · :doc:`tutorial-workers`
