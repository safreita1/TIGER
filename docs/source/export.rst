Animation and export
====================

Use a PDF for comparing a few states side by side. A movie helps follow
a sequence when the order of changes matters. Keep the observations with
either format so someone can check the totals without reading off pixels.

.. contents:: On this page
   :local:
   :backlinks: none
   :depth: 1
   :class: page-toc

.. _visualization-visualization-export:

.. raw:: html

   <span id="visualization-export"></span>

.. _result-plots-and-export:

Save plots and export results
-----------------------------

TIGER saves built-in plots under ``plots/`` in the current working
directory. Examples that call Matplotlib’s ``savefig`` directly write
to the path given in the script. Run them in a fresh folder to avoid
replacing an earlier figure.

For scalable output, call ``fig.savefig("result.svg", bbox_inches="tight")``
before ``plt.show()``. For a PNG, use a ``.png`` filename and set ``dpi=180``.

A simulation with ``steps`` updates has ``steps + 1`` states. Label
whether the first frame shows the intact or already attacked graph.
If the vertical axis shows a fraction, give the denominator.

.. _visualization-visualization-animation-comparison:

.. raw:: html

   <span id="visualization-animation-comparison"></span>

Animation and individual frames
-------------------------------

The frames below follow the :doc:`same SIR outbreak <process-plots>` on
the karate graph. Orange shows current infections, teal shows susceptible
people and purple shows recoveries. For regularly spaced frames, use
the animation exporter.

.. raw:: html

   <p>Set <code>gif_animation=True</code> for MP4 output. TIGER uses FFmpeg on your path, then tries the executable from <code>imageio-ffmpeg</code>, included in the Windows visualization extra. Keep <code>gif_animation=True</code> and add <code>gif_snaps=True</code> to save PDF frames even when FFmpeg is missing. Diffusion videos include every tenth step and the final step. Other models include every step.</p><div class="vis-grid"><figure><a href="guide-results/vis-state-0.svg" target="_blank"><img src="guide-results/vis-state-0.svg" alt="Animation-frame state at step 0" loading="lazy"></a><figcaption>Animation-frame state at step 0 · <a href="guide-results/vis-state-0.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-state-10.svg" target="_blank"><img src="guide-results/vis-state-10.svg" alt="Animation-frame state at step 10" loading="lazy"></a><figcaption>Animation-frame state at step 10 · <a href="guide-results/vis-state-10.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-state-20.svg" target="_blank"><img src="guide-results/vis-state-20.svg" alt="Animation-frame state at step 20" loading="lazy"></a><figcaption>Animation-frame state at step 20 · <a href="guide-results/vis-state-20.pdf">PDF</a></figcaption></figure><figure><a href="guide-results/vis-state-30.svg" target="_blank"><img src="guide-results/vis-state-30.svg" alt="Animation-frame state at step 30" loading="lazy"></a><figcaption>Animation-frame state at step 30 · <a href="guide-results/vis-state-30.pdf">PDF</a></figcaption></figure></div><details class="study-code"><summary>Play a portable preview of these four states</summary><p>This Pillow-generated GIF uses the same recorded states, slowed to 800 ms per frame for inspection. It is a Windows-compatible preview, not output from TIGER’s native MP4 path. Close this panel to hide playback.</p><img class="vis-playback" src="guide-results/vis-playback.gif" alt="Loop through SIR states at steps 0, 10, 20, and 30" loading="lazy"></details><p>Set both <code>gif_animation=True</code> and <code>gif_snaps=True</code> to save the video and the PDF frames together. Look in the <code>gif_snaps</code> folder for steps 0, 10, 20 and 30.</p><details class="study-code" data-gallery-example="animation"><summary>Native animation and frame export</summary><p>This example requests the native MP4 and individual frame outputs produced by TIGER.</p><pre><code>from pathlib import Path
   import matplotlib.pyplot as plt
   import networkx as nx
   from graph_tiger.graphs import graph_loader
   from graph_tiger.diffusion import Diffusion

   G = graph_loader(&quot;karate&quot;)
   nx.set_edge_attributes(G, 1.0, &quot;weight&quot;)
   sim = Diffusion(G, model=&quot;SIR&quot;, b=0.2, d=0.08, c=0.15,
                   seed=17, runs=1, steps=30, gif_animation=True, gif_snaps=True)

   sim.save_dir = str(Path(&quot;plots&quot;) / &quot;sir-animation&quot;)
   Path(sim.save_dir).mkdir(parents=True, exist_ok=True)
   sim.run_simulation()
   plt.close(&quot;all&quot;)
   print(sim.save_dir)</code></pre></details>

.. _visualization-visualization-gallery-files:

.. raw:: html

   <span id="visualization-gallery-files"></span>

.. _reproduce-these-comparisons:

Scripts and data for the figures
--------------------------------

.. raw:: html

   <p>Use the <a href="installation.html#environment-and-optional-dependencies">visualization extra</a> for your installation. Save <a href="guide-results/run-visualization-gallery.py">run-visualization-gallery.py</a> in an empty folder, open a terminal there and run <code>python run-visualization-gallery.py</code>. Look under <code>guide-results/</code> for the files. Each SIR snapshot is rerun to its own horizon from the same seed, and the runner checks rendered color counts against the scalar trajectory. The <a href="guide-results/vis-gallery.json">gallery settings</a> record dependency versions, graph and simulation settings, exact layout coordinates, selected frame times, and file hashes. The <a href="guide-results/vis-states.csv">state-count CSV</a> lets you compare snapshot colors with simulated counts.</p>

Saving the observations
-----------------------

Keep the step number with every observation. Record the graph construction,
input version, model options, seeds and units beside the CSV. A prepared
graph also needs the recipe for building it. In this separate SIS example,
two of eight people start infected (``c=.25``). Each round has a 20%
transmission chance per infectious contact (``b=.2``) and a 10% recovery
chance per infected person (``d=.1``). The CSV gives the mean number
infected across four runs, starting at round zero.

.. code-block:: python

   import csv
   import json
   import networkx as nx
   from graph_tiger.diffusion import Diffusion

   options = dict(model='SIS', runs=4, steps=10, b=.2, d=.1, c=.25, seed=17)
   curve = Diffusion(nx.path_graph(8), **options).run_simulation()
   with open('infections.csv', 'w', newline='') as stream:
       writer = csv.writer(stream)
       writer.writerow(['round', 'mean_infected'])
       writer.writerows(enumerate(curve))
   with open('settings.json', 'w') as stream:
       json.dump(dict(graph='path_graph(8)', model=options), stream, indent=2)

For a comparison across networks, :doc:`decide which inputs to vary <experiments>` before generating the plots.

.. rst-class:: practice

   **Practice**  :doc:`Simulating cascading failures <tutorial-cascades>` · :doc:`Running reproducible experiments <tutorial-workers>`
