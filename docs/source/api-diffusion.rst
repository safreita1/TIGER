graph_tiger.diffusion
=====================

Use ``Diffusion`` for an epidemic on a contact graph. Choose :doc:`whether recovery gives immunity <epidemics>` first. The returned curve counts infected nodes for SIS and recovered nodes for SIR. After ``run_single_sim()``, read ``sim.sim_info[t]["failed"]`` for current SIR infections. The SIR recovered count includes pre-vaccinated nodes. Subtract the step-zero count for recoveries due to infection.

See :ref:`weighted-plans` for the shared ``edge_fields`` argument, supported
roles and a worked example.

.. raw:: html

   <p>Expand an entry for parameters, return values and source code. <a href="api.html">All modules</a>.</p><label for="api-filter">Filter functions and methods</label><input id="api-filter" type="search" placeholder="Name, parameter, or description"><p id="api-count" aria-live="polite"></p><div class="api-module" id="module-diffusion"><details class="api-entry" id="api-diffusion-Diffusion"><summary><code>Diffusion(graph, model='SIS', runs=10, steps=5000, b=0.00208, d=0.01, c=1, **kwargs)</code></summary><div class="api-body"><p>Synchronous SIS/SIR dynamics on a contact graph. SIS returns infected counts. SIR returns recovered counts. Give all contacts the same probability with <code>b</code> or map an edge attribute with <code>edge_fields={'probability': 'risk'}</code>. Use only one of these options.</p><div class="table-scroll"><table><thead><tr><th>Parameter</th><th>Meaning / default</th></tr></thead><tbody><tr><td><code>graph</code></td><td>Undirected simple NetworkX graph. See Network inputs for node ordering, conversions, and weight conventions.</td></tr><tr><td><code>model</code></td><td>SIS (default) or SIR.</td></tr><tr><td><code>runs</code></td><td>Positive integer; number of realizations for run_simulation, default 10 in simulation subclasses.</td></tr><tr><td><code>steps</code></td><td>Nonnegative transition limit. Returned trajectories have steps+1 entries, including index 0.</td></tr><tr><td><code>b</code></td><td>Per-step transmission probability on each infected–susceptible edge, in [0,1]. Defaults to 0.00208. Omit when mapping a probability field.</td></tr><tr><td><code>d</code></td><td>Per-step recovery probability for each initially infected node in the step, in [0,1]; default 0.01.</td></tr><tr><td><code>c</code></td><td>Initially infected fraction in [0,1], default 1. Uses floor(c*n) nodes, before vaccination.</td></tr><tr><td><code>seed</code></td><td>Integer or None (default 1 for simulations). Initializes per-instance random generators; resets advance to a new reproducible realization.</td></tr><tr><td><code>plot_transition</code></td><td>Boolean, default False. Save selected first-run snapshots.</td></tr><tr><td><code>gif_animation</code></td><td>Boolean, default False. Write an MP4 with FFmpeg on Linux, macOS or Windows.</td></tr><tr><td><code>gif_snaps</code></td><td>Boolean, default False. With <code>gif_animation=True</code>, also save PDF frames in <code>gif_snaps/</code>.</td></tr><tr><td><code>node_style</code></td><td>Use <code>None</code> for supplied coordinates or automatic placement. Choose <code>force_atlas</code> with the visualization extra.</td></tr><tr><td><code>edge_style</code></td><td>None (straight edges) or bundled (optional dependency).</td></tr><tr><td><code>fa_iter</code></td><td>Positive integer, default 200; ForceAtlas2 iterations.</td></tr><tr><td><code>diffusion</code></td><td>None, min (vaccination/contact deletion), or max (edge addition/rewiring); default None.</td></tr><tr><td><code>method</code></td><td>Selection key required when diffusion is min or max.</td></tr><tr><td><code>k</code></td><td>Nonnegative intervention budget when diffusion is requested; default None.</td></tr><tr><td><code>n_jobs</code></td><td>CPU processes for independent repetitions. Use 1 for serial execution (default), a positive count, -1 for all available CPUs, or <a href="parallelism.html#simulation-sweeps"><code>auto</code> for a size-based budget</a>.</td></tr><tr><td><code>backend</code></td><td>Default <code>cpu</code>. Use <code>auto</code> or <code>gpu</code> for <a href="parallelism.html#gpu-support-by-operation">supported operations</a> with one TIGER worker.</td></tr><tr><td><code>min_gpu_nodes</code></td><td>Minimum graph order for automatic device eligibility. Default <code>None</code> uses the operation threshold. Runtime checks still apply.</td></tr></tbody></table></div><p><strong>Returns</strong> A configured Diffusion instance. Construction initializes the graph, state and random generators.</p><p><a href="reproducibility.html#outputs-and-history">Output shapes, state lifecycle, stopping and random-seed conventions</a></p><p>References: <a href="references.html#ref-kermack1927contribution">A contribution to the mathematical theory of epidemics (1927)</a></p><details class="source-code"><summary>View source code</summary><pre><code>class Diffusion(Simulation):
       &quot;&quot;&quot;
       Simulates the propagation of a virus using either the SIS or SIR model :cite:`kermack1927contribution`.

       :param graph: contact network
       :param model: a string to set the model type (i.e., SIS or SIR)
       :param runs: an integer number of times to run the simulation
       :param steps: an integer number of steps to run a single simulation
       :param b: float representing birth rate of virus (probability of transmitting disease to each neighbor)
       :param d: float representing death rate of virus (probability of each infected node healing)
       :param c: fraction of initially infected nodes
       :param kwargs: see parent class Simulation for additional options
       &quot;&quot;&quot;

       def __init__(self, graph, model='SIS', runs=10, steps=5000, b=0.00208, d=0.01, c=1, **kwargs):
           super().__init__(graph, runs, steps, **kwargs)

           self.prm.update({
               'model': model,
               'b': b,
               'd': d,
               'c': c,

               'diffusion': None,
               'method': None,
               'k': None
           })

           self.prm.update(kwargs)
           self.validate_parameters()

           self.vaccinated = set()
           self.infected = set()

           if self.prm['plot_transition'] or self.prm['gif_animation']:
               self.node_pos, self.edge_pos = self.get_graph_coordinates()

           self.save_dir = os.path.join(os.getcwd(), 'plots', self.get_plot_title(steps))
           os.makedirs(self.save_dir, exist_ok=True)

           self.reset_simulation()

       def get_effective_strength(self):
           &quot;&quot;&quot;
           Gets the effective string of the virus. This is a factor of the spectral radius (first eigenvalue) of graph,
           the virus birth rate 'b' and the virus death rate 'd'

           :return: a float for virus effective strength
           &quot;&quot;&quot;

           if self.prm['d'] == 0:
               return np.inf

           return round(spectral_radius(self.graph) * self.prm['b'] / self.prm['d'], 2)

       def reset_simulation(self):
           &quot;&quot;&quot;
           Resets the simulation between each run
           &quot;&quot;&quot;

           self.begin_reset()

           self.graph = self.graph_og.copy()
           self.vaccinated = set()
           self.sim_info = defaultdict()

           self.infected = set(self.rng.choice(list(self.graph.nodes), size=int(self.prm['c'] * len(self.graph)), replace=False).tolist())

           # decrease network diffusion
           if self.prm['diffusion'] == 'min' and self.prm['k'] &gt; 0:

               if get_attack_category(self.prm['method']) == 'node':
                   self.vaccinated = set(run_attack_method(self.graph, self.prm['method'], self.prm['k'], seed=self.get_random_seed()))
                   self.infected = self.infected.difference(self.vaccinated)

               elif get_attack_category(self.prm['method']) == 'edge':
                   edge_info = run_attack_method(self.graph, self.prm['method'], self.prm['k'], seed=self.get_random_seed())
                   self.graph.remove_edges_from(edge_info)
               else:
                   print(self.prm['method'], 'not available')

           # increase network diffusion
           elif self.prm['diffusion'] == 'max' and self.prm['k'] &gt; 0:

               if get_defense_category(self.prm['method']) == 'edge':
                   edge_info = run_defense_method(self.graph, self.prm['method'], self.prm['k'], seed=self.get_random_seed())

                   self.graph.add_edges_from(edge_info['added'])
                   if 'removed' in edge_info:
                       self.graph.remove_edges_from(edge_info['removed'])
               else:
                   print(self.prm['method'], 'not available')

           elif self.prm['diffusion'] is not None:
               print(self.prm['diffusion'], &quot;not available or k &lt;= 0&quot;)

           self.track_simulation(step=0)

       def validate_parameters(self):
           &quot;&quot;&quot;
           Validate discrete-time SIS/SIR parameters.
           &quot;&quot;&quot;

           if self.prm['model'] not in ['SIS', 'SIR']:
               raise ValueError(&quot;model must be 'SIS' or 'SIR'&quot;)
           if self.prm['b'] &lt; 0 or self.prm['b'] &gt; 1:
               raise ValueError('b must satisfy 0 &lt;= b &lt;= 1')
           if self.prm['d'] &lt; 0 or self.prm['d'] &gt; 1:
               raise ValueError('d must satisfy 0 &lt;= d &lt;= 1')
           if self.prm['c'] &lt; 0 or self.prm['c'] &gt; 1:
               raise ValueError('c must satisfy 0 &lt;= c &lt;= 1')
           if self.prm['runs'] &lt;= 0:
               raise ValueError('runs must be positive')
           if self.prm['steps'] &lt; 0:
               raise ValueError('steps must be nonnegative')
           if self.prm['diffusion'] not in [None, 'min', 'max']:
               raise ValueError(&quot;diffusion must be None, 'min', or 'max'&quot;)
           if self.prm['diffusion'] is not None and (self.prm['k'] is None or self.prm['k'] &lt; 0):
               raise ValueError('k must be nonnegative when diffusion is requested')

       def track_simulation(self, step):
           &quot;&quot;&quot;
             Keeps track of important simulation information at each step of the simulation

             :param step: current simulation iteration
             &quot;&quot;&quot;

           self.sim_info[step] = {
               'status': [1 if n in self.infected else 0 for n in self.graph.nodes],
               'failed': len(self.infected),
               'recovered': len(self.vaccinated),
               'protected': self.vaccinated
           }

       def run_single_sim(self):
           &quot;&quot;&quot;
           The initially infected nodes are chosen uniformly at random. At each time step,
           each contact transmits independently with probability 'b' or its mapped edge probability.
           Every node infected at the start of the step recovers with probability 'd' and
           becomes susceptible again in SIS or permanently recovered in SIR.
           &quot;&quot;&quot;

           for step in range(self.prm['steps']):
               infected_new = set()
               for node in self.infected:
                   nbrs = self.graph.neighbors(node)
                   nbrs = set(nbrs).difference(self.infected).difference(self.vaccinated)

                   nbrs_infected = set([n for n in nbrs if self.random.random() &lt; self.prm['b']])
                   infected_new = infected_new.union(nbrs_infected)

               cured = set([n for n in self.infected if self.random.random() &lt; self.prm['d']])

               self.infected = self.infected.union(infected_new)
               self.infected = self.infected.difference(cured)

               if self.prm['model'] == 'SIR':
                   self.vaccinated.update(cured)

               self.track_simulation(step + 1)

           if self.prm['model'] == 'SIS':
               history = [self.sim_info[step]['failed'] for step in range(self.prm['steps'] + 1)]
           else:
               history = [self.sim_info[step]['recovered'] for step in range(self.prm['steps'] + 1)]

           return history</code></pre></details></div></details><details class="api-entry" id="api-diffusion-Diffusion-get_effective_strength"><summary><code>Diffusion.get_effective_strength()</code></summary><div class="api-body"><p>Compute <a href="epidemics.html#effective-strength">effective strength</a> from the spectral radius and the transmission and recovery probabilities.</p><p><strong>Returns</strong> the score rounded to two decimals, or infinity when the recovery probability is zero.</p><details class="source-code"><summary>View source code</summary><pre><code>def get_effective_strength(self):
           &quot;&quot;&quot;
           Gets the effective string of the virus. This is a factor of the spectral radius (first eigenvalue) of graph,
           the virus birth rate 'b' and the virus death rate 'd'

           :return: a float for virus effective strength
           &quot;&quot;&quot;

           if self.prm['d'] == 0:
               return np.inf

           return round(spectral_radius(self.graph) * self.prm['b'] / self.prm['d'], 2)</code></pre></details></div></details><details class="api-entry" id="api-diffusion-Diffusion-reset_simulation"><summary><code>Diffusion.reset_simulation()</code></summary><div class="api-body"><p>Resets the simulation between each run</p><p><strong>Returns</strong> No result value is documented; this method updates instance state or writes plotting artifacts.</p><details class="source-code"><summary>View source code</summary><pre><code>def reset_simulation(self):
           &quot;&quot;&quot;
           Resets the simulation between each run
           &quot;&quot;&quot;

           self.begin_reset()

           self.graph = self.graph_og.copy()
           self.vaccinated = set()
           self.sim_info = defaultdict()

           self.infected = set(self.rng.choice(list(self.graph.nodes), size=int(self.prm['c'] * len(self.graph)), replace=False).tolist())

           # decrease network diffusion
           if self.prm['diffusion'] == 'min' and self.prm['k'] &gt; 0:

               if get_attack_category(self.prm['method']) == 'node':
                   self.vaccinated = set(run_attack_method(self.graph, self.prm['method'], self.prm['k'], seed=self.get_random_seed()))
                   self.infected = self.infected.difference(self.vaccinated)

               elif get_attack_category(self.prm['method']) == 'edge':
                   edge_info = run_attack_method(self.graph, self.prm['method'], self.prm['k'], seed=self.get_random_seed())
                   self.graph.remove_edges_from(edge_info)
               else:
                   print(self.prm['method'], 'not available')

           # increase network diffusion
           elif self.prm['diffusion'] == 'max' and self.prm['k'] &gt; 0:

               if get_defense_category(self.prm['method']) == 'edge':
                   edge_info = run_defense_method(self.graph, self.prm['method'], self.prm['k'], seed=self.get_random_seed())

                   self.graph.add_edges_from(edge_info['added'])
                   if 'removed' in edge_info:
                       self.graph.remove_edges_from(edge_info['removed'])
               else:
                   print(self.prm['method'], 'not available')

           elif self.prm['diffusion'] is not None:
               print(self.prm['diffusion'], &quot;not available or k &lt;= 0&quot;)

           self.track_simulation(step=0)</code></pre></details></div></details><details class="api-entry" id="api-diffusion-Diffusion-validate_parameters"><summary><code>Diffusion.validate_parameters()</code></summary><div class="api-body"><p>Validate discrete-time SIS/SIR parameters.</p><p><strong>Returns</strong> No result value is documented; this method updates instance state or writes plotting artifacts.</p><details class="source-code"><summary>View source code</summary><pre><code>def validate_parameters(self):
           &quot;&quot;&quot;
           Validate discrete-time SIS/SIR parameters.
           &quot;&quot;&quot;

           if self.prm['model'] not in ['SIS', 'SIR']:
               raise ValueError(&quot;model must be 'SIS' or 'SIR'&quot;)
           if self.prm['b'] &lt; 0 or self.prm['b'] &gt; 1:
               raise ValueError('b must satisfy 0 &lt;= b &lt;= 1')
           if self.prm['d'] &lt; 0 or self.prm['d'] &gt; 1:
               raise ValueError('d must satisfy 0 &lt;= d &lt;= 1')
           if self.prm['c'] &lt; 0 or self.prm['c'] &gt; 1:
               raise ValueError('c must satisfy 0 &lt;= c &lt;= 1')
           if self.prm['runs'] &lt;= 0:
               raise ValueError('runs must be positive')
           if self.prm['steps'] &lt; 0:
               raise ValueError('steps must be nonnegative')
           if self.prm['diffusion'] not in [None, 'min', 'max']:
               raise ValueError(&quot;diffusion must be None, 'min', or 'max'&quot;)
           if self.prm['diffusion'] is not None and (self.prm['k'] is None or self.prm['k'] &lt; 0):
               raise ValueError('k must be nonnegative when diffusion is requested')</code></pre></details></div></details><details class="api-entry" id="api-diffusion-Diffusion-track_simulation"><summary><code>Diffusion.track_simulation(step)</code></summary><div class="api-body"><p>Keeps track of important simulation information at each step of the simulation</p><div class="table-scroll"><table><thead><tr><th>Parameter</th><th>Meaning / default</th></tr></thead><tbody><tr><td><code>step</code></td><td>current simulation iteration</td></tr></tbody></table></div><p><strong>Returns</strong> No result value is documented; this method updates instance state or writes plotting artifacts.</p><details class="source-code"><summary>View source code</summary><pre><code>def track_simulation(self, step):
           &quot;&quot;&quot;
             Keeps track of important simulation information at each step of the simulation

             :param step: current simulation iteration
             &quot;&quot;&quot;

           self.sim_info[step] = {
               'status': [1 if n in self.infected else 0 for n in self.graph.nodes],
               'failed': len(self.infected),
               'recovered': len(self.vaccinated),
               'protected': self.vaccinated
           }</code></pre></details></div></details><details class="api-entry" id="api-diffusion-Diffusion-run_single_sim"><summary><code>Diffusion.run_single_sim()</code></summary><div class="api-body"><p>The initially infected nodes are chosen uniformly at random. At each time step,
   each contact transmits independently with probability 'b' or its mapped edge probability.
   Every node infected at the start of the step recovers with probability 'd' and
   becomes susceptible again in SIS or permanently recovered in SIR.</p><p><strong>Returns</strong> List of steps+1 values. Attack/Defense and non-Crucitti cascades: selected measure. Crucitti: weighted efficiency. SIS: infected count. SIR: recovered count. run_simulation averages these across runs.</p><details class="source-code"><summary>View source code</summary><pre><code>def run_single_sim(self):
           &quot;&quot;&quot;
           The initially infected nodes are chosen uniformly at random. At each time step,
           each contact transmits independently with probability 'b' or its mapped edge probability.
           Every node infected at the start of the step recovers with probability 'd' and
           becomes susceptible again in SIS or permanently recovered in SIR.
           &quot;&quot;&quot;

           for step in range(self.prm['steps']):
               infected_new = set()
               for node in self.infected:
                   nbrs = self.graph.neighbors(node)
                   nbrs = set(nbrs).difference(self.infected).difference(self.vaccinated)

                   nbrs_infected = set([n for n in nbrs if self.random.random() &lt; self.prm['b']])
                   infected_new = infected_new.union(nbrs_infected)

               cured = set([n for n in self.infected if self.random.random() &lt; self.prm['d']])

               self.infected = self.infected.union(infected_new)
               self.infected = self.infected.difference(cured)

               if self.prm['model'] == 'SIR':
                   self.vaccinated.update(cured)

               self.track_simulation(step + 1)

           if self.prm['model'] == 'SIS':
               history = [self.sim_info[step]['failed'] for step in range(self.prm['steps'] + 1)]
           else:
               history = [self.sim_info[step]['recovered'] for step in range(self.prm['steps'] + 1)]

           return history</code></pre></details></div></details></div>
