# Changelog

## 0.9.0 - Intervention planning and evaluation

Use `evaluate` for a fixed intervention or timeline and `optimize` to choose
actions within a budget. The existing attack, defense and simulation entry
points remain available. Review the sampling, ordering and numerical changes
below before comparing results with 0.8.0.

### Experiment API

* Stabilize resistance, connectivity and spanning-tree calculations across weak links. Scale tree products before division and keep tied spectral modes together.
* Use the actual retained rank and sample coverage when reporting optimality. Trial records list the estimated scores.
* Warn about unused `edge_attributes` in evaluation and optimization. Existing shared configurations remain valid.

* Discover supported spectral and probe methods with `get_measures(details=True)`. Use `numerics={"verify": "exact", "keep": 5}` to rescore finalists. Searches distinguish estimated from exact optimality.
* Keep vertex probes consistent across edge edits. Earlier plans and paired link estimates retain their streams. Deflation respects tied modes, full-rank requests use exact scores, and diagnostics separate sampling uncertainty from a Lanczos step limit.

* Estimate natural connectivity, effective resistance and log spanning-tree counts with Hutchinson, spectral deflation or Hutch++. Inspect sampling uncertainty, spectral tail bounds and Lanczos work on direct calls. Existing exact defaults and partial spectra remain available.

* Preserve ties in weighted degree rankings and route selection. Validate exact weight bounds before scaling and compare count-based floors before rounding.
* Sum simultaneous load transfers before checking for overload. Keep the default strict comparison at capacity.
* Check exact one-edit optima independently and replay reduced counterexamples in the installed suite.
* Compare direct, normalized and evaluated scores with shared mathematical references. Recompute spectral objectives on replayed graphs.

* Preserve decisions across equivalent trip amounts, capacity units, scenario weights and count ratios. Keep whole strengths exact in degree rankings.
* Accept read-only settings and equivalent fractional attributes on replay. Existing plans retain their original reference checks.
* Check service floors and rank plans before rounding proportional shares. Apply the same service target to whole and fractional requests.
* Preserve shared inputs across offers and save nested attributes with the selected links. Explicit numerical defaults and a decision alone keep the same search.
* Accept scenario and influence mappings across entry points. Compare weighted threshold and support totals before rounding.

* Align threshold decisions across simulations and timelines. Keep dependency weights and snapshot mapping inputs for replay.
* Preserve link attributes in connectivity plans and EdgeRewire without letting annotations change the search.
* Keep fractional capacity changes and service shortfalls, share indexed routes and iterators, and clarify graph type errors.
* Preserve saved outage and trip inputs, including nested array rows. Replay accepts equal numeric attributes across storage types and still checks older plans.
* Keep small trip shortfalls visible and compare expected counts exactly during optimization. Accept route iterators and use the same tied routes for equal edge lengths and hops.
* Treat identical portfolio offers as separate purchases and keep cascade periods through observations. Include routes that touch a geographic outage boundary.
* Report a clear type error when a simulation snapshot is passed to an operation that requires a NetworkX graph.
* Preserve sampled cascade loads for trial replay, including on prepared graphs. Simulation discovery accepts prepared graphs.
* Snapshot arrays and live views for saved plans. Share equivalent trip tables and avoid overflow in demand reachability, capacity allocation and weighted scenario means.
* Restrict centrality inputs to surviving nodes and record temporary loss of directed eigenvector support as an undefined score. Accept exact betweenness settings and NumPy trace flags across experiment interfaces.
* Apply candidate limits after checking availability, update greedy rewiring choices after each edit and reject incomplete plans returned by policies.
* Widen numeric inputs before comparisons and arithmetic in search, measures, policies and simulations. Keep numeric node labels intact.
* Look up policy options with `parameter_locations` and share trip settings from any demand measure.
* Generate candidates at the decision, including new links and relays. Reject duplicate monitors and transmission blocks. Process scores start at initialization, including on replay.
* Widen NumPy inputs before graph generation, sampling and simulation comparisons. Distinguish failed assets from disconnected survivors in attack and defense histories.
* Report requested and applied budgets, attempts and blocked counts for standalone and timeline interventions. All six discovery functions list required and optional parameters.
* Compare scenarios in native precision even when weights are NumPy scalars. Preferential rewiring now checks for a legal replacement before removing a link.
* Check candidate availability and removal or protection costs at the decision. Reject repeated protection, duplicate assets within an action field and unsupported rewiring fields.
* Named attacks report attempts and applied budgets in the trace. Use `trace="both"` for scores and graph snapshots, or plot a requested process score with any trace format.
* Look up measure inputs with `get_measures(details=True)` under `parameters`.
* On timelines, node defenses select additional nodes and rewiring keeps protected links. Protected assets still contribute to the rankings.
* Include routes exactly at the detour limit across distance units. Compute efficiency in common units at extreme scales and widen NumPy capacities before sharing demand.
* Reject conflicting local cascade triggers, explicit capacities with a reserve margin, and standalone edge attributes without an edge intervention. Existing model and budget aliases remain available.
* Standalone defense results report `requested_budget` and `applied_budget`. TIGER warns when the horizon ends before all planned edge edits.
* Policy details include a graph-specific budget bound. Simulation details now derive aliases from the constructors and list optional coupling inputs for all timeline processes.

* Check later attacks and defenses on each candidate graph. When only the unchanged graph lacks enough targets, optimization can still find a feasible plan with `before=None`.
* Keep protected nodes and links in recalculated rankings. An attack tries each target at most once per event. In the karate club example, random protection now retains 25.4% of the original members in the largest component after eight attempts, down from 27.9%.
* Return `None` for epidemic and influence fractions on empty graphs. Counts remain zero.
* Reject unknown node labels in timeline updates, inactive strategy settings and positive budgets without a policy. Simulation details list intervention parameters and aliases.
* Recheck node thresholds after timeline edits. Reject settings for the wrong simulation model, even when passed explicitly at their default value. See `parameters` in `get_simulations(details=True)`.
* Share trial averages across model classes, `simulate` and `evaluate`. Preserve large integer counts and avoid overflow when averaging large finite observations.
* Both evaluation entry points replay saved objectives, reducers and scenarios. For the former module default, pass `metrics="largest_connected_component", scenarios=None`. Multiple scenarios default to a weighted mean.
* Require Boolean flags for graph loading, plotting and numerical options. For example, pass `simple=False` to keep parallel edges. The string `"False"` raises an error.

* Exclude relay endpoints from Crucitti's `original_pair_efficiency` while allowing routes through relays. Plan replay checks the edge attributes used for each competing message.
* Skip decisions that remove a required seed before a process starts. Node maps can cover the original or operating population. Unknown seeds remain input errors.
* Compare integer objectives exactly. Check betweenness sample counts even for zero budgets. Use `plot("process")` for the model score. Simultaneous events use event order in every trace format.
* Use `metrics="process"` to request the timeline model's default score or optimize it with `maximize="process"` or `minimize="process"`. Existing defaults and saved result labels are preserved.
* Replay an evaluation with `trial_seed`. Graph discovery reports applicable targets, required inputs and connectivity restrictions. Timeline details omit standalone attack budgets.
* Break shortest-route ties using node order across direct calculations, simulations and plans. Results can change for tied routes. Explicit routes retain their supplied priority.
* Check candidate lists at zero budget and reject Boolean capacities and scenario weights. Plot node counts by default even when a recorded score is labeled `nodes`.
* Record graph measures at each event with `trace="metrics"`. Simulation results report final standard errors. Use `keep_trials=True` to retain curves and `trial_seed` to repeat a realization.
* Check node capacities and threshold attributes on plan replay. Validate seeds, tracing, search settings and floors before execution. Simulation discovery accepts `edge_fields` and reports default attack budgets. Omitted budgets fit the available targets.
* Six measure variants now use options on the base measure. For example, use `tiger.measure(graph, "number_spanning_trees", log=True)` for the logarithm of the tree count. Use `laplacian="normalized"` for `algebraic_connectivity`, `relative=True` for `spectral_gap`, `normalized=True` for `largest_connected_component` or `reachable_pairs`, and `source` and `target` for `effective_resistance`. Saved plans keep their original result labels.
* Keep full precision from the initial observation of `tiger.simulate`, including repeated and parallel trials. Explicit `raw` settings and the model classes' defaults are unchanged.
* Reuse labeled measures for direct calculations, simulations and accelerated searches. Discovery lists scalar inputs, simulation defaults and timeline outcomes.
* Check policy names even with zero budgets and warn about disabled selections. Accept mixed node and edge failures as a timeline event. Access evaluation results with `result.case(i)` and `result.trial(case=i, trial=j)`.

* List required arguments and graph support with `details=True` on all six discovery functions. Use `get_simulations(graph, timeline=True)` for timeline processes.
* Accept `timeline` on both evaluation and optimization. Add `tiger.decision()`, validate plan slots before search and reject replay of infeasible or incomplete results. Both objective formats default to a weighted mean across scenarios.
* Accept fixed starting infections in standalone trials, report population fractions on timelines and support sampled betweenness attacks in events. Log simulation progress and create plot directories only when saving output.
* Add package functions for graph loading, full-precision measures, simulations, timeline events and plan replay. The existing module imports and defaults remain available.
* Add descriptive simulation options, labeled scores, `maximize` and `minimize`, and independent error handling in `run_measure`. Reject Boolean values in numeric settings.
* Check constraints before using monotonicity to keep a graph unchanged. Report whether a plan is feasible, proved impossible or still unresolved. Use connectivity bounds and direct constructions for simple edge searches.

### Directed graph and timeline fixes

- Supply options directly in `metrics`, `objective` or `robust_measure`.
  Previously, passing a dictionary to `metrics` silently discarded the values.
  Lists of nodes, edges, trips, probabilities and selection weights now
  reject ambiguous inputs that could silently change the result.
- Omit the node or edge in `run_measure` to calculate all scores. Filter
  discovery by target and graph. Use named path and subgraph measures and
  descriptive attack and defense keys with optional `recalculate=True`.
  Lateral movement accepts `random_node`, `degree` and `pagerank`.
- The generic `kind` selectors and abbreviated policy keys are softly
  deprecated for new code. They remain supported without runtime warnings,
  including their original weighting and normalization conventions.
  Default discovery lists and the separate `measure_options` argument remain supported.
- New plans verify edge order on replay. Plans selected with streamed
  scenarios retain reusable inputs in `plan['scenarios']`. Replaying an
  empty iterator raises an error. Use an empty list for intentional omissions.
- Trace events are independent across steps and trials. Trial and scenario
  means handle extreme finite scores and opposing infinities consistently.
- Dataset readers accept directory paths with or without a trailing separator.
  Empty downloads are rejected before they enter the cache.
- Replay keeps ``edge_attributes`` for links added by timeline policies. Directed callbacks receive the source first.
- Check component selection before spectral search and reject directions that only a disabled simulation policy would use.
- Return ``None`` for cut conductance when either side becomes empty.
- The attack, defense and cascade examples use the dataset loader. The
  default cache can load all five packaged datasets offline.
- Simulations, timelines and optimization reuse streamed measure inputs
  across steps and trials, including trips shared with a cascade.
- Parallel histories preserve the original node labels. Independent and
  competitive cascade timelines now use the same random draws as
  `Influence.run_single_sim()`. Earlier seeded timelines can change.
- The scheduled objective comparisons pass a sample size only to
  approximate calculations.

### Measure API

- `run_measure`, plan evaluation, optimization and graph observations in
  simulations share scalar scores and validation. Use
  `get_measures(include_options=True)` for the full list.
- Select node and edge measures by name, including `degree`, `weighted_degree`,
  `pagerank`, `edge_degree`, `weighted_edge_degree` and `edge_betweenness`.
  Degree counts connections and weighted degree sums the mapped strengths.
  Set `normalized=True` for a fraction of the maximum possible degree.
  Existing `vertex_score` and `edge_score` calls retain their original scales.
- Select `log=True` for spanning tree counts, `source` and `target` for
  pair resistance, `relative=True` for the relative adjacency gap and
  `laplacian="normalized"` for degree normalization. Prior keys still work.
- Unknown keywords, missing arguments and incorrect option types raise
  `TypeError`. Unsupported combinations and invalid values raise
  `ValueError`, including on graphs where the score would be undefined.
- Replace the deprecated `use_gpu` Boolean with `backend`. The Boolean
  continues to work and emits a `FutureWarning`. The older measure keys
  remain supported.

### Reproducing the guide

- Rebuild the guide figures and case studies with TIGER 0.9.0 using the
  [experiment download and instructions](docs/source/reproducibility.rst).
  The scientific workflow installs the wheel and checks the downloaded
  programs, measurements and figures outside the source tree.

### Graph input checks

- Use `directed=True` with `get_measures`, `get_attack_methods` and `get_defense_methods` to discover directed support. Route measures count ordered pairs.
- Choose `direction` for centralities, policies, directed cuts, distances and local load sharing. Use `connectivity_kind="strong"` for component scores, plan constraints and largest-component selection. Plans retain this choice on replay.
- Count directed spanning trees with `root` and `direction`. Directed radius and eccentricity require reachability from the relevant vertex. Directed line rankings ignore isolated vertices. Normalized component size is one for a singleton.
- Preserve data direction with `directed=True` on `p2p_gnuetella08`, `cit_hep_th`, `email_eu_all` and `wiki_vote`. Bundled drawings show arrowheads.
- Directed graphs support fixed plans, mixed scenarios, all three rewiring modes, failures, attack and defense simulations, voter updates and cascades. Directed swaps preserve both in-degree and out-degree.
- NetShield and symmetric spectral methods require undirected graphs. NetGel, NetMelt and directed eigenvector rankings check strong connectivity at selection time. The line graph uses unit weights.
- `ER`, `GNM`, `SBM` and `DCSBM` accept `directed=True`. `SWAP` follows the input graph’s direction.
- Direct calls validate mapped edge values. Sparse NetShield requires symmetric, finite, nonnegative input.
- The [graph support guide](docs/source/graph-support.rst) distinguishes route direction, the seven weight roles and outcomes after a split. The source test suite can export the full CPU matrix.

### Optional measure normalization

- Use `spectral_gap` with `normalized=True` for the adjacency gap on
  [0, 1]. The score multiplies the relative gap by (n − 1)/n and needs
  no strength bound. It returns `None` without a positive radius or
  at least two nodes. The default gap and `spectral_gap` with `relative=True`
  retain their previous scales.

- Apply the selected scale throughout simulation curves, including repeated
  runs and plots. Counts default to their original units. Use `normalized=True`
  for population fractions and supply an ideal efficiency for Crucitti.
- Validate fixed bounds before screening edge edits. Preserve eigenvector
  shares across strength units, avoid spending on numerical tree ties and
  protect service ratios from overflow in fixed-width inputs.

- Support shared bounds for weighted distances, clustering and spectral scores.
  Add ideal efficiency, size-scaled algebraic connectivity and explicit
  relative spectral, conductance and normalized Laplacian objectives.
- Add normalized structural counts, weighted wedge closure, original link
  and capacity shares, interval availability and recovery relative to a deadline.

Use `normalized=True` for supported `run_measure` scores, or set it per metric
in `measure_options` for evaluation and optimization. The latter also
supports per-node logarithms with `number_spanning_trees` and `log=True`. Defaults are unchanged. See
[the measure guide](docs/source/measures.rst) for divisors, edge roles
and the difference between current and original graph size.

### Installation

- Run `python -m graph_tiger.tests` for a quick installation check or add
  `--full` for the full package suite. Both use the repository's pytest tests
  and run offline. Add `-v` for individual results.

### Generators, disruptions and figures

- `graph_loader` removes self-loops and keeps all nodes and components by
  default. To reproduce an earlier experiment that kept loops, pass
  `remove_self_loops=False`. Use `largest_component=True` if the experiment
  used only the largest component.
- Add fixed-edge, degree-preserving swap, regular, expected-degree, geometric
  and two block models.
  Check generator parameters and preserve isolated ring vertices on older
  NetworkX versions. Parallel bridge fixtures support explicit simple projection.
- Estimate the probability of reaching a target in a graph with
  [lateral movement](docs/source/lateral.rst). Use fixed access sets or
  sample them with `place_credentials`. Generate directed synthetic
  networks with `graph_loader("ENT", n=500, seed=17)`. Prefer directed
  graphs for lateral movement. The LANL comparison requires one.
  Undirected simulations still support symmetric connections.
- Run `lateral_movement` on directed or undirected timelines. Combine
  disruptions, blocks, monitors and repairs, then score plans with `reached`,
  `caught` and `compromised_count`. The [LANL comparison](docs/source/lateral.rst#comparing-account-layouts-on-the-lanl-graph)
  reports outcomes across 12 batches for each of four layouts.
- Model mixed outages, route and polygon exposure, fragility, support delays,
  selected-trip cascade load, site capacity and operating restrictions.
  Timelines support attribute changes, site repairs and external solver callbacks.
- Draw the operating links at each step, label fractions, separate load and
  capacity, and show extinction. Plot replayed timelines with `trace='graph'`.
  The Windows visualization extra includes an FFmpeg executable.
- Keep the view fixed across frames, separate crowded automatic layouts
  and group long influence legends by tracked state. Show exact agreement
  in benchmark charts and preserve the scale of nonfractional measures.
- Check sparse GPU eigenvector orthogonality before using partial spectra.
- Check guide navigation and downloads in Chromium and replay weighted
  profiles in CI. Extend nightly checks to the full profile study and
  optional guide examples, with CUDA runs on enabled trusted runners.

### Edge attributes

Use `edge_fields` for one or more distance, strength, conductance, capacity,
probability, efficiency and cost attributes. Migrate `weight='minutes'` to
`edge_fields={'distance': 'minutes'}`. Spectra and centralities now require
an explicit mapping to read a literal NetworkX `weight` field. Include
`edge_attributes` for generated additions. Recompute older weighted plans
so their selected values and graph identity can be checked during replay.

### Reproducibility and boundary cases

- A link repaired after a Crucitti process starts uses its mapped efficiency
  even when the outage preceded initialization. Spectral layouts honor the
  strength mapping and ignore unrelated weight attributes.
- Resistance updates, spectral shortlists and weighted centralities handle
  large changes of units. Spatial outages avoid fixed-width overflow when
  computing link midpoints. Weighted examples cover travel time, capacity
  and per-contact transmission probabilities.

- When no site survives, `evaluate` reports undefined cut indices and
  keeps the other observations. A positive chance of infinite resistance
  still gives an infinite mean when scenario weights differ greatly.
- Weighted degree products, cut conductance, modularity and trial standard
  errors handle extreme units more reliably. Default eigenvector scores
  and policies share the same fallback on disconnected graphs.
- Mapped edge values outside the float range raise a field-specific
  `ValueError` before a simulation starts.

- Attack, defense and cascade trajectories retain `None` for undefined
  measurements. A missing observation also leaves a gap in the step mean.
- NetGel skips failed links before requesting addition attributes. Capacity
  changes, demand totals and action costs avoid fixed-width overflow.
- Fixed-width edge attributes are widened before accumulation. Weighted
  spectra, search gains and Crucitti convergence now account for the scale
  of the inputs. Small GPU problems use a dense solver for repeated modes.
- EdgeRewire retains verified improvements that produce a repeated Fiedler
  eigenvalue and stops before attempting another ranking.
- PageRank policies use a tighter convergence tolerance before breaking ties.
  Sampled edge betweenness now scales source contributions consistently across
  supported NetworkX versions. Close rankings and older sampled scores can change.
- Failure sampling and scenario averages handle extreme finite weight scales.
- Truncated resistance uses a tighter solve with extra modes at small ranks
  to resolve repeated eigenvalues. The score still uses the requested rank.
- `graph_tiger.indices.resistance_bounds` bounds the omitted Laplacian tail
  and can increase the rank to meet a requested relative interval width.
- NetGel keeps an extra endpoint candidate to account for forbidden
  self-loops. Eigenvector policies use a tighter tolerance and share a
  fallback for slow convergence on undirected graphs.
- Vertex-connected region sizes now use minimum vertex cuts so a separator
  shared by two regions no longer causes a valid region to disappear.
- Sampled centrality scores use the trial seed. Zero-budget events preserve the
  next selection, and cascade traces include failed relays.
- Competitive cascades use independent random draws for transmissions and
  tie breaks. Seeded results can change from earlier builds. Continuing a
  cascade preserves earlier claims. Use labels other than `None` for messages.
- Repeated calls to `run_single_sim()` continue diffusion and influence from
  the last state without reusing random draws. Call `reset_simulation()` to
  start a new realization.
- Explicit CPU requests skip GPU discovery. Device availability and memory
  are unknown until queried. Sparse spectra handle edgeless graphs and
  spectral scaling avoids overflow for large leading eigenvalues.
- Check intervention budgets, cascade samples, outage probabilities and route
  lengths before use. Preserve labeled nodes in plots, close influence figures
  and retain each MIOBI snapshot at its original budget.
- Reject nonfinite eigenpairs and invalid solve residuals. If a low-rank
  update fails, rescore candidates directly and record the fallback.
  Evaluation handles measure timeouts consistently across Python versions.
- Unweighted vertex betweenness counts parallel links as one neighbor.
  Average edge betweenness divides the total by the number of physical links
  even when older NetworkX versions group them by endpoint.
- Reject invalid MIOBI cache entries and impossible random additions.
  NetMelt skips paper comparisons for mismatched graph sizes and reports
  undefined correlations when deletion trials have no variation.
- Legacy attack and defense plots include the initial state. The defense study
  and the standalone defense example now budget one edit per step.
  Experiment plots use Windows-compatible filenames and release their figures.

### Parallel experiments

- Use `n_jobs` for CPU candidate scoring, scenarios and trials, repeated
  simulations and alternative-path pairs. Joblib is installed with TIGER.
  Serial execution remains the default. Workers preserve seed and result
  order, and nested TIGER calls run serially.
- Timeline evaluations keep working when a reused worker's original
  directory has been removed. They no longer resolve unused plot paths.
- CPU workers limit native numerical libraries to one thread, including
  the scalability, road, Oregon and MIOBI studies. Standalone measures
  retain the caller's thread settings.
- Repeated simulations group runs by worker and skip discarded history.
  Plain CPU SIS and SIR reuse contact arrays. Use `prepare_graph` for a
  fixed graph across parameter sweeps and `n_jobs='auto'` for an optional
  model-aware worker budget. CPU cascades can reuse intact betweenness on
  the prepared graph. Workers receive one batch each, with the original
  first realization preserved. Sparse adjacency is built on access.
- Automatic GPU selection now distinguishes exact and sampled vertex
  betweenness and uses updated thresholds for clustering and full spectra.
  Explicit backend requests and threshold overrides are unchanged.
- Benchmark scripts validate every repetition and suppress speedups for
  invalid comparisons. The report plotter also filters archived rows with
  missing or nonfinite scores.

### Measures and reproduction

- Sample distinct endpoint pairs for alternative-path betweenness with `q`.
  The default still scores all pairs. Score an edge, a vertex or all vertices.
- Document how the MIOBI edge planner differs from the historical experiment
  and report the unresolved Oregon-I node-removal discrepancy.
- Evaluate and optimize structural scores for specified pairs, local importance,
  cuts, communities and failure-tolerant routes. The new reference scores keep
  the original population fixed. Existing retention scores keep their denominators.
- Combine low Laplacian modes with residual probes for the Kirchhoff index.
  NetGel now retains only the best candidate additions during ranking.
- Organize paper checks by method under [tests/reproduction](tests/reproduction/).
  Measure approximation error, ranking and decision quality with the
  [quality study](tests/performance/quality.py).

### Packaging and reliability

- Order missing links by node order and line-graph attacks by edge order
  so seeded trials agree across workers with string labels. Exact draws
  and tied selections can change from versions that used set iteration.
- Handle slow eigenvector convergence for edge additions on simple
  undirected CPU graphs, including disconnected components. Validate
  pair-service inputs even when no pairs exist.

- Tests, benchmarks and experiments now share the [tests directory](tests/README.md). Use `python -m pytest tests/reproduction` for offline paper checks. The installed 0.8 experiment commands remain available.

- NetGel counts only unavailable links between surviving sites when ranking additions.
- Installed copies avoid unrelated Python packages named `datasets`. Interrupted transfers can be retried without reading incomplete data.
- Package descriptions link to the matching GitHub tag. Wheels exclude the repository's top-level tests package.

### Numerical and input validation

- Spectral scaling and the generalized robustness index return `None` on disconnected and bipartite graphs. Evaluating all measures after total site loss reports undefined connectivity without losing other results.
- Betweenness approximation counts must be positive integers. Sample at least two sources for vertex betweenness, including IB and RB node rankings. Counts covering the whole graph still use the exact calculation.
- Invalid probabilities, fractional run lengths, ambiguous competitive priorities, invalid new influence links and unknown zero-budget attacks now fail at validation.
- Protect built-in evaluator scores from custom reducers. Pass the seed and backend once at the top level.
- Added a worked comparison of sampled and exact scores. Documentation checks now compare tutorial text, downloads and source files.

### User workflows

- Fixed local load transfers after link edits and outages, including between overload rounds.
- Made finite iterator inputs reusable across trials and candidate plans. Delivery metrics can share one trip table. Callbacks preserve node identities and isolate mutable graph attributes.
- Preserved saved plans, traces and recovery snapshots when users reuse input containers. Added support for partial functions and score floors on named callbacks.
- Enabled PDF animation frames on Windows and closed figures created by the simulation.
- Made guide examples self-contained and added checks for missing imports, copied examples, saved plots and empirical scenarios.

### Experiments and numerical accuracy

- Replaying a plan preserves the selection's connectivity rule, observation scope and backend unless overridden.
- Added `resistance_decrease` to score signed changes on large connected unit graphs without computing a full spectrum.

- Local load sharing normalizes scalar spare margins to Python floats. Strict overload comparisons remain the default. Use `overload_tolerance` to allow a relative margin near capacity.
- Added costed portfolios, beam search, scenario floors, shared and spatial failures, observed repairs, transmission blocks, monitoring and trajectory reducers.
- Added weighted distance and conductance outcomes, capacity sharing, alternative routes, bounded cut indices, low-mode candidates and resistance probes.
- Replaced the 3,000-node EdgeRewire ceiling with a sparse, ordered search. CLM retention now uses degraded route efficiencies and reports detected cycles.

- Added `evaluate` for fixed plans, original-pair service, weighted cases and timed epidemic, influence and cascade interventions, and `optimize` for ranked, greedy and bounded joint search. All three rewiring rules use atomic decisions.
- Added full-precision measure evaluation, directly verified first-order and MIOBI-style shortlists, signed low-rank resistance and tree updates, and verified degree-preserving EdgeRewire.
- Explicit spectral ranks now select the requested modes on small graphs even when a dense solver computes the full spectrum.
- Advance defenses now precede ranking and responsive edge defenses use the surviving graph. Ordinary additions cannot restore failed assets.
- Corrected random-neighbor sampling, equal-degree endpoint selection and random sampling of mixed labels. These corrections can change seeded results. Existing policy entry points remain available.
- Added offline interaction, objective and graph regressions, 13 runnable examples and a generated selection comparison.

### Added

- Added the paper-defined NetMelt K-EDGEDELETION attack and NetGel K-EDGEADDITION topology intervention, including directed left/right eigenvector scoring and an undirected symmetric-edge extension.
- Added independent dense-reference tests, exhaustive NetGel ranking checks, and a fingerprint-gated reproduction runner for the paper's approximation-quality experiment.

### Documentation

- Distinguished NetMelt and NetGel from the paper's line-graph and centrality comparison baselines, and documented the score approximation, graph assumptions, and Oregon dataset provenance gap.

## 0.8.0 - GPU acceleration

### Added

- Added optional nx-cuGraph dispatch for centrality attacks, defenses, and Motter--Lai load recomputation.
- Added parity-preserving CuPy execution for synchronous SIS/SIR, independent cascade, linear threshold, and competitive cascade models.
- Added a 270-case non-spectral GPU benchmark with exact selection/state gates and workload-specific crossover reporting.
- Added exact GPU implementations for diameter, average distance, average inverse distance, average clustering coefficient, and largest-connected-component size.
- Extended the robustness benchmark to cover every GPU-capable measure and to distinguish sampled betweenness from exact runs.
- Added CUDA 12 and CUDA 13 installation extras plus the ``tiger-gpu-status`` hardware and runtime diagnostic.

### Fixed

- Corrected nx-cuGraph approximate edge-betweenness scaling and stabilized centrality tie ordering across CPU and GPU backends.

### Changed

- Synchronous stochastic simulations now use a backend-independent counter-based random stream. Equal seeds reproduce exactly across CPU and GPU, but seeded trajectories can differ from releases that used Python's iteration-dependent random draws.
- Automatic GPU selection uses measured, operation-specific crossover defaults and stays on CPU when the measured advantage is marginal. Full-state epidemic and influence simulations remain CPU in automatic mode; explicit GPU selection remains available.
- Largest-connected-component measurement remains on CPU in automatic mode because its GPU end-to-end path was slower through 20,000 nodes; explicit GPU selection remains available.

## 0.7.0 - Information diffusion and influence

### Added

- Added independent-cascade and linear-threshold simulations with synchronous frontiers, directed-edge support, and scalar or attributed influence parameters.
- Added an asynchronous voter model with complete caller-supplied initial states.
- Added competitive message cascades with message-specific probabilities and explicit random or priority tie resolution.
- Added per-step state, count, frontier, and changed-node histories; normalized plots; reproducible resets; and fixed-length repeated-run trajectories.
- Added analytical and visualization tests plus a customer guide with four reproducible model figures, downloadable observations, parameters, and primary references.

## 0.6.0 - Capacity-aware local allocation

### Added

- Local cascades accept `allocation='greedy'`, `'proportional'`, or `'max_flow'`, alongside the existing default `'degree'` policy. All policies transfer full displaced workloads; greedy and maximum-flow allocations distribute overflow equally.
- Added complete `initial_load` and `capacities` mappings and an exact `initial_failures` set for local cascades. Supplied capacities are used directly and all inputs are copied for repeatable resets.
- Added `lost_load` for work with no functioning recipient, retaining `shed_load` as a compatible attribute/history alias, and `last_transfers` for inspecting individual handoffs.
- Added analytical and randomized conservation/max-flow tests, a runnable allocation study, and six tutorial figures with transfer data.

### Fixed

- Empty graphs now have a zero-by-zero sparse adjacency matrix rather than failing during simulation construction.

## 0.5.0 - Local load-sharing cascades

### Added

- Added `model='local_load_sharing'`, implementing degree-weighted local redistribution with `beta=0` for equal sharing and larger values favoring higher-degree neighbors.
- Local cascade states now report load that cannot reach a functioning neighbor as `shed_load`.
- Added analytical regressions for initialization, equal and preferential allocation, synchronous updates, stranded load, and parameter validation.

## 0.4.0 - Crucitti model and modern Python

### Added

- Added the Crucitti-Latora-Marchiori weighted efficiency-dynamics model as `model='crucitti'`.
- Added analytical tests for congestion, recovery, weighted route selection, network efficiency, model validation, and caller-graph preservation.
- Added core compatibility testing and package classifiers for Python 3.12, 3.13, and 3.14.

### Changed

- The visualization dependency stack now uses the current ForceAtlas2 package and is tested on Python 3.14 without legacy NumPy or Cython installation pins.
- Replaced the obsolete `stopit`/`pkg_resources` runtime path with a standard-library timeout wrapper compatible with modern Python.
- Crucitti simulations report average network efficiency and expose overloaded nodes and per-edge efficiencies in each recorded state.

## 0.3.0 - Correctness remediation

### Corrected

- Defense simulations now remove unprotected attacked nodes, apply edge attacks as edge removals, honor `k_d`, and apply complete rewiring operations to the simulation copy.
- Cascading simulations now default to a documented Motter-Lai overload model. The corrected historical redistribution rule is available as `legacy_redistribution`.
- SIS and SIR initialization now honors the requested seed, validates probabilities and model names, and exposes an initial state followed by synchronous transitions.
- NetShield preserves arbitrary node labels and attack/defense budgets are validated.
- Edge additions and rewiring terminate on impossible inputs and return valid simple-graph changes.
- Vertex betweenness, natural connectivity, spanning-tree count, and effective resistance now follow their standard definitions across the 100-node numerical threshold.
- Graph options are valid JSON, Karate loads offline, HepTh dataset metadata is no longer swapped, and directed-source conversion is explicit.

### Packaging and tests

- Removed setup-time nested `pip install` calls and declared core, test, and visualization dependencies.
- Core imports no longer require ForceAtlas2 or Datashader.
- Added deterministic regression coverage for audited algorithms, simulations, measures, graphs, random seeds, edge cases, and visualization artifacts.
- Updated CI to exercise the supported Python matrix and the optional visualization stack separately.

### Compatibility

- Simulation histories now contain `steps + 1` values: the initial state at index 0 and one state after each requested transition.
- `largest_connected_component` is explicitly a node count and returns 0 for an empty graph.
- Unknown methods, measures, graph names, invalid probabilities, and impossible budgets raise `ValueError` instead of printing and returning an ambiguous empty result.
