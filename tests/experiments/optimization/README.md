# Spectral design and resilience pilot

Run from the TIGER checkout with the test dependencies. Choose a fresh output
folder. The full pilot scored 5,359,430 candidate edits with one numerical
thread per worker. Reduce `--jobs` on smaller machines. The graph-order audit
can run independently. The other steps reuse the saved designs.

```sh
python -m tests.experiments.optimization.graph_order output/tiger-spectral-run
python -m tests.experiments.optimization.spectral output/tiger-spectral-run --jobs 8
python -m tests.experiments.optimization.resilience output/tiger-spectral-run --jobs 8
python -m tests.experiments.optimization.sensitivity output/tiger-spectral-run --jobs 8
python -m tests.experiments.optimization.summary output/tiger-spectral-run
python -m pytest tests/accuracy/test_graph_order.py tests/accuracy/test_objectives.py tests/experiments/optimization/test_spectral_pilot.py
```

## Graph order

`graph-order.csv` covers every vertex deletion on all 994 connected
unlabeled simple graphs with 3–7 vertices in the NetworkX atlas. Each row
is a graph and vertex, so larger graphs contribute more rows. The four
states are intact, deleted, isolated and largest surviving component.
Use the observed order n in natural connectivity, total resistance divided
by n(n−1)/2 for a pair average, and log(tree count)/n for a per-vertex
quantity. An isolated vertex adds a zero adjacency eigenvalue to the
deletion spectrum. The full isolated graph has zero algebraic connectivity,
zero trees and infinite resistance. The largest-component scores concern a
different set of vertices. A singleton has no pair average. A disconnected
graph has no finite log tree count. These fields are blank where undefined.

Use the full surviving graph and report fragmentation when the question
concerns the whole network. For comparisons at different orders, show both
total and mean resistance on connected graphs. Use the original population
to report the impact of lost service. No change to TIGER's public measure
definitions is needed for these comparisons.

## Designs and comparisons

Each of four generators contributes five connected, simple, unweighted
50-vertex graphs. ER uses 100 edges, BA attaches two edges per new vertex,
WS starts with degree four and rewires with probability 0.15, and the block
model has two equal groups with link probabilities 0.15 within and 0.016
between groups. Reject disconnected draws, retain all 50 sites, and save the
actual seeds and edge lists. The first seed is 12000, 13000, 14000 or 15000
plus 100 times the replicate index. The saved inputs allow checks across
NetworkX versions.

Each design uses TIGER's direct greedy optimizer with every available
candidate reconsidered after each edit. Minimize total effective resistance
and maximize each other objective. These directions define the experiment.
An increase in spectral radius can be undesirable in a spreading process.
Require connectivity and spend the exact budget, even if the next change
does not improve the objective. One swap replaces two edges and preserves
every degree. One addition builds one edge. Compare within each edit type.
Independent uniform controls shuffle the current pool and take the first
connected move. Five random sequences per graph are averaged before
comparing methods. The 1-, 3- and 5-edit observations are prefixes of the
same search. Greedy selection does not certify a globally optimal set.

- `designs/` contains the 440 input graphs and edit sequences.
- `scores.csv` contains each original and each saved prefix. The six scores
  are checked by replay and independent dense references, including a matrix
  exponential, a Laplacian cofactor and an inverse with the null mode removed.
- `cross.csv` reports the mean percentage change relative to each original,
  the absolute change in native units, and a comparison with matched random
  edits in percentage points of that change. Negative resistance changes
  are improvements. Better and worse counts use the assigned directions
  with a relative tolerance of 1e-9. The median direct ratio divides the
  signed gain by the gain from greedy optimization of the evaluated measure
  on that graph. Omit negligible or nonpositive denominators and report the
  number of comparable graphs. Ratios above one are possible.
- `function.csv` reports mean paired differences in percentage points for
  the original and random comparators. The level is the edited design's
  mean score on a 0–100 scale. Efficiency uses inverse hop distances.
- For both tables, the experimental unit is the starting graph. The low
  and high columns give descriptive 95% percentile intervals from 10,000
  paired resamples of graphs within each family, with seed 629. The four
  family columns contain family means. These are exploratory intervals
  with five graphs per family and no multiple-comparison correction.

## Matched scenarios

Use `evaluate` on the saved designs. Each design receives 320 runs.
The compressed files under `trials/` retain individual outcomes and
the six recovery observations. The same schedules and process seeds are
reused within each graph, with separate seeds for design and evaluation.

| Output | Scenario and denominator |
|---|---|
| pairs_0 through pairs_5 | 30 random ten-site outages. Repair two sites per interval in sampled order. Count connected pairs among all 1,225 original pairs. |
| recovery_area | Trapezoidal time average of those six observations over five equal intervals. |
| outage_efficiency | Sum reciprocal hop lengths after each outage divided by all original pairs. Lost pairs contribute zero. |
| group_pairs | 30 common shocks. Lose the first ten sites in breadth-first order from a random site on the original graph. |
| edge_pairs | 30 losses of 20% of each design's edges, rounded to the nearest count. Shared random rankings of all possible links include new links. |
| cascade_pairs, operating | Trigger Motter–Lai once at each of the 50 sites with 20% headroom above each design's initial shortest-path loads. Measure connected pairs and surviving sites at round 10. |
| load | The same 30 ten-site outages under local equal sharing. Each site has one unit of load and capacity 1.8. Check conservation and zero pending load at round 50. |
| sir_reached, sir_peak | Three SIR trials per initial site, 30 rounds, transmission 0.12 and recovery 0.30. Report cumulative fraction reached and peak infected fraction. |

## Sensitivity checks

`fixed.csv` starts Motter–Lai on the original graph, applies all five edits
and then triggers each site with no settling time. The no-trigger comparison
isolates changes from load rerouting alone. Keep this stress test separate
from the main capacity model.

`held-out.csv` compares one edit on the same 100 randomly selected feasible
candidates for every objective. Direct service optimization sees 50 training
outages. All methods are scored on 200 separate random ten-site outages.
The random comparator here is the first sampled candidate. `checks.csv`
summarizes both exercises against the original graph in percentage points.
