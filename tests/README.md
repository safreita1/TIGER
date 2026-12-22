# TIGER tests and experiments

With TIGER 0.9.0 or later, `python -m graph_tiger.tests` runs the tests
marked `@pytest.mark.quick`. Use `python -m graph_tiger.tests --full` to run
all package tests. Add `-v` to see each result. Both commands run offline.

The package includes pytest and uses this directory as its test suite.
Only `tests/documentation/` needs the checkout. Add new cases to the
appropriate `test_*.py` file and use relative imports for test helpers so
they work both here and in the installed package.

## Choose a check

From the directory containing `setup.py`, install the test dependencies
and run the suite.

```sh
python -m pip install -e ".[test]"
python -m pytest tests
```

Use `python -m pytest tests -rs` to see why a test was skipped. For the
optional plotting tests, run `python -m pip install -e ".[test,visualization]"`.
On Linux and macOS, install FFmpeg for video tests. CUDA checks require a
compatible GPU and backend.

| From the repository root | What runs |
|---|---|
| `python -m pytest tests/unit` | Measures, attacks, defenses, process rules and optimizers |
| `python -m pytest tests/integration` | Timelines, combined policies, simulations and optional plotting |
| `python -m pytest tests/regression` | Previously fixed bugs, package behavior and dataset loading |
| `python -m pytest tests/accuracy` | Independent numerical references and stored dataset values |
| `python -m pytest tests/performance` | Search evaluation counts and timing record consistency |
| `python -m pytest tests/gpu` | Backend selection and CPU/GPU agreement |
| `python -m pytest tests/documentation` | File and module references in guides and workflows |
| `python -m pytest tests/experiments` | Offline scenario and policy combinations |
| `python -m pytest tests/reproduction` | Offline checks for spectral interventions, cascades, epidemics and influence |

Pytest collects `test_*.py` files. Launch larger studies explicitly with
`python -m`. For example, run `python -m tests.reproduction.miobi.run --help`
to see the paper runner's arguments. The full study requires external data.
See [MIOBI](reproduction/miobi/README.md) and the
[reproduction guide](../docs/source/reproducibility.rst) for inputs and limitations.

| Independent comparison | Command |
|---|---|
| NetShield greedy set values on the graph atlas | `python -m tests.reproduction.netshield.run` |
| NetMelt deletion correlations with two edge conventions | `python -m tests.reproduction.netmelt_netgel.oregon_correlations "MIOBI Codes.zip" correlations.csv` |
| NetGel additions against all missing edges and random controls | `python -m tests.reproduction.netmelt_netgel.additions "MIOBI Codes.zip" additions.csv` |
| EdgeRewire feasibility, independent eigenvalues and screening | `python -m pytest tests/reproduction/edgerewire` |
| Geodesic load redistribution and soft degradation | `python -m pytest tests/reproduction/motter_lai tests/reproduction/crucitti` |
| Epidemic and influence transitions and expectations | `python -m pytest tests/reproduction/epidemic tests/reproduction/influence` |
| CPU simulation scaling and seeded curve checks | `python -m tests.performance.simulation_scaling times.csv --prepared --jobs 1 4 8 16 --cases SIR SIR-1000` |
| Longer runs on larger prepared graphs across all simulation families | `python -m tests.performance.simulation_scaling large.csv --large --prepared --jobs 1 4 8 16` |
| Error, ranking, regret, elapsed time and Python allocation peaks | `python -m tests.performance.quality quality.csv` |

The two archive commands use the [MIOBI dependencies](reproduction/miobi/requirements.txt).
The other commands in the table run offline with the test extra. The quality
study uses the best of 32 candidate additions as its reference in each graph.
It reports the regret of the top prediction and the regret after rescoring
the top five. Elapsed time and allocation peaks depend on the environment.

The [experiment scripts](experiments/) cover attacks, defenses, robustness,
optimization, simulations, scenarios and scalability. The approximation and
scalability sweeps also use `tqdm` and `joblib`. Shared graphs and expected
dataset values live in [fixtures](fixtures/).

Use `python -m pytest tests/integration/test_parallel.py` to compare CPU
worker counts. The checks compare seeded plans, trial records, simulation
resets and path credits, including nested calls. They also check the
loaded BLAS and OpenMP limits inside workers and the caller's settings
afterwards. See [CPU workers and SciPy threads](../docs/source/parallelism.rst#cpu-workers-and-scipy-threads).

## Coverage and interpretation

The CPU and visualization job requires 93% statement and 90% branch coverage.
The optional CUDA job requires working CuPy, nx-cugraph and FFmpeg, with 95%
statement and 90% branch coverage across the complete suite. To check locally,
run `python -m pytest tests --cov=graph_tiger --cov-branch --cov-report=json:coverage.json`
then `python tests/regression/check_coverage.py coverage.json`. Add `--cuda`
to the second command on the full hardware runner. A passing coverage check
measures execution. The independent comparisons below test the results.

The scientific and full-suite jobs collect `tests/accuracy` automatically.
`test_sampling_laws.py` checks joint outage and influence distributions
using fixed seeds and binomial tolerances. `test_protection.py` enumerates
surviving paths and replays interventions. `test_processes.py` checks
load transfers at each step. `test_spectral_estimates.py` compares spectral
bounds and probe formulas with dense references. A correct estimator can
still rank candidates poorly at low budgets.

Two extended CPU checks run on each pull request using Python 3.12 and
`tests/constraints.txt`. Run them explicitly from the repository root.

```sh
python -m pytest tests/accuracy/directed_matrix.py -q
python -c "from tests.accuracy.test_graph_support import write_audit; write_audit('graph-support.csv')"
```

The first command runs seven tests covering 206,752 comparisons and
consistency checks. They include directional rankings, policy ordering,
bounded searches, nine process models and serial versus two-worker replay.
The second command expands the regular graph support test to all 128
subsets of the seven edge roles plus plain and unit-weight controls.
The `graph-support` job saves the 330,720 outcomes as a CSV artifact.
Its `check` column distinguishes support checks, independent answers
and independent answers verified on replay. Add shared calculations to
`matrix_scores` in `accuracy/test_weighted.py` and use `reference_scores`
in `accuracy/test_graph_support.py` for the specific targets and scales
in the matrix.
The `scientific-results` artifact contains the JUnit reports and
`correctness.json`. The latter maps public capabilities to required
passing tests by module and function. When adding a capability, add its name and checks in
`accuracy/test_contracts.py`, then cover it with an independent reference
or a documented invariant. The graph matrix checks operation identities
and rejects duplicate or missing entries.

### Generated experiments

Run these from the repository root. The two arguments select the number
of additional random draws and the seed. Without arguments, both modules
run the smaller pairwise checks.

```sh
python -m tests.accuracy.test_interactions 256 17
python -m tests.accuracy.test_properties 256 17
python -m tests.regression.mutations --extended --report mutations.json
```

Set `TIGER_FAILURE_DIR` to save generated failures. CI uploads the JSON
with the failed job. Use `python -m tests.accuracy.test_properties FILE.json`
to run the reduced and original inputs after a fix. Check the diagnosis
and expected result before copying a regression into
`tests/fixtures/counterexamples/`. Both checkout and wheel tests replay
these files. The reducer preserves the exception type and failing line.
It tries individual removals and makes no global minimality guarantee.

The mutation runner verifies a green baseline, edits an isolated copy
and records the test, replacement and outcome for each change.
An assertion in production, an unexpected exception, a missing test
or a surviving change fails the job.

For numerical changes, run
`python -m pytest tests/accuracy/test_foundations.py tests/accuracy/test_spectral_fallbacks.py tests/reproduction/edgerewire`.
These checks compare 15 measures on every nonempty graph in the NetworkX
atlas with independent formulas, inject solver failures and test both
rewiring filters against all feasible swaps on connected six-node graphs.
For worker changes, run
`python -m pytest tests/integration/test_parallel.py tests/integration/test_simulation_batches.py`.
These checks include a worker failure followed by a seeded retry.

The core CI matrix covers Linux on Python 3.8 through 3.14 and Windows on
Python 3.12. To repeat the older dependency check in a fresh Python 3.8
environment, install with
`python -m pip install -e ".[test]" -c tests/constraints-legacy.txt`.
Run the same core subset as CI with
`python -m pytest tests --ignore=tests/integration/test_visualizations.py --ignore=tests/accuracy --ignore=tests/experiments --ignore=tests/performance`.

## Reference measurements

Use Python 3.12 with one BLAS thread for reference measurements. The regular test matrix covers Python 3.8–3.14. Commands below use a POSIX shell. In PowerShell, set the same environment variables with `$env:NAME = '1'`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m pip install '.[test]' -c tests/constraints.txt
python -m pytest -q tests/accuracy tests/experiments tests/performance
python -m tests.experiments.simulations.process_cohort > process-cohort.json
python -m tests.performance.search_cost search-cost.csv
python -m tests.experiments.scalability.probe_study grid 2000 grid-quality.json
```

Use fresh file names for new measurements. Run with assertions enabled. Never overwrite a reviewed reference to make a comparison pass.

## What the checks establish

| Check | Independent basis and failure condition |
|---|---|
| `test_selection.py` | Run the three ranking and region counterexamples plus a slowly converging path on every supported Python version. |
| `test_atlas.py` | Enumerate induced subgraphs, compare full spectral rankings and check all core measures on connected nonbipartite graphs through six vertices. |
| `test_processes.py` | Check legacy load transfers against a matrix calculation, count distributions against finite-state probabilities and interventions against exact arrival times. |
| `test_quality.py` | Check 16-mode estimates and 128-probe screens on three fixed pools. The relative error is summed absolute gain error divided by summed absolute reference gain. The thresholds apply only to those fixtures. |
| `test_objectives.py` | Small direct references for each registered objective in both directions over six edit families. |
| `test_interactions_matrix.py` | Every policy pair on two small graphs in both execution orders. Checks legal topology, surviving endpoints and expected domain errors. |
| `test_pairwise.py` | Covers the pairs in the declared factor grid. Also tests costed traffic and attempted versus successful removals. |
| `test_foundations.py`, `test_numerics.py` | Path and ring arithmetic, temporal contacts, dense and sparse boundaries, rebuilt Laplacians, signed edits and verified shortlist results. |
| `test_datasets.py` | Check full Gnutella counts and replay outages on all components. Use `largest_component=True` for historical input hashes, triangle counts, spectral anchors, top-five plans and inverse edits. |
| `test_independent_usage.py` | Full adjacency and Laplacian spectra, enumeration, capacitated tree cuts, scheduled interventions and a known failure probability. |
| `expert_review.py` | Run `python -m tests.experiments.scenarios.expert_review` for 264 objective and replay checks, 1,296 serial and parallel policy comparisons on string and mixed labels, and 11,664 policy and timing combinations. The checks distinguish infeasible graph states from unexpected errors. |
| `measure_matrix.py` | Run `python -m tests.experiments.scenarios.measure_matrix 4` for all policy pairs in ten timeline settings. Repeat with `4 native` for direct attack, defense and cascade curves. The number sets the worker count. The study compares all 17 ordinary scores and the supported normalized scores against the observed graphs, with and without seven mapped edge roles. It reports disconnected-policy and node-only restrictions separately. |
| `process_cohort.py` | Compare the competitive cascade with the observed Zachary club split using only the two leaders as seeds. Score the other 32 members against the NetworkX club labels with both priority orders. Use the majority count as a baseline. The regression checks the propagation rule independently of empirical fit. Also run 1,200 paired local overload cases and two groups of 1,000 SIS runs. Differences in termination or prevalence require checking the workload, scalar types, tolerance, graph and seeds. |
| `search_cost.py` | Five graph seeds, 80 candidates per graph. Two warmups and seven timed calls followed by a separate traced-allocation call. Direct and signed winners must agree with rebuilt dense spectra. Compare median times only on like hardware. Traced bytes omit some native and device allocations. |
| `probe_study.py` | Solve each of 200 candidate right-hand sides and check its residual. Compare shortlist winners against all exact gains. Regret is the fraction of the best gain missed by the five finalists. Each output is one graph and one stream. |

Time changes above 20% warrant another controlled measurement. Shared-runner wall time alone does not decide correctness. For the 19-graph probe study run the grid command above and these 18 further cases. The largest sparse factorizations can take minutes and several gigabytes. Time each run separately when drawing performance conclusions.

```bash
for model in grid blocks ws regular er ba
do
    for size in 3000 10000 30000
    do
        python -m tests.experiments.scalability.probe_study "$model" "$size" "$model-$size.json"
    done
done
```

On a trusted CUDA runner, install the appropriate GPU extra and run `python -m tests.gpu.device_parity parity.csv`. This compares unrounded CPU and GPU results on 108 matched inputs. Interpretation of truncation error requires a separate direct reference or bound.

To check a saved companion scaling result, run `python -m tests.experiments.scalability.check_spectra case.npz check.json` with SciPy 1.14 or later. This rebuilds a sparse Laplacian from the saved integer edges and solves all 200 zero-sum systems. Compare graph and candidate hashes before comparing runs. NetworkX 3.6.1 and 3.7 produced different two-community fixtures from the same generator arguments in this study.

## Optional research inputs

Set `TIGER_RESEARCH_DIR` to an input directory outside the checkout. The Oregon and airline experiments use the original `MIOBI Codes.zip`, uncompressed SNAP `p2p-Gnutella{06,08,09}.txt` files under `snap/` and KONECT `download.tsv.opsahl-{openflights,usairport}.tar.bz2` files under `konect/`. The MIOBI table runner also needs SNAP days 04, 05, 06, 08 and 09 as `.txt.gz`. See the [MIOBI protocol](reproduction/miobi/README.md) for the baseline and sensitivity commands.

The Seattle comparison requires three external files under `Resources/`. Provide one file ending in each of `seattle-arterial-road.csv`, `seattle-flood-junctions.json` and `road_selection_example.py`. The last file supplies the reference arrays `RETAINED` and `LARGEST_COMPONENT_SIZES` as Python literals. The runner reads these values without executing the file. The offline tests run without these research inputs.

```bash
root="$TIGER_RESEARCH_DIR"
out="$(mktemp -d)"
for graph in O-A O-B O-C O-D O-E O-F O-G O-H O-I P-A P-B P-C Airport Flight
do
    python -m tests.reproduction.edgerewire.verified_campaign "$graph" "$root/MIOBI Codes.zip" "$root/snap" "$root/konect" "$out/$graph.csv"
    python -m tests.reproduction.edgerewire.replay_campaign "$graph" "$root/MIOBI Codes.zip" "$root/snap" "$root/konect" "$out"
done
python -m tests.reproduction.netmelt_netgel.oregon_correlations "$root/MIOBI Codes.zip" "$out/correlations.csv"
python -m tests.experiments.scenarios.road_service "$root/Resources" "$out/roads.csv"
```

`verified_campaign` fixes graph identity, counts complete swaps and verifies independent checkpoints. `replay_campaign` rebuilds the inputs with a separate loader, applies every recorded edit, checks the degree sequence and connectivity and solves again with a different shift and starting vector. It imports no TIGER code. A full trace has 201 rows including the baseline. The optional `--start` and `--end` flags partition independent solves while replaying prefixes. Regenerate the site figure from the reviewed table with `python -m tests.reproduction.edgerewire.campaign_report`. The `--folder` option replaces the aggregate table from raw traces and is for deliberate reference updates only.

## Continuous integration

A pull request runs the [core matrix](../.github/workflows/ci.yml) and the
[scientific and documentation checks](../.github/workflows/scientific.yml).
The suites overlap. Count distinct cases within a job before comparing runs.

The profile tests load twelve labeled networks with different attribute names.
They compare all registered measures with and without the mapping after a
GraphML round trip, run ten timelines per graph and reject malformed fields.
One profile also runs the full set of planning, policy and worker comparisons.
Run the following commands from the checkout root.

```sh
python -m pytest tests/experiments/scenarios/test_profiles.py
python -m tests.experiments.scenarios.profiles
```

The second command repeats the extended checks for all twelve profiles. The
nightly job runs it alongside the existing `expert_review` study. Across the
profiles it checks 3,888 weighted attack–defense pairs and compares complete
curves for 180 configurations on ordinary and prepared inputs with one and
two workers. The profiles simulate uses of the library. They do not measure
human understanding or set a performance target.

### Input combinations and mutation tests

Pull requests run `tests/integration/test_decision_equivalence.py` and
`tests/integration/test_decision_precision.py` with the core suite
and `tests/accuracy/test_interactions.py` with the scientific suite. The latter
checks policy edits under relabeling, enumerates delayed plans, and compares
threshold histories with an integer calculation. To vary the nightly inputs,
change the second argument, which is the random seed.

```bash
python -m tests.accuracy.test_interactions 256 17
python -m tests.regression.mutations
```

The first command covers every four-way interaction in the threshold matrix
and adds 256 random draws. A failed comparison reports a smaller graph, its
settings and the seed. The second runs on pull requests and weekly in an
isolated copy. Each deliberate defect must match one source location and
trigger an assertion in its designated test. The job fails if the test passes,
raises another exception or cannot run. When refactoring, update `CHANGES`
and confirm that the original test still detects the fault.

### Browser and guide checks

When reviewing a page or section, read the opening without its example.
It should explain the concept, why it matters and how it works. Introduce
the example once that intuition is clear. State what the example illustrates,
explain its assumptions and connect the result back to the concept. Apply
the same order to tutorials and case studies.

Playwright is only needed for browser checks. In a Python 3.11 environment
with the test setup above, build the guide and run the same commands as PR CI.

```sh
python -m pip install -r docs/requirements.txt playwright==1.66.0
python -m playwright install --only-shell chromium
python -m sphinx -E -a -W --keep-going -b html docs/source docs/_build/html
python docs/check_build.py docs/_build/html
python -m tests.documentation.browser docs/_build/html
python docs/check_examples.py docs/_build/html
```

The browser checks search ranking, deep links, filters, page and table widths,
column labels, copy buttons, copied text and tutorial downloads. It uses a
temporary local server and intercepts clipboard writes. The five default widths
include both sides of the sidebar breakpoint. Add `--full` to test fourteen
widths from 320 to 1920 pixels. Add `--full` to the example command for the longer KY-2
studies and visualization examples after installing `.[visualization]`
and FFmpeg. Nightly and manually dispatched documentation runs do both.

### Trusted runners

The CUDA job runs on `master` with a trusted Linux `gpu` runner. Select
`gpu` on a manual dispatch for a pre-release check, or set the repository
variable `TIGER_GPU_ENABLED` to `true` for nightly runs. It checks the full
suite and device parity, then runs the examples with `--full --gpu`.
The separate `research` job requires private inputs and its own runner.
Run it manually on `master` or enable the Sunday schedule with
`TIGER_RESEARCH_ENABLED=true`. Neither self-hosted job runs PR code.
A skipped job supplies no hardware or external reproduction evidence.
