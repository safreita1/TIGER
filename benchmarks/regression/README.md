# TIGER scientific regression

Run from the repository root. Use Python 3.12 with one BLAS thread for reference measurements. The regular test matrix covers Python 3.8–3.14. Commands below use a POSIX shell. In PowerShell, set the same environment variables with `$env:NAME = '1'`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m pip install '.[test]' -c benchmarks/regression/constraints.txt
python -m pytest -q tests benchmarks/regression --ignore=tests/test_visualizations.py
python -m benchmarks.regression.process_cohort > process-cohort.json
python -m benchmarks.regression.search_cost search-cost.csv
python -m benchmarks.regression.probe_study grid 2000 grid-quality.json
```

Use fresh file names for new measurements. Run with assertions enabled. Never overwrite a reviewed reference to make a comparison pass.

## What the checks establish

| Check | Independent basis and failure condition |
|---|---|
| `test_objectives.py` | Small direct references for each registered objective in both directions over six edit families. |
| `test_interactions_matrix.py` | Every policy pair on two small graphs in both execution orders. Checks legal topology, surviving endpoints and expected domain errors. |
| `test_pairwise.py` | Covers the pairs in the declared factor grid. Also tests costed traffic and attempted versus successful removals. |
| `test_foundations.py`, `test_numerics.py` | Path and ring arithmetic, temporal contacts, dense and sparse boundaries, rebuilt Laplacians, signed edits and verified shortlist results. |
| `test_datasets.py` | Stored input hashes, triangle counts and spectral anchors. Checks top-five plans and inverse edits on the bundled largest connected components. |
| `test_independent_usage.py` | Full adjacency and Laplacian spectra, enumeration, capacitated tree cuts, scheduled interventions and a known mixture law. Run the script directly for the larger installed-package study. |
| `expert_review.py` | Run `python -m benchmarks.regression.expert_review` for 264 objective and replay checks and 11,664 policy and timing combinations. The checks distinguish infeasible graph states from unexpected errors. |
| `process_cohort.py` | 1,200 paired local overload cases and two groups of 1,000 SIS runs. Differences in termination or prevalence require checking the workload, scalar types, tolerance, graph and seeds. |
| `search_cost.py` | Five graph seeds, 80 candidates per graph. Two warmups and seven timed calls followed by a separate traced-allocation call. Direct and signed winners must agree with rebuilt dense spectra. Compare median times only on like hardware. Traced bytes omit some native and device allocations. |
| `probe_study.py` | Solve each of 200 candidate right-hand sides and check its residual. Compare shortlist winners against all exact gains. Regret is the fraction of the best gain missed by the five finalists. Each output is one graph and one stream. |

Time changes above 20% warrant another controlled measurement. Shared-runner wall time alone does not decide correctness. For the 19-graph probe study run the grid command above and these 18 further cases. The largest sparse factorizations can take minutes and several gigabytes. Time each run separately when drawing performance conclusions.

```bash
for model in grid blocks ws regular er ba
do
    for size in 3000 10000 30000
    do
        python -m benchmarks.regression.probe_study "$model" "$size" "$model-$size.json"
    done
done
```

On a trusted CUDA runner, install the appropriate GPU extra and run `python -m benchmarks.regression.device_parity parity.csv`. This compares unrounded CPU and GPU results on 108 matched inputs. Interpretation of truncation error requires a separate direct reference or bound.

To check a saved companion scaling result, run `python -m benchmarks.regression.check_spectra case.npz check.json` with SciPy 1.14 or later. This rebuilds a sparse Laplacian from the saved integer edges and solves all 200 zero-sum systems. Compare graph and candidate hashes before comparing runs. NetworkX 3.6.1 and 3.7 produced different two-community fixtures from the same generator arguments in this study.

## Optional research inputs

Set `TIGER_RESEARCH_DIR` to an input directory outside the checkout. The Oregon and airline experiments use the original `MIOBI Codes.zip`, uncompressed SNAP `p2p-Gnutella{06,08,09}.txt` files under `snap/` and KONECT `download.tsv.opsahl-{openflights,usairport}.tar.bz2` files under `konect/`. The MIOBI table runner also needs SNAP days 04, 05, 06, 08 and 09 as `.txt.gz`. See the [MIOBI protocol](../../experiments/robustness/miobi/README.md) for the baseline and sensitivity commands.

The Seattle comparison requires three external files under `Resources/`. Provide one file ending in each of `seattle-arterial-road.csv`, `seattle-flood-junctions.json` and `road_selection_example.py`. The last file supplies the reference arrays `RETAINED` and `LARGEST_COMPONENT_SIZES` as Python literals. The runner reads these values without executing the file. The offline tests run without these research inputs.

```bash
root="$TIGER_RESEARCH_DIR"
out="$(mktemp -d)"
for graph in O-A O-B O-C O-D O-E O-F O-G O-H O-I P-A P-B P-C Airport Flight
do
    python -m benchmarks.regression.verified_campaign "$graph" "$root/MIOBI Codes.zip" "$root/snap" "$root/konect" "$out/$graph.csv"
    python -m benchmarks.regression.replay_campaign "$graph" "$root/MIOBI Codes.zip" "$root/snap" "$root/konect" "$out"
done
python -m benchmarks.regression.oregon_correlations "$root/MIOBI Codes.zip" "$out/correlations.csv"
python -m benchmarks.regression.road_service "$root/Resources" "$out/roads.csv"
```

`verified_campaign` fixes graph identity, counts complete swaps and verifies independent checkpoints. `replay_campaign` rebuilds the inputs with a separate loader, applies every recorded edit, checks the degree sequence and connectivity and solves again with a different shift and starting vector. It imports no TIGER code. A full trace has 201 rows including the baseline. The optional `--start` and `--end` flags partition independent solves while replaying prefixes. Regenerate the site figure from the reviewed table with `python -m benchmarks.regression.campaign_report`. The `--folder` option replaces the aggregate table from raw traces and is for deliberate reference updates only.

## CI

The [scientific workflow](../../.github/workflows/scientific.yml) runs the offline and documentation jobs in GitHub-hosted environments. Nightly jobs record cohorts and timings. The research job runs only from master on a provisioned runner with the `research` label, by explicit dispatch or on Sundays when `TIGER_RESEARCH_ENABLED` is `true`. The CUDA job requires manual dispatch from master and the `gpu` label. Neither self-hosted job runs on a pull request. A missing optional runner yields no hardware or paper evidence.
