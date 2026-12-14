# Reproducing MIOBI

These experiments compare a Python port of the MIOBI MATLAB release with Chan, Akoglu and Tong's [Make It or Break It, SDM 2014](https://www.andrew.cmu.edu/user/lakoglu/pubs/14-sdm-miobi.pdf). The experiment uses static historical graphs. Outputs contain aggregate measurements.

## Reading the results

Run the commands below to generate `output/pdf/miobi-reproduction.pdf` and the data files under `results/miobi/`.

| File | Contents |
| --- | --- |
| `comparison.csv` | All 378 cells from Tables 2-4 with paper and measured percentages, signed and absolute gaps, match flags and trial counts |
| `summary.csv` | Counts, mean absolute gap and largest absolute gap by method and task |
| `datasets.csv` | Table 1 sizes, connected components, initial scores, input and adjacency hashes |
| `miobi.csv`, `baselines.csv` | Individual results, including intermediate budgets and all ten random trials |
| `figure1.png`, `figure1.csv` | Change in robustness against budget on Oregon-G and Gnutella-D |
| `figure2.png`, `timing.csv` | Selection times on Oregon A-I, with all five budgets per method |
| `netgel_check.csv`, `cutoff.csv`, `oregon_i_check.csv` | Separate checks on budget interpretation, eigenvalue ties and the largest discrepancy |
| `*.json` | Phase configuration, versions, source digests and scheduled jobs |

The percentage change is positive for a decrease under deletion or an increase under addition. Gaps are measured minus published values in percentage points. A match means equality after rounding the measured percentage to two decimal places. Random rows are means of ten runs. Standard deviations use the sample convention and are blank for single runs.

### Observed results

The original run below and a fresh run with new caches give slightly different
counts. Across Tables 2–4 the fresh run matched 68 of 84 MIOBI cells to two
decimals and 76 within 0.10 percentage points. The corresponding counts for
the 294 baseline cells were 158 and 186. Both variants again matched all 14
addition cells. The largest MIOBI discrepancy was Oregon-I RC@50 node removal
at 94.9194% versus 92.08%. Seeds alone do not fix eigenbasis or cutoff ties.
The figures below describe the original run.

- Of 84 MIOBI values, 67 match at two decimals and 80 lie within 0.10 percentage points. Both variants match all 14 edge-addition columns. Of the 294 comparator values, 157 match and 185 lie within 0.10 points.
- RC@50 exceeds the strongest rerun comparator in 36 of 42 graph/task combinations, ties in 5 and trails PageRank on Oregon-A node deletion. Edge betweenness and the three line graph rows differ substantially from the paper.
- On Oregon-I, RC@50 node deletion produced 94.8028% versus 92.08%. A second implementation with another starting vector and Krylov subspace size agreed with the rerun. The discrepancy remains unresolved.
- On Oregon-A after node deletion, the 25th largest absolute eigenvalue is tied across positive and negative values. Ten of 18 tied terms fit. The signs affect the sum of exponentials, as shown in `cutoff.csv`. This explains a possible source of variability without establishing which solver output the authors obtained.
- At equal budgets NetGel and MIOBI-Naive tie in all 14 Table 4 columns. When given only `ceil(k/2)` distinct edges, NetGel instead matches the 14 printed NetGel values. Counting both orientations of a symmetric matrix could produce this pattern. The baseline source was unavailable, so the cause is uncertain.

## Run from the project root

The reference run used Python 3.12.14 on Windows. Use a dedicated Python environment and obtain the original `MIOBI Codes.zip` archive separately. The runner reads the Oregon matrices directly from the archive without executing the MATLAB scripts.

Run the following commands in PowerShell from the folder containing
`setup.py`. Keep the archive in `~/Downloads/MIOBI Codes.zip` or pass
`--archive PATH` to each run and to the checks. The worker counts below
describe the reference workstation. Start with `--workers 1` on a smaller
machine and check memory use before increasing it. Run one phase at a
time. The checks use the saved results, and the report reads those same
files.

```powershell
python -m pip install -r tests/reproduction/miobi/requirements.txt
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m tests.reproduction.miobi.run miobi --workers 36
python -m tests.reproduction.miobi.run baselines --workers 40
python -m tests.reproduction.miobi.run timing --workers 18
python -m tests.reproduction.miobi.checks
python -m tests.reproduction.miobi.report
python -m pytest -q tests/reproduction/miobi/test_miobi.py
```

Missing SNAP files download from Stanford to `tmp/miobi/snap`. Once the data files exist, run the report command alone to regenerate the figures, report and comparison. Check the report text after changing protocols or solvers.

Dense nonedge blocks and Laplacian inverses can each require several GB per worker. The supplied run used a workstation with 256 logical CPUs. Each worker limits supported BLAS and OpenMP libraries to one thread. The initial robustness calculation uses the same limit and restores the caller's settings afterwards.

Run phases sequentially when sharing a cache. A fresh `--cache` directory forces fresh measurements. Finished jobs are cached separately under `tmp/miobi/cache`, keyed by dataset hashes, settings, numeric environment and experiment code. Rerunning a phase resumes it. The timing phase also includes the worker count and `threadpoolctl` version in the cache key so it skips old timings from before worker limits were enforced.

## Protocol and limitations

### Inputs and budgets

- Oregon A-I correspond to matrices A0, A1, A2, A8, A3, A4, A5, A6 and A7 in `dt_oregon.mat`. The loader checks the MAT digest before reading it.
- Gnutella A-E correspond to [Stanford SNAP](https://snap.stanford.edu/data/index.html) days 08, 09, 06, 05 and 04 of August 2002, respectively. Compact gaps in node IDs, symmetrize the binary adjacency and keep all components. All 14 graphs match Table 1 sizes. Matching sizes alone cannot prove that every edge was identical in the historical runs.
- `published.csv` holds the paper's reference values and integer budgets in column order. Table 2's caption gives 25%, while the listed counts use 50% for Oregon and 25% for Gnutella. Use the printed integers, including 543 edges for Oregon-A. Tables 3 and 4 use approximately 2.5% and 1% of vertex count.
- Additional Figure 1 budgets were inferred from the axes. Use 1, 5, 10, 15 and 25 percent of the adjacency entry count for Oregon edge deletions, of undirected edge count for Gnutella edge deletions and of node count for additions. Divide these proportions by ten for node deletion. Use nearest-integer rounding with halves up. The figure is a reconstruction, and no original raw curves were supplied.

### MIOBI

- The goal is to reproduce the archive's numerical behavior. Its 25-term statistic is `logsumexp(eigsh(A, k=25, which="LM")) - log(25)`, using the eigenvalues of greatest magnitude. Equation 3.1 in the paper instead averages over the full spectrum. The selection step uses 50 eigenpairs. The solver uses a deterministic starting vector from seed 42 and machine precision. Signs and degeneracies can affect comparisons.
- In all three MATLAB files, the row and column indices of the finite reciprocal gaps are used as a Cartesian product in assignment. This zeros the entire eigenvector correction for these spectra. Eigenvectors stay fixed between solves. Eigenvalues change after every edit. Edge deletion uses a precomputed matrix of score factors for each fixed basis.
- Node deletion masks incident edges, leaving a zero row and column. The eigenvalue perturbation in the release uses the entire row and column of minus ones, including a single diagonal entry. The RC counter advances by twice the current degree. RC@50 refreshes when the counter reaches 50, carrying the remainder. Edge tasks refresh every 50 edits.
- The addition candidate count in the archive is `min(n, max_degree + k)`, while Algorithm 2 describes only the maximum degree. Each budget therefore requires its own run. A componentwise upper bound skips nonedges that cannot improve the current choice. The dense membership mask costs quadratic space, so these timings characterize this port only.

### Comparators and time

The independent Oregon-I check uses a separate eigensolver start and Krylov dimension. Run
`python -m tests.reproduction.miobi.sensitivity "MIOBI Codes.zip" oregon-i.csv`.
Repeat with a different output name and `--counter distinct`, `--counter reset`, or
`--shift incident` to isolate each convention. The four changes range from 94.76% to
94.92% against the printed 92.08%. The discrepancy remains unresolved. The original
protocol and its reference values are unchanged.

To diagnose repeatability for edge deletion, run
`python -m tests.reproduction.miobi.miobi_stability "MIOBI Codes.zip" stability.json`.
Four fresh Oregon-I runs first selected different edges at step 12,958.
All four had zero margin between the two smallest computed scores then.
Allowing ties within 1e-12 still produced four different final graph hashes.
Report an interval and the final graph hash when replicating this row.

The nine Oregon matrices also support a separate spectral-radius perturbation test.
Run `python -m tests.reproduction.netmelt_netgel.oregon_correlations "MIOBI Codes.zip" correlation.csv`.
This compares individual adjacency entries and whole undirected links at all five budgets.

Section 5.1 defines the comparator scores. The port ranks once on the original graph and resolves ties stably in node or upper-triangle column order. It uses common-neighbor counts for embeddedness, an undirected line graph for line centralities, 0.85 damping for PageRank, exact unweighted edge betweenness and grounded Laplacian inverses for effective resistance. Rich-rich and poor-poor use degree products. Rich-poor uses absolute degree differences. NetGel ranks distinct nonedges by the principal eigenvector product. Random runs use NumPy seeds made from 42, graph size, table number and trial index. The paper does not give these seeds or tie rules.

Each Figure 2 timing measures selection through the indicated budget, including the first eigensolve. Deletion timings use prefixes of the same run. Evaluation solves, data loading and a redundant refresh after the final edit are excluded. Times are single observations under parallel workload, with one BLAS thread per process. The horizontal axis counts each undirected edge once. The original plot appears to use two adjacency entries per edge. Local timings cannot establish the original MATLAB timing claims.
