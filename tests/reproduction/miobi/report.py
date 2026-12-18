"""Assemble matched endpoints, Figure 1 curves and Figure 2 wall times."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

from .data import GRAPHS, METHODS, TASKS, TARGETS, TIMING
from .run import jobs

NAVY, BLUE, TEAL, ORANGE = '#132D46', '#3467AF', '#007B72', '#B54521'
GRAY, LIGHT = '#496174', '#DAE4EA'
NAMES = {2: 'Edge deletion', 3: 'Node deletion', 4: 'Edge addition'}
SHORT = {'1stEigVecCentrality': 'Eigenvector', 'MIOBI-RC@50': 'RC@50', 'MIOBI-Naive': 'Naive'}
COLORS = ['#939FA9', '#936F99', '#6A8B4E', '#48788B', '#E0A64D', '#755438',
          '#CA81A1', '#755ECB', '#A2AC49', '#DB7127', '#4C4E62', '#B6864F', '#4D8B8E']


def check_netgel(rows):
    """Check the half-budget interpretation against each printed Table 4 value."""
    check = rows.dropna(subset=['paper_pct'])
    if len(check) != len(GRAPHS) or set(check.graph) != set(GRAPHS):
        raise ValueError('Expected one NetGel result per graph')
    for row in check.itertuples():
        budget = TARGETS[4]['budget'][row.graph]
        paper = TARGETS[4]['NetGel'][row.graph]
        gap = row.change_pct - paper
        if (row.k != budget or row.unique_edges != (budget + 1) // 2 or row.paper_pct != paper
                or abs(gap) >= .005 or not np.isclose(row.gap_pp, gap, rtol=0, atol=1e-12)):
            raise ValueError(f'Recheck NetGel interpretation for {row.graph}')


def aggregate(out):
    phases = {}
    key = ['graph', 'table', 'method', 'trial', 'k']
    for phase in ('miobi', 'baselines', 'timing'):
        df = pd.read_csv(out / f'{phase}.csv')
        expected = {(g, t, m, trial, k) for g, t, m, trial, grid in jobs(phase) for k in grid}
        if len(df) != len(expected) or set(df[key].itertuples(index=False, name=None)) != expected:
            raise ValueError(f'Incomplete or duplicate {phase} results')
        if not np.isfinite(df.select_dtypes('number')).all().all():
            raise ValueError(f'Nonfinite {phase} results')
        phases[phase] = df
    raw = pd.concat([phases['miobi'], phases['baselines']])
    values = raw.groupby(['table', 'graph', 'method', 'k']).change_pct
    averages = values.agg(['mean', 'std', 'size']).reset_index()
    curves = averages[averages.graph.isin(['O-G', 'G-D'])]
    curves.to_csv(out / 'figure1.csv', index=False)
    lookup = averages.set_index(['table', 'graph', 'method', 'k'])
    records = []
    for t, table in TARGETS.items():
        for method, row in table.items():
            if method == 'budget':
                continue
            for name, paper in row.items():
                k = table['budget'][name]
                rec = lookup.loc[t, name, method, k]
                measured = rec['mean']
                gap = measured - paper
                records.append(dict(table=t, task=TASKS[t], graph=name, k=k, method=method,
                                    paper_pct=paper, measured_pct=measured, gap_pp=gap,
                                    abs_gap_pp=abs(gap), same_2dp=round(measured, 2) == paper,
                                    within_0_1_pp=abs(gap) <= .1, runs=int(rec['size']),
                                    sample_sd_pp=rec['std']))
    results = pd.DataFrame(records)
    results.to_csv(out / 'comparison.csv', index=False, float_format='%.10f')
    stats = results.groupby(['table', 'method'], sort=False).agg(
        count=('graph', 'size'), same_2dp=('same_2dp', 'sum'), close=('within_0_1_pp', 'sum'),
        mae=('abs_gap_pp', 'mean'), worst=('abs_gap_pp', 'max'))
    stats.to_csv(out / 'summary.csv', float_format='%.8f')
    return results, stats, curves, phases['timing']


def axes_style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='both', labelsize=9, length=0, colors=GRAY, pad=5)
    ax.grid(axis='y', color=LIGHT, linewidth=.8)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.set_xlim(left=0)


def curves_plot(curves, out):
    fig = plt.figure(figsize=(12, 12.6))
    grid = fig.add_gridspec(3, 2, left=.065, right=.985, top=.954, bottom=.081,
                            wspace=.15, hspace=.66)
    for row, t in enumerate(TASKS):
        labels = list(TARGETS[t])[1:]
        for col, name in enumerate(['O-G', 'G-D']):
            ax = fig.add_subplot(grid[row, col])
            for i, m in enumerate(labels):
                group = curves[(curves.table == t) & (curves.graph == name) & (curves.method == m)]
                color = {METHODS[0]: BLUE, METHODS[1]: TEAL}.get(m, COLORS[i])
                ax.plot(group.k, group['mean'], color=color, lw=2.6 if m in METHODS else 1.35,
                        ls='--' if m == METHODS[0] else '-', marker='o' if m in METHODS else None,
                        ms=4.5, label=SHORT.get(m, m))
            axes_style(ax)
            ax.set_ylim(bottom=0)
            dataset = 'Oregon-G' if col == 0 else 'Gnutella-D'
            ax.set_title(f'{dataset}   /   {NAMES[t]}', loc='left', color=NAVY,
                         fontsize=12, weight='bold', pad=10)
            ax.set_ylabel('Increase (%)' if t == 4 else 'Decrease (%)', color=GRAY, fontsize=9)
            ax.set_xlabel(['Edges removed', 'Nodes removed', 'Edges added'][row], color=GRAY, fontsize=9)
        handles, keys = ax.get_legend_handles_labels()
        fig.legend(handles[::-1], keys[::-1], loc='upper center', ncol=7,
                   bbox_to_anchor=(.51, ax.get_position().y0 - .044),
                   columnspacing=1.4, handlelength=2, handletextpad=.5, fontsize=9.5,
                   labelcolor=NAVY, frameon=False)
    fig.savefig(out / 'figure1.png', dpi=215)
    plt.close(fig)


def timing_plot(times, out):
    fig, axes = plt.subplots(3, 2, figsize=(12, 10.2))
    fig.subplots_adjust(left=.07, right=.985, top=.955, bottom=.09, hspace=.61, wspace=.14)
    for row, t in enumerate(TASKS):
        part = times[times.table == t]
        for col, m in enumerate(METHODS):
            ax = axes[row, col]
            for i, k in enumerate(TIMING[t]):
                sub = part[(part.method == m) & (part.k == k)].sort_values('graph')
                x = [GRAPHS[g][2] for g in sub.graph]
                ax.plot(x, sub.seconds, lw=1.8, marker='o', ms=3.5, label=f'k = {k:,}',
                        color=[GRAY, '#AC75A2', '#E29440', BLUE, TEAL][i])
            axes_style(ax)
            ax.set_ylim(bottom=0, top=part.seconds.max() * 1.1)
            ax.set_title(f'{NAMES[t]}   /   {SHORT[m]}', loc='left', color=NAVY,
                         fontsize=12, weight='bold', pad=9)
            ax.set_ylabel('Seconds', color=GRAY, fontsize=9)
            if row == 2:
                ax.set_xlabel('Undirected edges', color=GRAY, fontsize=9)
        handles, keys = ax.get_legend_handles_labels()
        fig.legend(handles, keys, loc='upper center', ncol=5,
                   bbox_to_anchor=(.51, ax.get_position().y0 - (.043 if row == 2 else .026)),
                   fontsize=10, labelcolor=NAVY, frameon=False)
    fig.savefig(out / 'figure2.png', dpi=215)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/miobi'))
    parser.add_argument('--pdf', type=Path, default=Path('output/pdf/miobi-reproduction.pdf'))
    args = parser.parse_args()
    results, stats, curves, times = aggregate(args.out)
    curves_plot(curves, args.out)
    timing_plot(times, args.out)
    from .document import make_pdf
    make_pdf(args.out, args.pdf, results, stats)
