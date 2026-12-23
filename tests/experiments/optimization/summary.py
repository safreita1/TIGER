"""Paired, graph-level comparisons. Bootstrap whole graphs within generator families."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .spectral import BUDGETS, CONTROLS, FAMILIES, OBJECTIVES, REPLICATES
from .resilience import PAIR


OUTCOMES = ('pairs_0', 'edge_pairs', 'group_pairs', 'outage_efficiency', 'recovery_area',
            'cascade_pairs', 'operating', 'load', 'sir_reached', 'sir_peak')


def panels(data):
    """Average control runs before comparing designs. Each graph has one vote."""
    reference = data.loc[data.edit == 'base'].set_index('seed').sort_index()
    assert reference.index.is_unique and len(reference) == len(FAMILIES) * REPLICATES
    assert list(reference.family) == [f for f in FAMILIES for _ in range(REPLICATES)]
    for (edit, budget), part in data[data.edit != 'base'].groupby(['edit', 'budget']):
        graphs = {}
        for objective, group in part.groupby('objective'):
            group = group.set_index('seed').sort_index()
            assert group.index.equals(reference.index)
            graphs[objective] = group
        controls = [graphs.pop(f'random{i}') for i in range(CONTROLS)]
        assert set(graphs) == set(OBJECTIVES)
        graphs['random'] = pd.concat(controls).groupby(level=0).mean(numeric_only=True)
        yield edit, budget, reference, graphs


def calculate(folder):
    data = pd.read_csv(folder / 'scores.csv')
    assert len(data) == len(FAMILIES) * REPLICATES * (1 + 2 * len(BUDGETS) * (len(OBJECTIVES) + CONTROLS))
    assert data.reference_error.max() < 1e-8 and not data.isna().any().any()
    rng = np.random.default_rng(629)
    choices = np.hstack([i * REPLICATES + rng.integers(REPLICATES, size=(10000, REPLICATES))
                         for i in range(len(FAMILIES))])

    def stats(changes):
        array = changes.to_numpy()
        lower, upper = np.percentile(array[choices].mean(axis=1), [2.5, 97.5])
        return dict(mean=array.mean(), low=lower, high=upper, median=np.median(array),
                    **{family: array[i * REPLICATES:(i + 1) * REPLICATES].mean()
                       for i, family in enumerate(FAMILIES)})

    spectral, functional, extra = [], [], []
    for edit, budget, ref, designs in panels(data):
        for objective, values in designs.items():
            key = dict(edit=edit, budget=budget, objective=objective)
            for metric in OBJECTIVES:
                sign = -1 if metric == 'effective_resistance' else 1
                change = values[metric] - ref[metric]
                pct = 100 * change / ref[metric]
                direct = sign * (designs[metric][metric] - ref[metric])
                valid = direct > 1e-9 * ref[metric]
                ratio = sign * change[valid] / direct[valid]
                spectral.append(dict(**key, metric=metric, **stats(pct), absolute=change.mean(),
                                     worse=int((sign * pct < -1e-7).sum()), better=int((sign * pct > 1e-7).sum()),
                                     comparable=len(ratio), median_direct_ratio=ratio.median(),
                                     random_difference=100 * ((values[metric] - designs['random'][metric])
                                                              / ref[metric]).mean()))
            for comparator, baseline in [('original', ref), ('random', designs['random'])]:
                for metric in OUTCOMES:
                    delta = 100 * (values[metric] - baseline[metric])
                    functional.append(dict(**key, metric=metric, comparator=comparator,
                                           **stats(delta), level=100 * values[metric].mean()))

    fixed = pd.read_csv(folder / 'fixed.csv')
    fixed['budget'] = max(BUDGETS)
    for edit, _, ref, designs in panels(fixed):
        for objective, values in designs.items():
            for metric in ['fixed_pairs', 'no_trigger']:
                extra.append(dict(edit=edit, objective=objective, metric=metric,
                                  **stats(100 * (values[metric] - ref[metric]))))
    held = pd.read_csv(folder / 'held-out.csv')
    for edit, part in held.groupby('edit'):
        wide = part.pivot(index='seed', columns='objective', values='test_pairs').sort_index()
        assert len(wide) == len(FAMILIES) * REPLICATES and not wide.isna().any().any()
        for objective in OBJECTIVES + (PAIR, 'random'):
            extra.append(dict(edit=edit, objective=objective, metric='held_out_pairs',
                              **stats(100 * (wide[objective] - wide.original))))
    for name, records in [('cross', spectral), ('function', functional), ('checks', extra)]:
        pd.DataFrame(records).to_csv(folder / (name + '.csv'), index=False)
        print(name, len(records), 'comparisons')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    calculate(parser.parse_args().output)
