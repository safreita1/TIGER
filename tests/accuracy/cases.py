"""Shared combination coverage and small, replayable failures for generated experiments."""

from itertools import combinations, product
import json
from math import prod
import os
from pathlib import Path
from random import Random
import traceback


def covering_cases(*axes, order=2):
    """Keep a row when it covers a new interaction of the requested order."""
    assert 1 <= order <= len(axes) and all(axes)
    groups = list(combinations(range(len(axes)), order))
    seen = set()
    for row in product(*(range(len(axis)) for axis in axes)):
        size = len(seen)
        for group in groups:
            seen.add((group, tuple(row[i] for i in group)))
        if len(seen) > size:
            yield tuple(axis[i] for axis, i in zip(axes, row))
    assert len(seen) == sum(prod(len(axes[i]) for i in group) for group in groups)


def draws(axes, seed, extra=0, order=None):
    """Use deterministic pairs on PRs and higher-order combinations plus new seeds on scheduled runs."""
    for i, row in enumerate(covering_cases(*axes, order=order or (4 if extra else 2))):
        yield (seed + i) % 2**31, row
    rng = Random(seed)
    for _ in range(extra):
        yield rng.randrange(2**31), tuple(rng.choice(axis) for axis in axes)


def signature(error):
    frame = traceback.extract_tb(error.__traceback__)[-1]
    return type(error).__name__, frame.name, frame.lineno


def reduce_case(check, case, error):
    """Delete an operation or edge only if the same check still fails at the same line."""
    small = case.copy()
    for key in ('events', 'edges'):
        for i in reversed(range(len(small.get(key, [])))):
            values = small[key]
            candidate = dict(small, **{key: values[:i] + values[i+1:]})
            try:
                check(candidate)
            except Exception as other:
                if signature(error) == signature(other):
                    small, error = candidate, other
    return small, error


def run_case(check, case, folder=None):
    try:
        check(case)
    except Exception as error:
        small, failure = reduce_case(check, case, error)
        record = dict(check=check.__name__, original=case, reduced=small, failure=signature(failure),
                      detail=str(failure))
        directory = folder or os.getenv('TIGER_FAILURE_DIR')
        if directory:
            path = Path(directory) / '{}-{}.json'.format(check.__name__, case['seed'])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, indent=2) + '\n', encoding='utf8')
        raise AssertionError(record) from error
