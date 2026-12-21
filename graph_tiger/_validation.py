"""Common scalar checks for experiment settings. A flag is never a count."""

from fractions import Fraction
from functools import lru_cache
import math
from numbers import Integral, Real

import numpy as np


class _PolicyUnavailable(ValueError):
    """The current graph cannot supply the targets required by a policy."""


def native_number(value):
    """Widen NumPy scalars before arithmetic. item() preserves extended precision when needed."""
    return value.item() if isinstance(value, (np.integer, np.floating, np.bool_)) else value


def canonical_number(value):
    """Keep whole quantities exact without rounding fractional values or converting flags."""
    value = native_number(value)
    if isinstance(value, (float, np.floating)) and value.is_integer():
        return int(value)
    return value


def exact_number(value):
    """Keep integer counts and the exact ratios of fractional inputs during arithmetic."""
    value = canonical_number(value)
    return Fraction(*value.as_integer_ratio()) if isinstance(value, (float, np.floating)) else value


@lru_cache(maxsize=256, typed=True)
def threshold_number(value):
    """Compare sums in the decimal units supplied, keeping integral counts and ratios exact."""
    value = canonical_number(value)
    return Fraction(str(value)) if isinstance(value, (float, np.floating)) else value


class _Ratio(Fraction):
    """A dimensionless score reported as a float even at zero and one."""


def reported_number(value):
    """Convert exact internal ratios only when reporting a score."""
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 and not isinstance(value, _Ratio) else float(value)
    return value


def check_bool(value, name, error=TypeError):
    if not isinstance(value, (bool, np.bool_)):
        raise error(f'{name} must be a boolean')


def integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def check_k(k):
    if not integer(k) or k < 0:
        raise ValueError('k must be a nonnegative integer')
    return int(k)


def nonnegative(value):
    return isinstance(value, Real) and not isinstance(value, bool) and 0 <= value < float('inf')


def positive(value):
    return nonnegative(value) and value > 0


def probability(value):
    return nonnegative(value) and value <= 1


def check_seed(seed):
    if seed is None:
        return None
    if not integer(seed) or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer between 0 and 2**32 - 1')
    return int(seed)


def check_trial_seed(trial_seed, seed, trials):
    """A saved seed identifies one trial, independent of the experiment seed."""
    if seed is not None or not integer(trials) or trials != 1:
        raise ValueError('trial_seed replays one trial. Omit seed and use trials=1')
    return check_seed(trial_seed)


def check_trace(trace):
    if isinstance(trace, str) and trace in ('graph', 'metrics', 'both'):
        return trace
    if not isinstance(trace, (bool, np.bool_)):
        raise ValueError("trace must be True, False, 'graph', 'metrics' or 'both'")
    return bool(trace)


def finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def check_backend(backend, min_gpu_nodes=None):
    if backend not in ('auto', 'cpu', 'gpu'):
        raise ValueError("backend must be one of 'auto', 'cpu', or 'gpu'")
    if min_gpu_nodes is not None and (not integer(min_gpu_nodes) or min_gpu_nodes < 0):
        raise ValueError('min_gpu_nodes must be a nonnegative integer')
