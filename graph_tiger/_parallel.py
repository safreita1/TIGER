"""Ordered, bounded CPU work shared by the experiment entry points."""

from itertools import islice
from multiprocessing import current_process
from numbers import Integral
from sys import maxsize


def workers(n_jobs, backend='cpu'):
    """Resolve a worker budget once and avoid pools inside a worker."""

    if isinstance(n_jobs, bool) or not isinstance(n_jobs, Integral) or (n_jobs != -1 and n_jobs < 1):
        raise ValueError('n_jobs must be -1 or a positive integer')
    if n_jobs == 1 or current_process().name != 'MainProcess':
        return 1
    if backend != 'cpu':
        raise ValueError("parallel execution requires backend='cpu'")
    if n_jobs == -1:
        from joblib import cpu_count
        return cpu_count()
    return int(n_jobs)


def ordered(function, items, jobs, batch=4):
    """Keep input identities, bound pending work and reduce in submission order."""

    if jobs == 1:
        for item in items:
            yield item, function(item)
        return

    from joblib import Parallel, delayed, parallel_config

    items = iter(items)
    window = list(islice(items, min(maxsize, jobs * batch)))
    if len(window) < 2:
        for item in window:
            yield item, function(item)
        return

    # Serialize shared inputs once per batch. Do not let BLAS start a second
    # pool on each CPU, or memmap user arrays as read-only worker inputs.
    jobs = min(jobs, len(window))
    while window:
        size = (len(window) + jobs - 1) // jobs
        with parallel_config(backend='loky', inner_max_num_threads=1):
            results = Parallel(n_jobs=jobs, batch_size=size, max_nbytes=None)(
                delayed(function)(item) for item in window)
        yield from zip(window, results)
        window = list(islice(items, min(maxsize, jobs * batch)))
