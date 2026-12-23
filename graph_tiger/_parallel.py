"""Ordered, bounded CPU work shared by the experiment entry points."""

import os
from copy import deepcopy
from functools import partial
from itertools import islice
from multiprocessing import current_process
from numbers import Integral
from sys import maxsize


def trace_labels(nodes):
    """Keep a node-order key for labels that may change identity in a worker."""
    return [v for v in nodes if type(v) not in (int, str, bytes, float)]


def restore_labels(result, labels, originals):
    """Use the caller's node objects in histories returned by a worker."""
    if not labels:
        return result
    memo = {id(v): original for v, original in zip(labels, originals)}
    return deepcopy(result, memo)


def init_worker():
    """Limit native threads in dedicated experiment processes outside Joblib."""

    from threadpoolctl import threadpool_limits

    # Environment settings cover later imports. A fork may already have
    # initialized BLAS or OpenMP, so limit the loaded runtimes as well.
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[name] = '1'
    threadpool_limits(limits=1)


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


def simulation_workers(n_jobs, backend, graph, runs, steps, model=None, samples=None):
    """Estimate CPU work for automatic sizing. Explicit budgets always take precedence."""

    if n_jobs != 'auto':
        return workers(n_jobs, backend)

    # Approximate the cost of a round in units of vectorized contact visits.
    nodes = len(graph)
    work = nodes + 2 * graph.number_of_edges()
    if model == 'voter':
        work = nodes  # One asynchronous update, then count states.
    elif model == 'crucitti':
        work *= 8 * nodes  # Weighted efficiency visits every source.
    elif model == 'motter_lai':
        work *= 8 * (nodes if samples is None else min(nodes, samples))
    elif model in ('Attack', 'Defense'):
        work *= 16
    elif model in ('local_load_sharing', 'legacy_redistribution'):
        work *= 8
    elif model in ('independent_cascade', 'linear_threshold', 'competitive_cascade'):
        work *= 2

    # Keep short batches local and prefer reusable pool sizes in parameter sweeps.
    budget = int(runs) * int(steps) * work // 500000
    jobs = max(n for n in (1, 4, 8, 16) if n <= max(1, budget))
    return min(workers(-1, backend), int(runs), jobs)


def simulation_batches(function, batches):
    """Submit one batch per worker and wait for the ordered results directly."""

    if len(batches) == 1:
        return [function(batches[0])]

    from joblib import Parallel, parallel_config
    from joblib.parallel import get_active_backend

    # Let Joblib manage the same bounded Loky pool as other TIGER work. The
    # batches are already balanced, so no extra batching or result polling is needed.
    with parallel_config(backend='loky', inner_max_num_threads=1):
        backend, _ = get_active_backend()
        if backend.effective_n_jobs(len(batches)) == 1:
            return [function(batch) for batch in batches]
        with Parallel(n_jobs=len(batches), max_nbytes=None):
            # Joblib renamed the backend method in 1.5.
            submit = backend.submit if hasattr(backend, 'submit') else backend.apply_async
            futures = [submit(partial(function, batch)) for batch in batches]
            return [future.result() for future in futures]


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
            # The window already bounds work. A second dispatch limit splits batches.
            results = Parallel(n_jobs=jobs, batch_size=size, pre_dispatch='all', max_nbytes=None)(
                delayed(function)(item) for item in window)
        yield from zip(window, results)
        window = list(islice(items, min(maxsize, jobs * batch)))
