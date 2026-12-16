"""Collect the 19 graph comparisons in the resistance tutorial."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .probe_study import fixture, run


def compare(case):
    model, size = case
    result = run(fixture(model, size), model, size)
    print(model, size, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    cases = [(model, size) for model in ['ba', 'blocks', 'er', 'grid', 'regular', 'ws']
             for size in [3000, 10000, 30000]] + [('grid', 2000)]
    cases.sort(key=lambda pair: -pair[1])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(compare, cases))
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['model', 'requested', 'nodes', 'edges', 'exact_best', 'probes',
                         'hit', 'regret', 'median_relative_error'])
        for result in sorted(results, key=lambda r: (r['model'], r['size'])):
            for count in [30, 100]:
                row = result[str(count)]
                writer.writerow([result['model'], result['size'], result['n'], result['m'],
                                 result['exact_best'], count, row['hit'], row['regret'],
                                 row['median_relative_error']])


if __name__ == '__main__':
    main()
