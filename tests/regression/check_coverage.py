"""Enforce separate statement and branch floors, including optional backends."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    if args.cuda:
        from graph_tiger.utils import networkx_gpu_status

        status = networkx_gpu_status()
        if not status['available']:
            raise SystemExit(status['reason'])
    data = json.loads(args.report.read_text(encoding='utf8'))
    totals = data['totals']
    if not data['meta']['branch_coverage'] or not totals['num_branches']:
        raise SystemExit('run pytest with --cov-branch')
    statements = 100 * totals['covered_lines'] / totals['num_statements']
    branches = 100 * totals['covered_branches'] / totals['num_branches']
    minimum = 95 if args.cuda else 93
    print('Statements {:.2f}% (minimum {}%), branches {:.2f}% (minimum 90%)'.format(
        statements, minimum, branches))
    if statements < minimum or branches < 90:
        raise SystemExit('coverage below the required minimum')


if __name__ == '__main__':
    main()
