"""Replay the public experiment download with the installed wheel."""

import argparse
import csv
from hashlib import sha256
from itertools import zip_longest
import json
from math import isclose, isfinite
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def compare_csv(reference, replay):
    with reference.open(encoding='utf8', newline='') as old, replay.open(encoding='utf8', newline='') as new:
        expected, actual = csv.reader(old), csv.reader(new)
        columns = next(expected)
        assert next(actual) == columns, reference
        count = 0
        for count, (left, right) in enumerate(zip_longest(expected, actual), start=1):
            assert left and right and len(left) == len(right) == len(columns), (reference, count)
            for field, a, b in zip(columns, left, right):
                where = (reference.name, count, field, a, b)
                try:
                    x, y = float(a), float(b)
                except ValueError:
                    assert a == b, where
                    continue
                assert isfinite(x) and isfinite(y), where
                if field in {'seconds', 'search_seconds'}:
                    assert min(x, y) > 0, where
                else:
                    assert isclose(x, y, rel_tol=1e-8, abs_tol=1e-9), where
        assert count, reference
        return count


def check(html, results):
    def manifest(folder):
        path = folder / 'guide-results/manifest.json'
        return json.loads(path.read_text(encoding='utf8'))

    expected, actual = manifest(html), manifest(results)
    assert actual['versions']['graph-tiger'] == '0.9.0'
    for field in ['inputs', 'scripts', 'versions', 'numerical_threads']:
        assert expected[field] == actual[field], field
    assert expected['outputs'].keys() == actual['outputs'].keys()
    observations = figures = 0
    for name, digest in expected['outputs'].items():
        saved = (html / '_static' if name.startswith('lessons/') else html) / name
        fresh = results / name
        data = saved.read_bytes()
        if saved.suffix in {'.svg', '.json', '.csv'}:
            data = data.replace(b'\r\n', b'\n')
        assert sha256(data).hexdigest() == digest, name
        if saved.suffix == '.csv':
            observations += compare_csv(saved, fresh)
        elif saved.suffix == '.json':
            before, after = [json.loads(p.read_text(encoding='utf8')) for p in (saved, fresh)]
            if saved.name == 'chain-cascade.json':
                assert before == after, name
            else:
                assert before.keys() == after.keys(), name
                for key in ['seeds', 'seed', 'steps', 'simulation', 'graph_seed', 'attack_order',
                            'removed', 'inputs', 'graph', 'initial_infected', 'final_failures']:
                    assert before.get(key) == after.get(key), (name, key)
        else:
            assert fresh.stat().st_size > 500, name
            figures += 1
    print(observations, 'observations checked and', figures, 'figure files regenerated')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('html', type=Path)
    parser.add_argument('--results', type=Path, help='check a completed run')
    args = parser.parse_args()
    if args.results:
        check(args.html, args.results)
        return
    with TemporaryDirectory() as folder:
        with ZipFile(args.html / 'tiger-experiments.zip') as bundle:
            bundle.extractall(folder)
        subprocess.run([sys.executable, '-I', 'reproduce.py', 'results'], cwd=folder, check=True)
        check(args.html, Path(folder) / 'results')


if __name__ == '__main__':
    main()
