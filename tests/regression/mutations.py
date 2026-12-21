"""Check that critical regressions fail for a deliberate defect in an isolated copy."""

from collections import Counter
from pathlib import Path
from shutil import copytree, ignore_patterns
import subprocess
import sys
from tempfile import TemporaryDirectory


DECISIONS = 'integration/test_decision_equivalence.py::test_'
PRECISION = 'integration/test_decision_precision.py::test_'
CHANGES = [
    ('_validation', 'Fraction(str(value))', 'Fraction(*value.as_integer_ratio())', PRECISION + 'split_demand'),
    ('_direction', 'sum(map(canonical_number, values))', 'sum(values)', PRECISION + 'degree_decisions'),
    ('_metrics', '_Ratio(available, installed)', 'available / installed', PRECISION + 'full_service'),
    ('_metrics', '_Ratio(connected, total)', 'connected / total', PRECISION + 'count_floors'),
    ('evaluation', 'list(map(exact_number, weights))', '[Fraction(w) for w in weights]', PRECISION + 'scenario_weights'),
    ('service', 'delivered=served,', 'delivered=reported_number(served),', DECISIONS + 'service_floor'),
    ('service', 's >= d * fraction', 's > d * fraction', DECISIONS + 'service_boundary'),
    ('optimization', '_snapshot(item, streams)', '_snapshot(item)', DECISIONS + 'shared_offer_inputs'),
    ('optimization', "'actions': _snapshot(selected, streams)", "'actions': selected", DECISIONS + 'saved_link_attributes'),
    ('optimization', 'and screen is None and not low_rank', 'and not numerics', DECISIONS + 'explicit_numerical_defaults'),
    ('evaluation', 'scenarios, (Mapping, Iterator)', 'scenarios, (dict, Iterator)', DECISIONS + 'single_scenario_mapping'),
    ('evaluation', 'supply < minimum', 'float(supply) < minimum', DECISIONS + 'support_below_minimum'),
    ('evaluation', "'time': clock,", "'time': 0,", DECISIONS + 'elapsed_time'),
    ('influence', 'activated[i] = total >=', 'activated[i] = float(total) >=', DECISIONS + 'threshold_decisions'),
    ('influence', "key = self.edge_fields.get('strength')", 'key = None', DECISIONS + 'threshold_decisions'),
    ('_direction', "return graph.in_degree if direction == 'in'", "return graph.in_degree if direction == 'out'",
     'integration/test_directed.py::test_directional_scores_and_policies'),
    ('evaluation', 'current = graph.copy()', 'current = graph',
     'integration/test_replay_properties.py::test_failure_histories'),
    ('evaluation', 'decision_feasible = bool(_binary_connectivity(current, connectivity_kind))',
     'decision_feasible = True', 'accuracy/test_monotonicity.py::test_required_decision'),
    ('optimization', "sign = 1 if direction == 'maximize' else -1\n    size",
     "sign = -1 if direction == 'maximize' else 1\n    size",
     'unit/test_optimization.py::test_ranked_greedy_joint'),
    ('optimization', "if screen and 'probes' in screen", "if False and 'probes' in screen",
     'integration/test_experiment_results.py::test_validate_before_shortcuts'),
    ('evaluation', 'yield case, rng.randrange(2**31)', 'yield case, seed',
     'integration/test_parallel.py::test_scenario_trial_order_and_nested_calls'),
    ('diffusion', 'cured = infected &', 'cured = (infected | infected_new) &',
     'accuracy/test_interactions.py::test_recovery_order'),
    ('cascading', 'self.lost_load += demand', 'self.lost_load += 0',
     'accuracy/test_processes.py::test_local_load_transfers'),
]


def run(work, tests):
    root = Path(__file__).resolve().parents[1]
    # Import the copy before pytest can add the original checkout to the search path.
    command = """import graph_tiger, pathlib, pytest, sys
assert pathlib.Path(graph_tiger.__file__).resolve().parent == pathlib.Path.cwd() / 'graph_tiger'
calls = []
def pytest_runtest_makereport(item, call):
    if call.when == 'call':
        if call.excinfo is None:
            calls.append('passed')
        else:
            calls.append('assertion' if call.excinfo.errisinstance(AssertionError) else 'exception')

code = pytest.main(sys.argv[1:], plugins=[sys.modules[__name__]])
if code == 1 and len(calls) == 1:
    sys.exit({'assertion': 10, 'exception': 11}.get(calls[0], 1))
if code == 0 and (not calls or set(calls) != {'passed'}):
    sys.exit(1)
sys.exit(code)"""
    return subprocess.run([sys.executable, '-B', '-c', command, '-q', '-p', 'no:cacheprovider', '--tb=short']
                          + [str(root / test) for test in tests], cwd=work, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)


def outcome(result):
    return {0: 'survived', 10: 'assertion', 11: 'exception'}.get(result.returncode, 'invalid')


def main():
    source = Path(__file__).resolve().parents[2] / 'graph_tiger'
    with TemporaryDirectory() as work:
        package = Path(work) / 'graph_tiger'
        copytree(source, package, ignore=ignore_patterns('__pycache__'))
        baseline = run(work, sorted({test for *_, test in CHANGES}))
        if baseline.returncode:
            raise RuntimeError(baseline.stdout)
        print(baseline.stdout.splitlines()[-1], flush=True)
        counts = Counter()
        for module, old, new, test in CHANGES:
            file = package / (module + '.py')
            original = file.read_text(encoding='utf8')
            status = 'invalid'
            if original.count(old) == 1:
                file.write_text(original.replace(old, new), encoding='utf8')
                try:
                    result = run(work, [test])
                    status = outcome(result)
                    if status in ('invalid', 'exception'):
                        print(result.stdout)
                finally:
                    file.write_text(original, encoding='utf8')
            counts[status] += 1
            print(status, module, repr(old), test, flush=True)
        print('Mutation outcomes', dict(counts))
        if counts['assertion'] != len(CHANGES):
            raise AssertionError('every mutation must fail the selected assertion')


if __name__ == '__main__':
    main()
