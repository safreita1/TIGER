"""Check that critical regressions fail for a deliberate defect in an isolated copy."""

from pathlib import Path
from shutil import copytree, ignore_patterns
import subprocess
import sys
from tempfile import TemporaryDirectory


DECISIONS = 'integration/test_decision_equivalence.py::test_'
CHANGES = [
    ('service', 'delivered=served,', 'delivered=reported_number(served),', DECISIONS + 'service_floor'),
    ('service', '>= threshold_number(d)', '> threshold_number(d)', DECISIONS + 'service_boundary'),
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
sys.exit(pytest.main(sys.argv[1:]))"""
    return subprocess.run([sys.executable, '-B', '-c', command, '-q', '-p', 'no:cacheprovider', '--tb=short']
                          + [str(root / test) for test in tests], cwd=work, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)


def main():
    source = Path(__file__).resolve().parents[2] / 'graph_tiger'
    with TemporaryDirectory() as work:
        package = Path(work) / 'graph_tiger'
        copytree(source, package, ignore=ignore_patterns('__pycache__'))
        baseline = run(work, sorted({test for *_, test in CHANGES}))
        if baseline.returncode:
            raise RuntimeError(baseline.stdout)
        print(baseline.stdout.splitlines()[-1], flush=True)
        survivors = []
        for module, old, new, test in CHANGES:
            file = package / (module + '.py')
            original = file.read_text(encoding='utf8')
            if original.count(old) != 1:
                raise ValueError((module, old))
            file.write_text(original.replace(old, new), encoding='utf8')
            result = run(work, [test])
            file.write_text(original, encoding='utf8')
            if result.returncode == 0:
                survivors.append((module, old))
            elif result.returncode != 1 or '1 failed' not in result.stdout:
                raise RuntimeError(result.stdout)
            else:
                print('Detected', module, repr(old), test, flush=True)
        if survivors:
            raise AssertionError(survivors)
        print(len(CHANGES), 'mutations detected')


if __name__ == '__main__':
    main()
