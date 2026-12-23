"""Check that critical regressions fail for a deliberate defect in an isolated copy."""

import argparse
from collections import Counter
import json
from pathlib import Path
from shutil import copytree, ignore_patterns
import subprocess
import sys
from tempfile import TemporaryDirectory


DECISIONS = 'integration/test_decision_equivalence.py::test_'
PRECISION = 'integration/test_decision_precision.py::test_'
BOUNDARIES = 'integration/test_decision_boundaries.py::test_'
APPROXIMATION = 'accuracy/test_approximation.py::test_'
CHANGES = [
    ('indices', 'return not nx.is_connected(strong)', 'return False', APPROXIMATION + 'weak_links'),
    ('indices', 'return math.ldexp(product / divisor, exponent)', 'return math.inf',
     APPROXIMATION + 'tree_product_range'),
    ('optimization', 'and estimated_metrics:', 'and estimated:', APPROXIMATION + 'executed_rank'),
    ('indices', 'while 0 < count < len(values)', 'while False and 0 < count < len(values)',
     APPROXIMATION + 'tied_modes'),
    ('_approximation', "if not result.get('step_limit_reached'):", 'if True:', APPROXIMATION + 'sampling_limits'),
    ('_approximation', 'padding = 0', 'padding = graph.size()', APPROXIMATION + 'common_probes'),
    ('_approximation', 'z = z - basis @ (basis.T @ z)', 'z = z',
     'integration/test_trace_measures.py::test_dense_trace_references'),
    ('optimization', "if verify == 'exact' and metadata['screened_out']:", 'if False:',
     APPROXIMATION + 'verified_decisions'),
    ('_direction', 'sum(exact_number(w) for edges', 'sum(w for edges', BOUNDARIES + 'strength_ties'),
    ('_edge_fields', 'data[distance] = exact_number(data[distance])', 'data[distance] = data[distance]',
     BOUNDARIES + 'route_ties'),
    ('structure', 'a + b - shared * weight', 'a + b - weight', BOUNDARIES + 'degree_vectors'),
    ('service', '_Ratio(within, total)', 'within / total', BOUNDARIES + 'fraction_boundaries'),
    ('evaluation', '_Ratio(count, len(graph))', 'count / len(graph)', BOUNDARIES + 'fraction_boundaries'),
    ('cascading', 'if load > capacity + tolerance', 'if load >= capacity + tolerance', BOUNDARIES + 'local_overload'),
    ('_validation', 'Fraction(str(value))', 'Fraction(*value.as_integer_ratio())', PRECISION + 'split_demand'),
    ('_direction', 'sum(exact_number(w) for edges', 'sum(w for edges', PRECISION + 'degree_decisions'),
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
    command = """import graph_tiger, pathlib, pytest, sys, unittest.case
assert pathlib.Path(graph_tiger.__file__).parent.samefile('graph_tiger')
calls = []
def pytest_runtest_makereport(item, call):
    if call.when == 'call':
        if call.excinfo is None:
            calls.append('passed')
        else:
            # Ignore failures originating in the library, even when they are assertions.
            frames = [pathlib.Path(frame.path).resolve() for frame in call.excinfo.traceback]
            while frames and frames[-1] == pathlib.Path(unittest.case.__file__).resolve():
                frames.pop()
            check = frames and frames[-1] == pathlib.Path(item.path).resolve()
            calls.append('assertion' if check and call.excinfo.errisinstance(AssertionError) else 'exception')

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


def changes(extended):
    yield from CHANGES
    if extended:
        # Exercise both sides of each strict/inclusive decision and the reversed inequality.
        for module, expression, operator, test in [
                ('optimization', 'if minimum < floor:', '<', BOUNDARIES + 'fraction_boundaries'),
                ('cascading', 'if load > capacity + tolerance', '>', BOUNDARIES + 'local_overload'),
                ('service', 's >= d * fraction', '>=', DECISIONS + 'service_boundary'),
                ('influence', 'activated[i] = total >=', '>=', DECISIONS + 'threshold_decisions')]:
            for other in ('<', '<=', '>', '>='):
                mutant = module, expression, expression.replace(operator, other), test
                if other != operator and mutant not in CHANGES:
                    yield mutant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extended', action='store_true')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    mutations = list(changes(args.extended))
    source = Path(__file__).resolve().parents[2] / 'graph_tiger'
    with TemporaryDirectory() as work:
        package = Path(work) / 'graph_tiger'
        copytree(source, package, ignore=ignore_patterns('__pycache__'))
        baseline = run(work, sorted({test for *_, test in mutations}))
        if baseline.returncode:
            raise RuntimeError(baseline.stdout)
        print(baseline.stdout.splitlines()[-1], flush=True)
        results = []
        for module, old, new, test in mutations:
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
            results.append(dict(module=module, original=old, replacement=new, test=test, outcome=status))
            print(status, module, repr(old), test, flush=True)
        counts = Counter(row['outcome'] for row in results)
        print('Mutation outcomes', dict(counts))
        if args.report:
            args.report.write_text(json.dumps(results, indent=2) + '\n', encoding='utf8')
        if counts['assertion'] != len(mutations):
            raise AssertionError('every mutation must fail the selected assertion')


if __name__ == '__main__':
    main()
