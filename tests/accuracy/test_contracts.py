"""Independent inventory and the tests required for each public capability."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import graph_tiger as tiger


# A registry change requires an explicit decision about the applicable checks.
MEASURES = """
algebraic_connectivity alternative_betweenness articulation_points available_capacity_fraction
average_clustering_coefficient average_distance average_edge_betweenness average_inverse_distance
average_vertex_betweenness betweenness binary_connectivity boundary_size bridges component_count
conductance core_number degree delivered delivery_fraction detour_fraction diameter eccentricity
edge_betweenness edge_connectivity edge_degree edge_degree_max edge_degree_min edge_degree_product
edge_degree_sum edge_disjoint_paths edge_expansion effective_resistance eigenvector fault_tolerant_routes
generalized_robustness_index harmonic k_core_size k_edge_connected_size k_shell_size k_truss_size
k_vertex_connected_size katz largest_connected_component lost_demand modularity natural_connectivity
node_connectivity node_disjoint_paths number_spanning_trees operating_edge_fraction operating_fraction
pagerank radius reachable_demand reachable_pair_retention reachable_pairs reference_efficiency_ratio
reference_pair_fraction relative_conductance requested resistance_decrease retained_efficiency
scattering_number specified_pair_reachability spectral_gap spectral_radius spectral_scaling toughness
transitivity triangle_support vertex_integrity vertex_tenacity weighted_degree weighted_edge_degree
weighted_edge_degree_max weighted_edge_degree_min weighted_edge_degree_product weighted_edge_degree_sum
weighted_transitivity"""
NODES = 'degree weighted_degree betweenness pagerank eigenvector netshield random_node '
PROCESSES = ('SIS SIR voter independent_cascade competitive_cascade linear_threshold local_load_sharing '
             'motter_lai crucitti lateral_movement ')
EXPECTED = dict(
    metric=MEASURES,
    attack=NODES + 'edge_degree_product weighted_edge_degree_product edge_betweenness netmelt random_edge '
                   'line_degree line_eigenvector line_pagerank line_netshield',
    defense=NODES + 'netgel add_edge_pagerank add_edge_eigenvector add_edge_degree add_edge_random '
                    'add_edge_preferential rewire_edge_random rewire_edge_random_neighbor '
                    'rewire_edge_preferential rewire_edge_preferential_random',
    generator='ER WS BA CSF GNM SWAP RR CL RGG SBM DCSBM ENT',
    dataset='ky2 as_733 p2p_gnuetella08 ca_grqc cit_hep_th wiki_vote email_eu_all dblp ca_astro_ph '
            'ca_hep_th enron_email karate oregon_1 electrical',
    simulation=PROCESSES + 'attack defense legacy_redistribution',
    timeline=PROCESSES + 'coupled')


def check_names(family, actual):
    expected = EXPECTED[family].split()
    assert len(set(expected)) == len(expected) and len(set(actual)) == len(actual), family
    assert set(expected) == set(actual), (family, set(expected).symmetric_difference(actual))


def test_inventory():
    for family, discover in [('metric', tiger.get_measures), ('attack', tiger.get_attacks),
                             ('defense', tiger.get_defenses), ('dataset', tiger.get_datasets),
                             ('generator', tiger.get_generators), ('simulation', tiger.get_simulations)]:
        check_names(family, discover())
    check_names('timeline', tiger.get_simulations(timeline=True))


def test_inventory_controls():
    names = EXPECTED['metric'].split()
    for bad in (names[1:], names + ['unreviewed'], names + names[:1], names[1:] + names[1:2]):
        try:
            check_names('metric', bad)
        except AssertionError:
            continue
        raise AssertionError('accepted a missing, unknown or duplicate capability')


def evidence(family, name):
    matrix = 'tests.accuracy.test_graph_support.test_capability_matrix'
    process = 'tests.integration.test_interface_consistency.test_process_metric'
    if family == 'metric':
        checks = ['tests.accuracy.test_representation_matrix.test_discovered_measures', matrix]
        if name in ('natural_connectivity', 'number_spanning_trees', 'effective_resistance'):
            checks.extend(['tests.integration.test_trace_measures.test_dense_trace_references',
                           'tests.accuracy.test_approximation.test_experiment_decisions'])
        return checks
    if family in ('attack', 'defense'):
        return ['tests.accuracy.test_interactions.test_discovered_policies', matrix]
    if family == 'generator':
        check = 'test_enterprise' if name == 'ENT' else 'test_registered_generators'
        return ['tests.unit.test_generators.' + check]
    if family == 'dataset':
        if name == 'karate':
            return ['tests.accuracy.test_datasets.test_observed_club_split']
        return ['tests.unit.test_model_contracts.test_dataset_projections_without_downloads']
    if name == 'coupled':
        return ['tests.integration.test_interdependence.test_solver',
                'tests.integration.test_input_equivalence.test_dependency_supply']
    if name == 'lateral_movement':
        return ['tests.integration.test_lateral_timelines.test_trials_and_standalone_agree', process]
    if name in ('attack', 'defense', 'legacy_redistribution'):
        return [matrix]
    return [process, matrix]


def report(filename, destination):
    """Require actual passing test results. An uncollected or skipped test provides no evidence."""
    # Different modules can use the same test name.
    cases = ElementTree.parse(filename).findall('.//testcase')
    results = [(case.get('classname', '') + '.' + case.get('name'), case) for case in cases]
    passed = {key for key, case in results if all(case.find(tag) is None for tag in ('skipped', 'failure', 'error'))}
    rows = []
    for family, names in EXPECTED.items():
        for name in names.split():
            checks = evidence(family, name)
            rows.append(dict(family=family, name=name, checks=checks, missing=sorted(set(checks) - passed)))
    required = {
        'accuracy.test_contracts': 'test_inventory test_inventory_controls test_report_controls',
        'accuracy.test_foundations': 'test_graph_atlas_measures',
        'accuracy.test_graph_support': 'test_incorrect_scores test_false_optimum test_policy_orders',
        'accuracy.test_interactions': 'test_interactions test_threshold_boundaries test_recovery_order',
        'accuracy.test_monotonicity': 'test_required_decision',
        'accuracy.test_processes': 'test_final_count_distributions',
        'accuracy.test_properties': 'test_generated_properties test_state_sequences test_failure_replay test_invalid_sequences',
        'accuracy.test_search_matrix': 'test_search_and_replay_matrix',
        'accuracy.test_spectral_estimates': 'test_probe_formulas',
        'accuracy.test_approximation': ('test_discovery test_tied_modes test_full_rank_and_units '
                                        'test_common_probes test_sampling_limits test_verified_decisions '
                                        'test_calibration test_experiment_decisions test_verification_options'),
        'integration.test_trace_measures': ('test_resistance_trace test_triangle_example test_dense_trace_references '
                                            'test_spectral_bounds test_approximation_replay test_trace_boundaries '
                                            'test_trace_units_and_convergence test_approximate_search_uses_measured_scores'),
        'integration.test_decision_boundaries': ('test_strength_ties test_route_ties test_distinct_routes '
                                                 'test_fraction_boundaries test_degree_vectors test_exact_bounds '
                                                 'test_local_overload'),
        'integration.test_decision_equivalence': 'test_threshold_decisions test_service_boundary',
        'integration.test_replay_properties': 'test_weighted_portfolios',
    }
    checks = {'tests.' + module + '.' + name for module, names in required.items() for name in names.split()}
    missing = sorted(checks - passed)
    failures = [key for key, case in results if case.find('failure') is not None or case.find('error') is not None]
    data = dict(capabilities=rows, required_missing=missing, failures=failures, collected=len(cases),
                skipped=[key for key, case in results if case.find('skipped') is not None])
    Path(destination).write_text(json.dumps(data, indent=2) + '\n', encoding='utf8')
    uncovered = [r for r in rows if r['missing']]
    assert not (missing or uncovered or failures or data['skipped']), (missing, uncovered[:5], failures, data['skipped'])
    print(len(rows), 'capability entries with passing checks across', len(EXPECTED), 'interfaces')


def test_report_controls():
    with TemporaryDirectory() as folder:
        source, output = Path(folder, 'suite.xml'), Path(folder, 'report.json')
        source.write_text('<testsuite><testcase classname="tests.accuracy.test_contracts" name="test_inventory">'
                          '<skipped/></testcase><testcase classname="tests.integration.test_interface_consistency" '
                          'name="test_route_ties"/></testsuite>', encoding='utf8')
        try:
            report(source, output)
        except AssertionError:
            data = json.loads(output.read_text(encoding='utf8'))
            assert data['skipped'] == ['tests.accuracy.test_contracts.test_inventory']
            assert {'tests.accuracy.test_contracts.test_inventory', 'tests.accuracy.test_properties.test_generated_properties',
                    'tests.integration.test_decision_boundaries.test_route_ties'} <= set(data['required_missing'])
            assert all(row['missing'] for row in data['capabilities'])
        else:
            raise AssertionError('accepted an incomplete test run')


def main():
    test_report_controls()
    test_inventory()
    test_inventory_controls()
    if len(sys.argv) > 1:
        report(*sys.argv[1:])


if __name__ == '__main__':
    main()
