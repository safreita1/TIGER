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


# Independent of pytest collection. Keep the scientific job and its required evidence in sync.
REQUIRED = {
    'accuracy.test_alternative_betweenness': (
        'pair_sampling_matches_independent_reference sampling_convergence_and_work_limit '
        'sampling_plan_seed_and_exact_rescore three_routes_with_mixed_pair_counts sampling_domains'),
    'accuracy.test_approximation': (
        'tied_modes full_rank_and_units common_probes sampling_limits verified_decisions discovery '
        'calibration experiment_decisions verification_options weak_links weak_forests unresolved_modes tree_product_range '
        'spectral_permutations executed_rank registry_defaults edge_attribute_scope'),
    'accuracy.test_atlas': (
        'vertex_regions_against_induced_subgraphs spectral_rankings_against_full_matrices '
        'connected_nonbipartite_objectives centrality_orders_against_dense_solves'),
    'accuracy.test_contracts': 'inventory inventory_controls report_controls evidence_controls',
    'accuracy.test_datasets': (
        'observed_club_split full_gnutella offline_graphs low_mode_candidates empirical_outages '
        'empirical_processes'),
    'accuracy.test_direction_contracts': (
        'radius_by_direction_and_order weighted_cycle_and_sparse_component symmetric_domain '
        'directed_distance_scale directed_requests capacity_per_direction'),
    'accuracy.test_edge_field_units': (
        'conductance_units unsigned_conductance strength_units odd_walk_support small_odd_walks '
        'small_natural_connectivity small_improvements rewiring_units efficiency_units '
        'fixed_width_fields signed_resistance_units resistance_probe_units replacement_estimate_units '
        'mixed_strength_types neighbor_strength large_strength_rankings voter_units '
        'strength_shared_with_cost'),
    'accuracy.test_foundations': (
        'routes_and_order grounded_and_projected_identities dense_sparse_boundary '
        'disruption_and_target_selection graph_atlas_measures'),
    'accuracy.test_graph_order': (
        'deletion_isolation_and_projection normalization_and_large_orders two_step_spectral_searches'),
    'accuracy.test_graph_support': (
        'direction_checked_at_entry no_implicit_unit_weights positive_strength_support '
        'incorrect_results incorrect_scores false_optimum capability_matrix policy_orders '
        'bad_fields_fail_before_scoring zero_weights_and_singletons scores_during_simulation '
        'one_way_and_component_examples matrix_controls'),
    'accuracy.test_independent_usage': 'timelines failure_sampling plans extended_plans',
    'accuracy.test_interactions': (
        'recovery_order discovered_policies connectivity_defaults delayed_plans service_decisions '
        'service_targets threshold_boundaries interactions'),
    'accuracy.test_measure_references': (
        'fixed_weight_bounds reference_and_relative_scores normalized_spectral_gap '
        'normalized_gap_screen_and_replay normalized_profiles weighted_normalized_replay '
        'support_and_strength_conventions rankings_depend_on_comparator service_reference_populations '
        'unit_reference_and_screening score_scale_and_option_validation fixed_bound_before_screening '
        'shared_reference_fields signed_shares_and_missing_vertices log_tree_ties '
        'service_numeric_limits'),
    'accuracy.test_monotonicity': (
        'warning_and_exact_budget registered_directions no_unsafe_shortcut '
        'connectivity_against_enumeration required_decision bounds_and_fixed_scores '
        'unknown_feasibility constrained_search connectivity_at_decision'),
    'accuracy.test_numerics': (
        'signed_replacement_scores verified_spectral_shortlists spectral_scaling_large_eigenvalue '
        'edgeless_sparse_eigenvectors odd_walks_and_truncated_log_domain'),
    'accuracy.test_objectives': 'objective_matrix',
    'accuracy.test_processes': (
        'legacy_redistribution_rounds final_count_distributions timed_protection_failure_and_block '
        'local_load_transfers'),
    'accuracy.test_properties': 'generated_properties state_sequences invalid_sequences failure_replay',
    'accuracy.test_protection': 'protection_methods attack_and_defense_histories',
    'accuracy.test_representation_matrix': 'four_node_demand discovered_measures',
    'accuracy.test_sampling_laws': (
        'joint_failure_laws random_selection_without_replacement rewire_first_removal '
        'multistep_influence'),
    'accuracy.test_search_matrix': 'search_and_replay_matrix',
    'accuracy.test_spectral_estimates': 'spectral_intervals probe_formulas cycle_resistance_modes',
    'accuracy.test_spectral_fallbacks': (
        'directed_perron_and_solver_failures invalid_laplacian_modes '
        'bad_grounded_solve_and_signed_update signed_update_falls_back_to_direct_scoring '
        'failed_swap_does_not_edit_input repeated_mode_after_improving_swap'),
    'accuracy.test_structure': (
        'three_pair_populations_and_repair '
        'new_relays_can_route_but_do_not_enlarge_the_reference_population '
        'structural_scores_and_replay local_scores_and_regions hybrid_resistance_on_paths'),
    'accuracy.test_weighted': (
        'weighted_spectra_and_distances weighted_normalization weighted_shortlists_and_updates '
        'weighted_probes_and_resistance_change weighted_paths_and_rankings '
        'priced_degree_preserving_swaps'),
    'experiments.optimization.test_spectral_pilot': 'matched_controls repair_denominators',
    'experiments.scenarios.test_interactions_matrix': 'policy_interactions',
    'experiments.scenarios.test_pairwise': (
        'intervention_pairs costed_traffic attempt_budgets road_comparison_rejects_nonfinite_scores'),
    'experiments.scenarios.test_profiles': (
        'graphml_round_trip bipartite_reference invalid_fields_before_scoring weighted_timelines '
        'complete_profile'),
    'performance.test_quality': (
        'full_spectrum_quality_and_screening approximate_rankings_on_fixed_pools '
        'probe_shortlists_against_every_candidate probe_study_rejects_insufficient_nonedges '
        'wider_probe_shortlists_do_not_worsen_verified_score'),
    'performance.test_search_cost': 'search_evaluation_counts',
    'integration.test_decision_boundaries': (
        'strength_ties route_ties distinct_routes fraction_boundaries degree_vectors exact_bounds '
        'local_overload'),
    'integration.test_decision_equivalence': (
        'service_floor service_objective_units shared_offer_inputs saved_link_attributes '
        'explicit_numerical_defaults service_boundary delivery_fraction_type threshold_decisions '
        'support_below_minimum single_scenario_mapping standalone_mapping elapsed_time'),
    'integration.test_trace_measures': (
        'resistance_trace triangle_example dense_trace_references spectral_bounds '
        'approximation_replay trace_boundaries trace_units_and_convergence '
        'approximate_search_uses_measured_scores'),
    'integration.test_replay_properties': 'weighted_portfolios failure_histories',
    'integration.test_interface_consistency': 'process_metric',
    'integration.test_lateral_timelines': 'trials_and_standalone_agree',
    'integration.test_interdependence': 'solver',
    'integration.test_input_equivalence': 'dependency_supply',
    'unit.test_generators': (
        'registered_generators directed_generators enterprise generator_boundaries swap_ensemble '
        'component_selection parallel_bridge_projection'),
    'unit.test_model_contracts': 'dataset_projections_without_downloads',
}


def required_tests():
    checks = {'tests.' + module + '.test_' + name for module, names in REQUIRED.items() for name in names.split()}
    cases = ['overrides0-action', 'overrides1-direction', 'overrides2-solver', 'overrides3-swaps',
             'overrides4-budget', 'overrides5-max_evaluations', 'overrides6-beam_width', 'overrides7-candidates',
             'overrides8-objective', 'overrides9-candidate node', 'overrides10-endpoints', 'overrides11-availability',
             'overrides12-low_rank', 'overrides13-floors', 'overrides14-low_rank', 'overrides15-miobi',
             'overrides16-verification', 'overrides17-probe', 'overrides18-first-order', 'overrides19-edgerewire',
             'overrides20-fixed endpoint', 'overrides21-number of replacement', 'overrides22-four distinct']
    checks.update('tests.accuracy.test_search_matrix.test_incompatible_searches_fail_explicitly[' + case + ']' for case in cases)
    cases = ['alternative_betweenness-options0', 'specified_pair_reachability-options1', 'specified_pair_reachability-options2', 'subgraph_size-options3',
             'modularity-options4', 'disjoint_paths-options5', 'conductance-options6', 'fault_tolerant_routes-options7',
             'vertex_score-options8', 'edge_score-options9', 'eccentricity-options10']
    checks.update('tests.accuracy.test_structure.test_reject_invalid_options[' + case + ']' for case in cases)
    return checks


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
        if name == 'alternative_betweenness':
            checks.extend(['tests.accuracy.test_alternative_betweenness.test_pair_sampling_matches_independent_reference',
                           'tests.accuracy.test_alternative_betweenness.test_sampling_convergence_and_work_limit'])
        if name in ('spectral_scaling', 'generalized_robustness_index'):
            checks.extend(['tests.accuracy.test_approximation.test_spectral_permutations',
                           'tests.accuracy.test_atlas.test_connected_nonbipartite_objectives'])
        if name in ('effective_resistance', 'number_spanning_trees', 'algebraic_connectivity'):
            checks.append('tests.accuracy.test_approximation.test_weak_links')
        return checks
    if family in ('attack', 'defense'):
        checks = ['tests.accuracy.test_interactions.test_discovered_policies', matrix,
                  'tests.accuracy.test_graph_support.test_policy_orders']
        if name in ('netgel', 'netmelt', 'line_eigenvector'):
            checks.append('tests.accuracy.test_atlas.test_spectral_rankings_against_full_matrices')
        return checks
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
    checks = required_tests()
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
            assert 'tests.accuracy.test_atlas.test_spectral_rankings_against_full_matrices' in data['required_missing']
        else:
            raise AssertionError('accepted an incomplete test run')


def test_evidence_controls():
    # Dropping a single independent check must fail even when all broad interface tests pass.
    required = required_tests()
    for family, names in EXPECTED.items():
        for name in names.split():
            assert set(evidence(family, name)) <= required
    with TemporaryDirectory() as folder:
        source, output = Path(folder, 'suite.xml'), Path(folder, 'report.json')
        suite = ElementTree.Element('testsuite')
        for check in sorted(required):
            module, name = check.rsplit('.test_', 1)
            ElementTree.SubElement(suite, 'testcase', classname=module, name='test_' + name)
        ElementTree.ElementTree(suite).write(source)
        report(source, output)
        case = suite.find("./testcase[@name='test_pair_sampling_matches_independent_reference']")
        suite.remove(case)
        ElementTree.ElementTree(suite).write(source)
        try:
            report(source, output)
        except AssertionError:
            data = json.loads(output.read_text(encoding='utf8'))
            assert len(data['required_missing']) == 1
            assert [row['name'] for row in data['capabilities'] if row['missing']] == ['alternative_betweenness']
        else:
            raise AssertionError('accepted a missing independent reference')


def main():
    if len(sys.argv) == 1:
        test_evidence_controls()
    test_report_controls()
    test_inventory()
    test_inventory_controls()
    if len(sys.argv) > 1:
        report(*sys.argv[1:])


if __name__ == '__main__':
    main()
