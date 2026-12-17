"""Keep the CPU contract discoverable when new public keys are registered."""

from pathlib import Path

from graph_tiger import attacks, defenses, measures, structure
from graph_tiger.influence import Influence


def test_graph_support_guide():
    root = Path(__file__).resolve().parents[2]
    guide = (root / 'docs/source/graph-support.rst').read_text(encoding='utf8')
    for registry in (measures.get_measures(include_options=True), structure.structural_scores,
                     attacks.methods, defenses.methods, Influence.models):
        for name in registry:
            assert '``' + name + '``' in guide, name
    tables = guide.split('   * - ')
    for registry in (measures.get_measures, attacks.get_attack_methods, defenses.get_defense_methods):
        directed = set(registry(directed=True, include_options=True) if registry is measures.get_measures
                       else registry(directed=True))
        for name in registry():
            row = next(part for part in tables if '``' + name + '``' in part.splitlines()[0])
            direction = 'Both' if name in directed else 'Undirected'
            assert row.splitlines()[1].strip() == '- ' + direction, name


def main():
    test_graph_support_guide()


if __name__ == '__main__':
    main()
