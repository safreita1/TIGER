"""Keep the CPU contract discoverable when new public keys are registered."""

from pathlib import Path

from graph_tiger import attacks, defenses, measures, structure
from graph_tiger.influence import Influence


def test_graph_support_guide():
    root = Path(__file__).resolve().parents[2]
    guide = (root / 'docs/source/graph-support.rst').read_text(encoding='utf8')
    for registry in (measures.measures, structure.structural_scores, attacks.methods, defenses.methods,
                     Influence.models):
        for name in registry:
            assert '``' + name + '``' in guide, name
    for name in measures.measures:
        row = next(part for part in guide.split('   * - ') if part.startswith('``') and
                   '``' + name + '``' in part.splitlines()[0])
        direction = 'Both' if name in measures._DIRECTED_MEASURES else 'Undirected'
        assert row.splitlines()[1].strip() == '- ' + direction, name


def main():
    test_graph_support_guide()


if __name__ == '__main__':
    main()
