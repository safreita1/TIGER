"""Count exact evaluations on a fixed input, independent of runner speed."""

from tests.performance.search_cost import compare


def test_search_evaluation_counts():
    rows = {row[1]: row for row in compare(0)}
    assert {method: row[4] for method, row in rows.items()} == {'direct': 80, 'signed': 1, 'probes': 5}
    assert rows['direct'][2] == rows['signed'][2]
    for row in rows.values():
        median, minimum, maximum, peak = row[6:]
        assert 0 <= minimum <= median <= maximum
        assert peak > 0
