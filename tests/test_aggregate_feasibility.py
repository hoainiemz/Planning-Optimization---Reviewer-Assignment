"""Regression tests: feasible assignment count must not equal FEASIBLE status count."""
from src.evaluation.aggregate import summarize, export_tables


def record(status, feasible):
    return {
        'instance_id': 'toy', 'solver_id': 'B01', 'status': status,
        'metrics': {'feasibility': feasible, 'maximum_load': 3 if feasible else None,
                    'runtime_sec': .1, 'peak_memory_mb': 20},
        'timing': {'build_sec': .02, 'solve_sec': .07, 'extract_sec': .01},
        'config': {'time_limit_sec': 1, 'num_threads': 1},
    }


def test_all_optimal(tmp_path):
    records = [record('OPTIMAL', True) for _ in range(5)]
    s = summarize(records)[0]
    assert s['n_feasible'] == 5
    assert s['feasible_rate'] == 1
    assert s['n_feasible_status'] == 0
    assert s['n_optimal'] == 5
    export_tables(tmp_path, records)
    assert '| toy | B01 | 5/5 |' in (tmp_path / 'summary.md').read_text()


def test_mixed_statuses():
    records = [record('OPTIMAL', True), record('FEASIBLE', True),
               record('TIMEOUT', True), record('TIMEOUT', False),
               record('ERROR', False)]
    s = summarize(records)[0]
    assert s['n_feasible'] == 3
    assert s['feasible_rate'] == .6
    assert s['n_feasible_status'] == 1
    assert s['n_optimal'] == 1
    assert s['n_timeout'] == 2
    assert s['n_error'] == 1
    assert s['maximum_load_n'] == 3
