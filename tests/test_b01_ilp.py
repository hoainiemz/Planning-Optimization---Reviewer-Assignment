"""Tests: backend-independent contract plus actual SCIP integration when installed."""
from itertools import combinations, product
from types import SimpleNamespace
import numpy as np
import pytest

from src.core.config import SolverConfig
from src.core.instance import ProblemInstance
from src.core.validator import validate
from src.solvers.b01_ilp import B01ILP, _map_status
from src.solvers.registry import registry


@pytest.fixture
def config():
    return SolverConfig(seed=42, time_limit_sec=10, num_threads=1)


@pytest.fixture
def scip():
    pywraplp = pytest.importorskip("ortools.linear_solver.pywraplp", reason="OR-Tools missing")
    if pywraplp.Solver.CreateSolver("SCIP") is None:
        pytest.skip("SCIP backend unavailable")
    return pywraplp


def test_global_registry():
    assert "B01" in registry.ids()
    assert isinstance(registry.create("B01"), B01ILP)


def test_lifecycle():
    solver = B01ILP()
    with pytest.raises(RuntimeError):
        solver.solve()
    with pytest.raises(RuntimeError):
        solver.extract()


@pytest.mark.parametrize("code, expected", [(0,"OPTIMAL"), (1,"FEASIBLE"),
    (2,"INFEASIBLE"), (6,"UNKNOWN"), (3,"ERROR"), (99,"ERROR")])
def test_status_mapping(code, expected):
    api = SimpleNamespace(OPTIMAL=0, FEASIBLE=1, INFEASIBLE=2, NOT_SOLVED=6)
    assert _map_status(code, api).value == expected


def brute_force(instance):
    """Independent exhaustive enumeration, for tiny instances only."""
    choices = [list(combinations(instance.candidates(i), instance.reviews_per_paper))
               for i in range(instance.n_papers)]
    best = None
    for assignment in product(*choices):
        checked = validate(instance, np.asarray(assignment, dtype=np.int64))
        assert checked.feasible
        best = checked.objective if best is None else min(best, checked.objective)
    return best


@pytest.mark.parametrize("n_reviewers,b,rows,expected", [
    (5,2,[[0,1,2],[1,2,3],[0,3,4]],2),
    (3,2,[[0,1,2],[0,1],[0,1,2],[0,1,2],[0,2]],4),
    (4,1,[[0],[0],[0]],3),
    (3,2,[[0],[0,1]],None),
    (2,1,[[],[0]],None),
])
def test_scip_against_brute_force(scip, config, n_reviewers, b, rows, expected):
    inst = ProblemInstance.from_candidates("toy", n_reviewers, b, rows)
    assert brute_force(inst) == expected
    solver = registry.create("B01")
    solver.build(inst, config)
    solver.solve()
    result = solver.extract()
    assert result.diagnostics["n_variables"] == inst.n_edges + 1
    assert result.diagnostics["n_constraints"] == inst.n_papers + inst.n_reviewers
    if expected is None:
        assert result.status == "INFEASIBLE"
        assert result.assignment is None and result.objective is None
    else:
        assert result.status == "OPTIMAL"
        checked = validate(inst, result.assignment)
        assert checked.feasible
        assert checked.objective == result.objective == expected
        assert result.lower_bound == pytest.approx(expected, abs=1e-5)


def test_seeded_small_graphs(scip, config):
    rng = np.random.default_rng(10)
    for t in range(8):
        rows = [rng.choice(4, size=int(rng.integers(1, 5)), replace=False).tolist()
                for _ in range(3)]
        inst = ProblemInstance.from_candidates(f"random{t}", 4, 1, rows)
        solver = B01ILP()
        solver.build(inst, config)
        solver.solve()
        result = solver.extract()
        assert result.status == "OPTIMAL"
        assert validate(inst, result.assignment).objective == brute_force(inst)


def test_exhausted_budget_before_solve(scip, monkeypatch):
    import src.solvers.b01_ilp as module
    times = iter([0., 2.])
    monkeypatch.setattr(module, "perf_counter", lambda: next(times))
    solver = B01ILP()
    solver.build(ProblemInstance.from_candidates("toy", 1, 1, [[0]]), SolverConfig(42,1,1))
    solver.solve()
    result = solver.extract()
    assert result.status == "TIMEOUT"
    assert result.assignment is None
    assert result.diagnostics["stop_reason"] == "budget_exhausted_before_solve"
