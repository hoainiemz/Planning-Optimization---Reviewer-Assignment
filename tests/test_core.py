import numpy as np
import pytest
from src.core.instance import ProblemInstance, save_instance, load_instance
from src.core.validator import validate
from src.core.config import SolverConfig
from src.core.solution import SolverResult, SolverStatus
from src.solvers.base import BaseSolver
from src.solvers.registry import SolverRegistry
from src.datasets.base import BaseDatasetAdapter


@pytest.fixture
def toy():
    return ProblemInstance.from_candidates("toy", 5, 2, [[0, 1, 2], [1, 2, 3], [0, 3, 4]])


def test_csr(toy):
    assert toy.n_edges == 9
    np.testing.assert_array_equal(toy.paper_offsets, [0, 3, 6, 9])
    np.testing.assert_array_equal(toy.candidates(2), [0, 3, 4])
    with pytest.raises(IndexError): toy.candidates(-1)
    with pytest.raises(ValueError): toy.reviewer_indices[0] = 2


@pytest.mark.parametrize("offsets,indices", [([1, 2], [0, 1]), ([0, 3], [0, 1]), ([0, 2], [0, 0]), ([0, 2], [0, 5]), ([0, 2], [0., 1.]), ([0, 2.], [0, 1])])
def test_bad_csr(offsets, indices):
    with pytest.raises(ValueError):
        ProblemInstance("bad", 1, 5, 2, np.array(offsets), np.array(indices))


def test_infeasible_instance_is_retained():
    inst = ProblemInstance.from_candidates("impossible", 2, 2, [[], [0]])
    np.testing.assert_array_equal(inst.insufficient_candidate_papers(), [0, 1])
    assert not validate(inst, [[0, 1], [0, 1]]).feasible


def test_roundtrip(toy, tmp_path):
    save_instance(toy, tmp_path, {"dataset": "synthetic"})
    new = load_instance(tmp_path)
    assert new.instance_id == toy.instance_id and new.n_edges == toy.n_edges
    np.testing.assert_array_equal(new.paper_offsets, toy.paper_offsets)
    np.testing.assert_array_equal(new.reviewer_indices, toy.reviewer_indices)
    with pytest.raises(ValueError): save_instance(toy, tmp_path, {"n_edges": 99})


def test_valid_assignment(toy):
    result = validate(toy, [[0, 2], [1, 3], [3, 4]])
    assert result.feasible and result.objective == 2
    np.testing.assert_array_equal(result.workloads, [1, 1, 1, 2, 1])


@pytest.mark.parametrize("assignment", [None, [[0, 2]], [[0, 0], [1, 3], [3, 4]], [[0, 4], [1, 3], [3, 4]], [[-1, 2], [1, 3], [3, 4]], [[0, 5], [1, 3], [3, 4]], [[0., 2.], [1., 3.], [3., 4.]], [[0, 2], [1, 3], [3]], [[True, False], [True, False], [True, False]]])
def test_invalid_assignment(toy, assignment):
    result = validate(toy, assignment)
    assert not result.feasible and result.objective is None and result.errors


def test_topic14_example():
    # Course example uses 1-based IDs; convert to 0-based.
    inst = ProblemInstance.from_candidates("topic14", 3, 2, [[0,1,2], [0,1], [0,1,2], [0,1,2], [0,2]])
    result = validate(inst, [[0,1], [0,1], [2,0], [2,1], [2,0]])
    assert result.feasible and result.objective == 4
    assert result.objective == (5*2+3-1)//3


@pytest.mark.parametrize("kwargs", [{"seed": -1}, {"time_limit_sec": 0}, {"time_limit_sec": float('nan')}, {"num_threads": 0}])
def test_bad_config(kwargs):
    config = dict(seed=42, time_limit_sec=60, num_threads=1) | kwargs
    with pytest.raises(ValueError): SolverConfig(**config)


def test_registry_and_interface(toy):
    class FakeSolver(BaseSolver):
        def build(self, instance, config): self.instance = instance
        def solve(self): pass
        def extract(self): return SolverResult(np.array([[0,2],[1,3],[3,4]]), SolverStatus.FEASIBLE, 999, None)
    r = SolverRegistry()
    assert r.ids() == ()
    r.register("TEST", FakeSolver)
    assert r.ids() == ("TEST",)
    with pytest.raises(ValueError): r.register("TEST", FakeSolver)
    with pytest.raises(TypeError): r.register("BAD", object)
    s = r.create("TEST")
    s.build(toy, SolverConfig(42, 60, 1))
    s.solve()
    output = s.extract()
    assert output.status == "FEASIBLE"
    assert validate(toy, output.assignment).objective == 2  # ignores false reported objective
    with pytest.raises(TypeError): BaseDatasetAdapter()
