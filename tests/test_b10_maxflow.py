"""Independent brute force and real OR-Tools integration when installed."""
from itertools import combinations, product
import json
import numpy as np
import pytest
from src.core.config import SolverConfig
from src.core.instance import ProblemInstance, save_instance
from src.core.validator import validate
from src.solvers import b10_maxflow as module
from src.solvers.registry import registry
from src.evaluation.runner import run_experiment


class ScipyFlowTestDouble:
    """Test-only implementation of the required SimpleMaxFlow API via SciPy."""
    OPTIMAL = 0
    def add_arcs_with_capacity(self, tails, heads, capacities):
        self.tails, self.heads, self.cap = tails.copy(), heads.copy(), capacities.copy()
        return np.arange(len(tails), dtype=np.int32)
    def set_arcs_capacity(self, arcs, capacities):
        self.cap[arcs] = capacities
    def solve(self, source, sink):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import maximum_flow
        matrix = csr_matrix((self.cap, (self.tails, self.heads)), shape=(sink+1,sink+1))
        self.result = maximum_flow(matrix, source, sink)
        return self.OPTIMAL
    def optimal_flow(self):
        return self.result.flow_value
    def flows(self, arcs):
        return np.asarray(self.result.flow.tocsr()[self.tails[arcs], self.heads[arcs]]).ravel()


def brute_force(inst):
    options = [list(combinations(inst.candidates(i), inst.reviews_per_paper)) for i in range(inst.n_papers)]
    return min((validate(inst, np.asarray(a, dtype=np.int64)).objective for a in product(*options)), default=None)


@pytest.fixture(params=['scipy_double', 'ortools'])
def backend(request, monkeypatch):
    if request.param == 'scipy_double':
        monkeypatch.setattr(module, '_new_flow', ScipyFlowTestDouble)
    else:
        pytest.importorskip('ortools.graph.python.max_flow', reason='OR-Tools missing')


def test_registry_and_lifecycle():
    solver = registry.create('B10')
    assert isinstance(solver, module.B10MaxFlow)
    with pytest.raises(RuntimeError): solver.solve()
    with pytest.raises(RuntimeError): solver.extract()


@pytest.mark.parametrize('m,b,rows', [
    (5,2,[[0,1,2],[1,2,3],[0,3,4]]),
    (3,2,[[0,1,2],[0,1],[0,1,2],[0,1,2],[0,2]]),
    (4,1,[[0],[0],[0]]),
    (5,1,[[0]]),
    (3,2,[[0],[0,1]]),
    (2,1,[[],[0]]),
    (3,2,[[0,1],[0,1],[0,1],[0,1],[0,1],[0,1],[0,1],[0,1]]),
])
def test_exact_against_brute_force(backend,m,b,rows):
    inst=ProblemInstance.from_candidates('toy',m,b,rows)
    expected=brute_force(inst)
    s=registry.create('B10'); s.build(inst,SolverConfig(42,10,1)); s.solve(); r=s.extract()
    assert r.diagnostics['n_nodes']==inst.n_papers+m+2
    assert r.diagnostics['n_arcs']==inst.n_papers+inst.n_edges+m
    if expected is None:
        assert r.status=='INFEASIBLE' and r.assignment is None
    else:
        v=validate(inst,r.assignment)
        assert r.status=='OPTIMAL' and v.feasible
        assert v.objective==r.objective==r.lower_bound==expected
        assert r.diagnostics['best_feasible_k']==expected
        if expected > (inst.n_papers*b+m-1)//m:
            assert any(p['k']==expected-1 and not p['feasible'] for p in r.diagnostics['probes'])


def test_random_graphs(backend):
    rng=np.random.default_rng(15)
    for i in range(20):
        rows=[rng.choice(4,int(rng.integers(0,5)),replace=False).tolist() for _ in range(4)]
        inst=ProblemInstance.from_candidates(str(i),4,2,rows)
        s=registry.create('B10'); s.build(inst,SolverConfig(42,10,1)); s.solve(); r=s.extract()
        expected=brute_force(inst)
        if expected is None:
            assert r.status=='INFEASIBLE'
        else:
            assert r.status=='OPTIMAL' and validate(inst,r.assignment).objective==expected==r.lower_bound


def test_timeout_with_incumbent(monkeypatch):
    monkeypatch.setattr(module,'_new_flow',ScipyFlowTestDouble)
    times=iter([0.,0.,2.])
    monkeypatch.setattr(module,'perf_counter',lambda: next(times))
    inst=ProblemInstance.from_candidates('toy',2,1,[[0,1]]*4)
    s=registry.create('B10'); s.build(inst,SolverConfig(42,1,1)); s.solve(); r=s.extract()
    assert r.status=='TIMEOUT' and validate(inst,r.assignment).feasible
    assert r.lower_bound<=r.objective<=3


def test_timeout_before_probe(monkeypatch):
    monkeypatch.setattr(module,'_new_flow',ScipyFlowTestDouble)
    times=iter([0.,2.]); monkeypatch.setattr(module,'perf_counter',lambda: next(times))
    inst=ProblemInstance.from_candidates('toy',2,1,[[0,1]]*4)
    s=registry.create('B10'); s.build(inst,SolverConfig(42,1,1)); s.solve(); r=s.extract()
    assert r.status=='TIMEOUT' and r.assignment is None and r.lower_bound==2


def test_backend_error_not_infeasible(monkeypatch):
    class Failed(ScipyFlowTestDouble):
        def solve(self,source,sink): return 99
    monkeypatch.setattr(module,'_new_flow',Failed)
    inst=ProblemInstance.from_candidates('toy',2,1,[[0,1]])
    s=registry.create('B10'); s.build(inst,SolverConfig(42,10,1)); s.solve(); r=s.extract()
    assert r.status=='ERROR' and r.assignment is None


def test_real_reference_in_engine(tmp_path):
    pytest.importorskip('ortools.graph.python.max_flow', reason='OR-Tools missing')
    from ortools.linear_solver import pywraplp
    if pywraplp.Solver.CreateSolver('SCIP') is None: pytest.skip('SCIP missing')
    import yaml
    inst=ProblemInstance.from_candidates('toy',3,1,[[0,1],[0,1],[0,1]])
    save_instance(inst,tmp_path/'data')
    cfg=tmp_path/'exp.yaml'
    cfg.write_text(yaml.safe_dump(dict(experiment_id='ref',instances=[str(tmp_path/'data')],time_limit_sec=10,num_threads=1,solvers=[dict(solver_id=x,seeds=[42],repeats=1) for x in ['B01','B10']])))
    out,records=run_experiment(cfg,tmp_path/'out')
    assert all(r['status']=='OPTIMAL' and r['metrics']['optimality_gap_pct']==0 for r in records)
    assert json.loads((out/'reference_optima.json').read_text())['toy']['optimal_load']==2
