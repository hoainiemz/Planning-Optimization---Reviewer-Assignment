"""Independent validation, exhaustive oracle and native integration for B02–B09."""
from itertools import combinations, product
import json
import numpy as np
import pytest
import yaml
from src.core.config import SolverConfig
from src.core.instance import ProblemInstance, save_instance
from src.core.validator import validate
from src.solvers.registry import registry
from src.solvers._assignment_search import AssignmentState, undo
from src.solvers.b05_local_search import reducing_path
from src.solvers.b08_vns import neighbor
from src.solvers.b09_lp_recovery import weighted_lower_bound
from src.evaluation.runner import run_experiment
from src.evaluation.metrics import evaluate

PYTHON_IDS = ['B03','B04','B05','B06','B07','B08']
NEW_IDS = ['B02',*PYTHON_IDS,'B09']
FAST = {'B06': {'max_iterations': 12, 'neighborhood_size': 8},
        'B07': {'initial_temperature':.2,'temperature_step':.1,'attempts_per_assignment':1},
        'B08': {'max_no_improve':2,'neighborhood_samples':4}}


def oracle(inst):
    rows = [list(combinations(inst.candidates(i),inst.reviews_per_paper)) for i in range(inst.n_papers)]
    return min((int(np.bincount(np.asarray(a).ravel(),minlength=inst.n_reviewers).max())
                for a in product(*rows)),default=None)


def run(sid,inst,params=None,seed=42,sec=5):
    s=registry.create(sid)
    s.build(inst,SolverConfig(seed,sec,1,FAST.get(sid,{}) if params is None else params))
    s.solve()
    return s.extract()


def native(sid):
    if sid=='B02':
        pytest.importorskip('ortools.sat.python.cp_model',reason='OR-Tools CP-SAT unavailable')
    if sid=='B09':
        api=pytest.importorskip('ortools.linear_solver.pywraplp',reason='OR-Tools GLOP unavailable')
        if api.Solver.CreateSolver('GLOP') is None:
            pytest.skip('GLOP backend unavailable')


def test_registry_all():
    assert registry.ids()==tuple(f'B{i:02d}' for i in range(1,11))


@pytest.mark.parametrize('sid',NEW_IDS)
def test_lifecycle(sid):
    solver=registry.create(sid)
    with pytest.raises(RuntimeError): solver.solve()
    with pytest.raises(RuntimeError): solver.extract()


@pytest.mark.parametrize('sid',NEW_IDS)
def test_impossible(sid):
    inst=ProblemInstance.from_candidates('short',3,2,[[0],[0,1,2]])
    r=run(sid,inst)
    assert r.status=='INFEASIBLE' and r.assignment is None


@pytest.mark.parametrize('sid',NEW_IDS)
@pytest.mark.parametrize('m,b,rows',[(4,2,[[0,1,2],[1,2,3],[0,2,3]]),(4,1,[[0],[0],[0]]),(5,2,[[0,1],[0,1],[0,1,2],[0,1,2]])])
def test_validity_and_objective(sid,m,b,rows):
    native(sid)
    inst=ProblemInstance.from_candidates('small',m,b,rows)
    r=run(sid,inst);v=validate(inst,r.assignment);optimum=oracle(inst)
    assert v.feasible and r.objective==v.objective
    assert r.lower_bound<=optimum<=r.objective
    assert evaluate(inst,r)[0]['status']!='ERROR'
    if sid in ('B02','B03','B09') or r.status=='OPTIMAL':
        assert r.objective==optimum
    if sid in ('B02','B03','B09'):
        assert r.status=='OPTIMAL'


@pytest.mark.parametrize('sid',NEW_IDS)
def test_random_small_oracle(sid):
    native(sid)
    rng=np.random.default_rng(77)
    for k in range(12):
        b=1+k%2
        rows=[rng.choice(4,int(rng.integers(b,5)),replace=False).tolist() for _ in range(4)]
        inst=ProblemInstance.from_candidates('random',4,b,rows)
        r=run(sid,inst);v=validate(inst,r.assignment);opt=oracle(inst)
        assert v.feasible and v.objective==r.objective
        assert r.lower_bound<=opt<=r.objective
        if sid in ('B02','B03','B09') or r.status=='OPTIMAL':
            assert r.objective==opt


@pytest.mark.parametrize('sid',['B06','B07','B08'])
def test_repeat_seed(sid):
    inst=ProblemInstance.from_candidates('seed',5,2,[[0,1,2],[0,1,2],[1,2,3],[0,2,3]])
    a,b=run(sid,inst),run(sid,inst)
    assert np.array_equal(a.assignment,b.assignment)
    assert a.objective==b.objective


@pytest.mark.parametrize('sid',PYTHON_IDS)
def test_budget_before_search(sid):
    inst=ProblemInstance.from_candidates('toy',3,1,[[0,1,2]]*4)
    r=run(sid,inst,sec=1e-9)
    assert r.status=='TIMEOUT' and r.assignment is None


def test_b03_timeout_preserves_incumbent(monkeypatch):
    inst=ProblemInstance.from_candidates('hard',4,1,[[0,1]]*6)
    solver=registry.create('B03');solver.build(inst,SolverConfig(42,10,1))
    calls=iter([False]*7+[True]*100)
    monkeypatch.setattr(solver,'expired',lambda: next(calls))
    solver.solve();r=solver.extract()
    assert r.status=='TIMEOUT' and validate(inst,r.assignment).feasible
    assert r.lower_bound==2 and r.objective==3


def test_alternating_path_multi_step():
    inst=ProblemInstance.from_candidates('path',3,1,[[0,1],[0],[0],[1,2],[1]])
    solver=registry.create('B05');solver.build(inst,SolverConfig(42,10,1))
    state=AssignmentState([[0],[0],[0],[1],[1]],3)
    moves,complete=reducing_path(solver,state)
    assert complete and len(moves)==2
    before=state.score(); predicted=state.preview(moves);state.apply(moves)
    assert state.score()==predicted and state.score()<before
    assert validate(inst,state.array()).feasible
    undo(state,moves);assert state.score()==before


def test_vns_neighborhood_validity():
    inst=ProblemInstance.from_candidates('dense',5,2,[[0,1,2,3,4]]*8)
    s=registry.create('B08');s.build(inst,SolverConfig(42,10,1))
    state=AssignmentState([[0,1],[0,1],[0,2],[1,2],[2,3],[2,3],[3,4],[0,4]],5)
    for k in range(1,6):
        count=0
        for _ in range(50):
            moves=neighbor(s,state,k)
            if not moves:continue
            count+=1
            trial=state.copy();expected=trial.preview(moves);trial.apply(moves)
            v=validate(inst,trial.array())
            assert v.feasible and trial.score()==expected
            assert trial.loads==v.workloads.tolist()
            assert trial.squares==sum(w*w for w in trial.loads)
            if k==5:assert trial.loads[moves[0][1]]==0
        assert count>0


def test_dual_certificate_against_oracle():
    rng=np.random.default_rng(42)
    for _ in range(25):
        rows=[rng.choice(4,3,replace=False).tolist() for _ in range(4)]
        inst=ProblemInstance.from_candidates('cert',4,2,rows)
        cert,num,den=weighted_lower_bound(rows,2,rng.uniform(-1,2,4))
        assert den>0 and cert==(num+den-1)//den<=oracle(inst)
    assert weighted_lower_bound([[0,1]]*5,1,[.5,.5,0])[0]==3


def test_lp_certificate_scipy_independent():
    # HiGHS chỉ làm oracle test, không phải backend B09.
    from scipy.optimize import linprog
    rng=np.random.default_rng(11)
    for _ in range(15):
        rows=[rng.choice(4,int(rng.integers(2,5)),replace=False).tolist() for _ in range(4)]
        inst=ProblemInstance.from_candidates('lp',4,2,rows)
        edges=[(i,j) for i,row in enumerate(rows) for j in row]
        e=len(edges);aeq=np.zeros((4,e+1));aub=np.zeros((4,e+1));aub[:,-1]=-1
        for k,(i,j) in enumerate(edges):aeq[i,k]=1;aub[j,k]=1
        c=np.zeros(e+1);c[-1]=1
        kw=dict(A_eq=aeq,b_eq=np.full(4,2),A_ub=aub,b_ub=np.zeros(4),method='highs-ds')
        lp=linprog(c,bounds=[(0,1)]*e+[(0,4)],**kw)
        assert lp.success
        lb,_,_=weighted_lower_bound(rows,2,-lp.ineqlin.marginals)
        z=oracle(inst);assert lb==z
        recovery=linprog(c,bounds=[(0,1)]*e+[(z,z)],**kw)
        assert recovery.success and np.allclose(recovery.x[:-1],np.round(recovery.x[:-1]))


def test_python_baselines_in_real_worker(tmp_path):
    inst=ProblemInstance.from_candidates('toy',4,2,[[0,1,2],[1,2,3],[0,2,3]])
    data=tmp_path/'data';save_instance(inst,data)
    cfg=tmp_path/'exp.yaml'
    cfg.write_text(yaml.safe_dump(dict(experiment_id='test_new',instances=[str(data)],time_limit_sec=5,num_threads=1,solvers=[dict(solver_id=s,seeds=[42],repeats=1,params=FAST.get(s,{})) for s in PYTHON_IDS])))
    out,records=run_experiment(cfg,tmp_path/'out')
    assert len(records)==6 and all(r['metrics']['feasibility'] for r in records)
    assert all(r['metrics']['runtime_sec']>0 and r['metrics']['peak_memory_mb']>0 for r in records)
    assert all(r['metrics']['optimality_gap_pct'] is None for r in records)
    assert (out/'summary.csv').is_file()


def test_all_ten_native_in_real_worker(tmp_path):
    native('B02');native('B09');pytest.importorskip('ortools.graph.python.max_flow')
    from ortools.linear_solver import pywraplp
    if pywraplp.Solver.CreateSolver('SCIP') is None:pytest.skip('SCIP unavailable')
    inst=ProblemInstance.from_candidates('toy',4,2,[[0,1,2],[1,2,3],[0,2,3]])
    data=tmp_path/'data';save_instance(inst,data)
    cfg=tmp_path/'exp.yaml'
    cfg.write_text(yaml.safe_dump(dict(experiment_id='all_ten',instances=[str(data)],time_limit_sec=5,num_threads=1,solvers=[dict(solver_id=s,seeds=[42],repeats=1,params=FAST.get(s,{})) for s in registry.ids()])))
    out,records=run_experiment(cfg,tmp_path/'out')
    assert len(records)==10 and all(r['metrics']['feasibility'] for r in records)
    assert all(r['metrics']['optimality_gap_pct']>=0 for r in records)
    assert json.loads((out/'reference_optima.json').read_text())['toy']['optimal_load']==oracle(inst)
