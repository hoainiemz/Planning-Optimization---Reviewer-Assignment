import json
import sys
from pathlib import Path
import numpy as np
import pytest
from src.core.instance import ProblemInstance, save_instance
from src.core.solution import SolverResult
from src.evaluation.metrics import evaluate, attach_references, structural_lower_bound
from src.evaluation.aggregate import summarize
from src.evaluation import runner
from src.evaluation.worker import sha256


@pytest.fixture
def instance():
    return ProblemInstance.from_candidates('toy', 3, 1, [[0,1],[0,1],[0,1]])


def test_metrics_and_capacity(instance):
    assert structural_lower_bound(instance) == 2
    r, _ = evaluate(instance, SolverResult(np.array([[0],[1],[0]]), 'OPTIMAL', 2, 2))
    assert r['metrics']['feasibility'] and r['metrics']['maximum_load'] == 2
    assert r['metrics']['optimality_gap_pct'] is None
    assert r['metrics']['gap_to_structural_lower_bound_pct'] == 0


@pytest.mark.parametrize('result', [SolverResult(np.array([[2],[1],[0]]),'OPTIMAL',2,2),
                                   SolverResult(np.array([[0],[1],[0]]),'OPTIMAL',3,3),
                                   SolverResult(None,'FEASIBLE',2,None),
                                   SolverResult(np.array([[0],[1],[0]]),'INFEASIBLE',None,None)])
def test_invalid_results(instance, result):
    r, _ = evaluate(instance, result)
    assert r['status'] == 'ERROR' and not r['metrics']['feasibility']
    assert r['metrics']['maximum_load'] is None


def test_feasible_slack_and_timeout_incumbent(instance):
    a = np.array([[0],[1],[0]])
    for status in ('FEASIBLE','TIMEOUT'):
        r, _ = evaluate(instance, SolverResult(a,status,3,2))
        assert r['status'] == status and r['metrics']['maximum_load'] == 2


def _record(instance, solver, status, assignment, objective, bound):
    r, _ = evaluate(instance, SolverResult(assignment,status,objective,bound))
    r.update(instance_id='toy', solver_id=solver, run_id=solver, instance_npz_sha256='test',
             timing={'build_sec':.1,'solve_sec':.1,'extract_sec':.1})
    r['metrics'].update(runtime_sec=.3,peak_memory_mb=30)
    return r


def test_reference_and_summary(instance):
    a = np.array([[0],[1],[0]])
    b = np.array([[0],[0],[0]])
    good = _record(instance,'B01','FEASIBLE',b,3,2)
    bad = _record(instance,'B01','TIMEOUT',None,None,None)
    ref = _record(instance,'B10','OPTIMAL',a,2,2)
    assert attach_references([good,bad]) == {}
    assert good['metrics']['optimality_gap_pct'] is None
    assert attach_references([good,bad,ref])['toy']['optimal_load'] == 2
    assert good['metrics']['optimality_gap_pct'] == 50
    s = summarize([good,bad])[0]
    assert s['feasible_rate'] == .5 and s['maximum_load_mean'] == 3
    assert s['maximum_load_n'] == 1 and s['runtime_sec_n'] == 2
    assert s['n_timeout'] == 1


FAKE = '''
import numpy as np, sys, time
from src.solvers.base import BaseSolver
from src.core.solution import SolverResult
from src.solvers.registry import registry
from src.evaluation.worker import run
class Fake(BaseSolver):
    def build(self, instance, config):
        self.mode = config.params.get('mode','ok')
    def solve(self):
        if self.mode == 'slow': time.sleep(10)
        if self.mode == 'error': raise RuntimeError('intentional failure')
    def extract(self):
        return SolverResult(np.array([[0],[1],[0]]),'OPTIMAL',2,2)
registry.register('FAKE',Fake)
run(sys.argv[1])
'''


@pytest.mark.parametrize('mode, expected', [('ok','OPTIMAL'),('slow','TIMEOUT'),('error','ERROR')])
def test_isolated_worker(tmp_path, monkeypatch, instance, mode, expected):
    data = tmp_path/'instance'
    save_instance(instance,data)
    config = dict(seed=42,time_limit_sec=.15 if mode=='slow' else 5,num_threads=1,params={'mode':mode})
    req = dict(run_id='r1',instance_id='toy',instance_npz_sha256=sha256(data/'instance.npz'),
               instance_dir=str(data),solver_id='FAKE',seed=42,repeat=1,config=config)
    monkeypatch.setattr(runner,'worker_command',lambda directory:[sys.executable,'-c',FAKE,str(directory)])
    output=tmp_path/'run'
    r=runner.run_one(output,req)
    assert r['status']==expected
    assert json.loads((output/'result.json').read_text())['status']==expected
    assert (output/'solver.log').exists()
    if mode=='ok':
        assert r['metrics']['feasibility']
        assert r['metrics']['peak_memory_mb']>0
        assert r['metrics']['runtime_sec']==sum(r['timing'].values())
        assert (output/'assignment.npy').exists()
    else:
        assert not r['metrics']['feasibility']
        assert r['metrics']['runtime_sec'] is None
        assert not (output/'assignment.npy').exists()


def test_end_to_end_csv(tmp_path, monkeypatch, instance):
    import yaml
    from src.solvers.base import BaseSolver
    class Fake(BaseSolver):
        def build(self, instance, config): pass
        def solve(self): pass
        def extract(self): pass
    monkeypatch.setattr(runner.registry,'_solvers',{'FAKE':Fake})
    monkeypatch.setattr(runner,'worker_command',lambda directory:[sys.executable,'-c',FAKE,str(directory)])
    data=tmp_path/'instance'
    save_instance(instance,data)
    config=tmp_path/'exp.yaml'
    config.write_text(yaml.safe_dump(dict(experiment_id='test',instances=[str(data)],time_limit_sec=5,num_threads=1,solvers=[dict(solver_id='FAKE',seeds=[42],repeats=2)])))
    output, records=runner.run_experiment(config,tmp_path/'out')
    assert len(records)==2 and all(r['status']=='OPTIMAL' for r in records)
    assert len({r['run_id'] for r in records})==2
    for name in ['experiment_config.yaml','environment.json','reference_optima.json','raw_results.csv','summary.csv','summary.md']:
        assert (output/name).is_file()
    assert json.loads((output/'reference_optima.json').read_text())=={}
    assert summarize(records)[0]['feasible_rate']==1


def test_real_b01_worker(tmp_path, instance):
    pytest.importorskip('ortools.linear_solver.pywraplp')
    from ortools.linear_solver import pywraplp
    if pywraplp.Solver.CreateSolver('SCIP') is None:
        pytest.skip('SCIP backend unavailable')
    data = tmp_path/'instance'
    save_instance(instance,data)
    config = dict(seed=42,time_limit_sec=10,num_threads=1,params={})
    request = dict(run_id='real',instance_id='toy',instance_npz_sha256=sha256(data/'instance.npz'),
                   instance_dir=str(data),solver_id='B01',seed=42,repeat=1,config=config)
    r = runner.run_one(tmp_path/'run',request)
    assert r['status']=='OPTIMAL'
    assert r['metrics']['maximum_load']==2
    assert r['metrics']['feasibility']
    assert r['metrics']['peak_memory_mb']>0
