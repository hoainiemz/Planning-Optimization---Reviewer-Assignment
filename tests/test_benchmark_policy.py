"""Kiểm tra việc lọc lịch chạy, không khởi động solver thật."""
import json
import pytest
import yaml
from src.core.instance import ProblemInstance, save_instance
from src.evaluation import runner
from src.evaluation.benchmark_policy import filter_benchmark_solvers


def test_filter_preserves_config():
    rows = [dict(solver_id=f'B{i:02d}', seeds=[42], repeats=5, params={}) for i in range(1,11)]
    kept, skipped = filter_benchmark_solvers(rows)
    assert skipped == ['B02','B03']
    assert len(rows) == 10 and len(kept) == 8
    assert kept == [rows[0], *rows[3:]]
    assert filter_benchmark_solvers(kept) == (kept, [])


def test_old_yaml_dispatch(tmp_path, monkeypatch):
    # Chỉ giả lập tác vụ để kiểm tra lịch và snapshot, không gọi worker/solver.
    data = tmp_path/'instance'
    save_instance(ProblemInstance.from_candidates('toy', 3, 1, [[0,1],[0,1],[0,1]]), data)
    config = tmp_path/'old.yaml'
    settings = dict(experiment_id='old', instances=[str(data)], time_limit_sec=180,
                    num_threads=1, solvers=[dict(solver_id=f'B{i:02d}',seeds=[42],repeats=5) for i in range(1,11)])
    config.write_text(yaml.safe_dump(settings),encoding='utf-8')
    def fake_run(directory, request):
        directory.mkdir(parents=True)
        return runner._failure(request, 'TIMEOUT', 'mock only')
    monkeypatch.setattr(runner,'run_one',fake_run)
    monkeypatch.setattr(runner,'export_tables',lambda *a: None)
    monkeypatch.setattr(runner,'_environment',lambda: {})
    output, records = runner.run_experiment(config,tmp_path/'out')
    assert len(records)==40
    assert {r['solver_id'] for r in records} == {'B01','B04','B05','B06','B07','B08','B09','B10'}
    assert yaml.safe_load((output/'requested_experiment_config.yaml').read_text())==settings
    effective = yaml.safe_load((output/'experiment_config.yaml').read_text())
    assert effective['solvers']==filter_benchmark_solvers(settings['solvers'])[0]
    assert json.loads((output/'benchmark_policy.json').read_text())['skipped_requested_solvers']==['B02','B03']
    assert config.exists() and yaml.safe_load(config.read_text())==settings


def test_only_excluded_fails_before_loading(tmp_path):
    config=tmp_path/'only.yaml'
    config.write_text(yaml.safe_dump(dict(solvers=[dict(solver_id='B02'),dict(solver_id='B03')])))
    with pytest.raises(ValueError,match='No active solvers'):
        runner.run_experiment(config,tmp_path/'out')
    assert not (tmp_path/'out').exists()
