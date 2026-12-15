"""Sequential experiment runner with isolated subprocesses and external watchdog."""
import importlib.metadata
import json
import os
import platform
import re
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, sleep

import psutil
import yaml
from src.core.config import SolverConfig, load_yaml
from src.core.instance import load_instance
from src.solvers.registry import registry
from src.evaluation.worker import write_json, sha256
from src.evaluation.profiler import sample_tree
from src.evaluation.metrics import attach_references
from src.evaluation.aggregate import export_tables
from src.evaluation.benchmark_policy import filter_benchmark_solvers

POLL_SEC = 0.01
AUX_TIMEOUT_SEC = 120


def _safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError(f'unsafe identifier: {value!r}')
    return value


def worker_command(directory):
    return [sys.executable, '-m', 'src.evaluation.worker', str(directory.resolve())]


def _terminate(proc):
    # Linux/macOS: kill toàn process group. Windows: kill cây process đã quan sát.
    if os.name == 'posix':
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        try:
            children = psutil.Process(proc.pid).children(recursive=True)
        except psutil.Error:
            children = []
        for child in reversed(children):
            try:
                child.kill()
            except psutil.Error:
                pass
        if proc.poll() is None:
            proc.kill()
    proc.wait(timeout=10)


def _failure(request, status, reason, elapsed=None, sampled_root=None):
    rec = {k: request[k] for k in ('run_id', 'instance_id', 'instance_npz_sha256', 'solver_id', 'seed', 'repeat', 'config')}
    return dict(rec, run_type='isolated_benchmark', status=status, solver_status=None,
                solver_objective=None, lower_bound=None, error=reason,
                timing=dict(build_sec=None, solve_sec=None, extract_sec=None),
                watchdog_elapsed_sec=elapsed, peak_memory_method=None,
                validation_errors=[], metrics=dict(feasibility=False, maximum_load=None,
                    optimality_gap_pct=None, runtime_sec=None, peak_memory_mb=None),
                sampled_worker_peak_mib=sampled_root)


def run_one(directory, request):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / 'request.json', request)
    # Cố định số thread của BLAS/native runtime trước khi import NumPy trong worker.
    env = os.environ.copy()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env[name] = str(request['config']['num_threads'])
    env['PYTHONHASHSEED'] = str(request['seed'] % (2**32))
    start = None
    done_at = None
    root_max = tree_max = None
    children_seen = False
    failure = None
    timed_out = False
    with (directory / 'solver.log').open('w', encoding='utf-8') as log:
        proc = subprocess.Popen(worker_command(directory), stdout=log, stderr=subprocess.STDOUT,
                                env=env, start_new_session=(os.name == 'posix'))
        startup = monotonic()
        try:
            while True:
                now = monotonic()
                if start is None and (directory / 'ready.json').exists():
                    # Đồng hồ watchdog chỉ bắt đầu sau khi worker load xong instance.
                    start = monotonic()
                    (directory / 'go').touch()
                if start is not None and done_at is None:
                    root, tree, children = sample_tree(proc.pid)
                    if root is not None:
                        root_max = max(root_max or 0, root)
                    if tree is not None:
                        tree_max = max(tree_max or 0, tree)
                    children_seen |= children
                    if (directory / 'phase_done.json').exists():
                        done_at = monotonic()
                    elif now - start >= request['config']['time_limit_sec']:
                        timed_out = True
                        failure = 'hard watchdog: timed phase exceeded budget; no completed extraction'
                        _terminate(proc)
                        break
                if proc.poll() is not None:
                    break
                if start is None and now - startup >= AUX_TIMEOUT_SEC:
                    failure = 'worker startup/data loading timeout (outside solver budget)'
                elif done_at is not None and now - done_at >= AUX_TIMEOUT_SEC:
                    failure = 'worker validation/output timeout (outside solver budget)'
                if failure:
                    _terminate(proc)
                    break
                sleep(POLL_SEC)
        except BaseException:
            _terminate(proc)
            raise
    elapsed = monotonic() - start if start is not None else None
    result_path = directory / 'result.json'
    if failure or proc.returncode != 0 or not result_path.exists():
        record = _failure(request, 'TIMEOUT' if timed_out else 'ERROR',
                          failure or f'worker exited with code {proc.returncode}; result missing or untrusted', elapsed, root_max)
    else:
        try:
            record = json.loads(result_path.read_text(encoding='utf-8'))
            if any(record.get(k) != request[k] for k in ('run_id', 'instance_id', 'instance_npz_sha256', 'solver_id', 'seed', 'repeat', 'config')):
                raise ValueError('worker result identity mismatch')
        except (ValueError, OSError) as exc:
            record = _failure(request, 'ERROR', f'invalid worker result: {exc}', elapsed, root_max)
        runtime = record['metrics']['runtime_sec']
        if runtime is not None and runtime > request['config']['time_limit_sec']:
            # Worker có thể hoàn thành giữa hai lần poll. Không tính nghiệm đến muộn
            # vào quality benchmark; lưu file gốc phục vụ phân tích/debug.
            write_json(directory / 'late_result.json', record)
            record = _failure(request, 'TIMEOUT', 'completed timed phases exceeded budget', elapsed, root_max)
            record['late_runtime_sec'] = runtime
    ready = directory / 'ready.json'
    if ready.exists() and record.get('baseline_rss_mib') is None:
        record['baseline_rss_mib'] = json.loads(ready.read_text(encoding='utf-8'))['baseline_rss_mib']
    record.update(worker_pid=proc.pid, worker_returncode=proc.returncode,
                  sampled_worker_peak_mib=root_max, sampled_tree_peak_mib=tree_max,
                  child_process_observed=children_seen, tree_sample_interval_sec=POLL_SEC)
    write_json(result_path, record)
    return record


def _environment():
    packages = {}
    for name in ('numpy', 'scipy', 'ortools', 'psutil', 'PyYAML', 'pandas'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    def git(*args):
        try:
            return subprocess.check_output(['git', *args], stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                machine=platform.machine(), processor=platform.processor(),
                cpu_logical=psutil.cpu_count(), cpu_physical=psutil.cpu_count(logical=False),
                ram_mib=psutil.virtual_memory().total / 2**20, packages=packages,
                git_commit=git('rev-parse', 'HEAD'), git_status=git('status', '--porcelain'),
                memory_unit='MiB', watchdog_poll_sec=POLL_SEC,
                auxiliary_timeout_sec=AUX_TIMEOUT_SEC, run_policy='sequential fresh subprocesses')


def run_experiment(config_path, output_dir=None):
    config_path = Path(config_path)
    settings = load_yaml(config_path)
    # Loại hai baseline ngay trước lập lịch, kể cả YAML cũ hoặc real-world.
    settings['solvers'], skipped = filter_benchmark_solvers(settings['solvers'])
    if not settings['solvers']:
        raise ValueError('No active solvers remain after benchmark policy (B02/B03 excluded)')
    if skipped:
        print(f'Benchmark policy: skipped {", ".join(skipped)} (not evaluated)', flush=True)
    name = _safe_id(settings['experiment_id'])
    # Validate toàn bộ config và checksum trước khi bắt đầu bất kỳ run nào.
    instances = []
    seen = set()
    for item in settings['instances']:
        path = Path(item).resolve()
        instance = load_instance(path)
        _safe_id(instance.instance_id)
        if instance.instance_id in seen:
            raise ValueError('duplicate instance ID')
        seen.add(instance.instance_id)
        checksum = sha256(path / 'instance.npz')
        meta = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
        if meta.get('instance_npz_sha256', checksum) != checksum:
            raise ValueError(f'instance checksum mismatch: {path}')
        instances.append((instance.instance_id, str(path), checksum))
    jobs = []
    seen = set()
    for item in settings['solvers']:
        solver_id = _safe_id(item['solver_id'])
        if solver_id not in registry.ids() or solver_id in seen:
            raise ValueError(f'unknown or duplicate solver: {solver_id}')
        seen.add(solver_id)
        seeds = item['seeds']
        repeats = item.get('repeats', 1)
        if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds):
            raise ValueError('seeds must be a nonempty list of distinct integers')
        if type(repeats) is not int or repeats < 1:
            raise ValueError('repeats must be a positive integer')
        for seed in seeds:
            cfg = dict(seed=seed, time_limit_sec=item.get('time_limit_sec', settings['time_limit_sec']),
                       num_threads=item.get('num_threads', settings['num_threads']), params=item.get('params', {}))
            SolverConfig(**cfg)
            for repeat in range(1, repeats + 1):
                jobs.append((solver_id, cfg, repeat))
    if not instances or not jobs:
        raise ValueError('experiment must have instances and runs')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = Path(output_dir or Path('results') / name / stamp).resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Lưu cấu hình thực chạy, đồng thời giữ bản gốc nếu đã áp dụng bộ lọc.
    if skipped:
        (output / 'requested_experiment_config.yaml').write_bytes(config_path.read_bytes())
        (output / 'experiment_config.yaml').write_text(
            yaml.safe_dump(settings, sort_keys=False, allow_unicode=True), encoding='utf-8')
        write_json(output / 'benchmark_policy.json', dict(exclusion_rule='unconditional',
                   skipped_requested_solvers=skipped))
    else:
        (output / 'experiment_config.yaml').write_bytes(config_path.read_bytes())
    write_json(output / 'environment.json', _environment())
    records = []
    total = len(instances)*len(jobs)
    for instance_id, path, checksum in instances:
        for solver_id, cfg, repeat in jobs:
            run_id = f'{instance_id}/{solver_id}/seed_{cfg["seed"]}_rep_{repeat:03d}'
            request = dict(run_id=run_id, instance_id=instance_id, instance_dir=path,
                           instance_npz_sha256=checksum, solver_id=solver_id, seed=cfg['seed'],
                           repeat=repeat, config=cfg)
            r = run_one(output / 'runs' / run_id, request)
            records.append(r)
            print(f'[{len(records)}/{total}] {run_id}: {r["status"]} | load={r["metrics"]["maximum_load"]} | runtime={r["metrics"]["runtime_sec"]}', flush=True)
            # Cập nhật bảng tạm sau mỗi run, kể cả khi run sau lỗi.
            export_tables(output, records)
    refs = attach_references(records)
    write_json(output / 'reference_optima.json', refs)
    for r in records:
        write_json(output / 'runs' / r['run_id'] / 'result.json', r)
    export_tables(output, records)
    print(f'Output: {output}', flush=True)
    return output, records
