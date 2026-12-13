"""One fresh Python process per run. Internal entry point, not a user CLI."""
import hashlib
import json
import sys
import traceback
from pathlib import Path
from time import perf_counter_ns, sleep

import numpy as np
from src.core.config import SolverConfig
from src.core.instance import load_instance
from src.solvers.registry import registry
from src.evaluation.metrics import evaluate
from src.evaluation.profiler import baseline_rss, peak_rss


def write_json(path, value):
    # Atomic replacement: runner không bao giờ đọc JSON đang ghi dở.
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def run(directory):
    directory = Path(directory)
    request = json.loads((directory / 'request.json').read_text(encoding='utf-8'))
    record = {k: request[k] for k in ('run_id', 'instance_id', 'instance_npz_sha256', 'solver_id', 'seed', 'repeat', 'config')}
    record['run_type'] = 'isolated_benchmark'
    timing = dict(build_sec=None, solve_sec=None, extract_sec=None)
    record['timing'] = timing
    baseline = None
    peak, method = None, None
    started = False
    try:
        # Chuẩn bị dữ liệu và kiểm tra checksum ngoài runtime solver.
        path = Path(request['instance_dir'])
        if sha256(path / 'instance.npz') != request['instance_npz_sha256']:
            raise ValueError('instance checksum changed')
        instance = load_instance(path)
        if instance.instance_id != request['instance_id']:
            raise ValueError('instance ID changed')
        config = SolverConfig(**request['config'])
        baseline = baseline_rss()
        write_json(directory / 'ready.json', {'baseline_rss_mib': baseline})
        # Runner cho phép bắt đầu sau khi đã load instance.
        while not (directory / 'go').exists():
            sleep(0.002)
        started = True
        # Đo ba pha theo chuẩn. Khởi tạo solver cũng thuộc build.
        t = perf_counter_ns()
        solver = registry.create(request['solver_id'])
        solver.build(instance, config)
        timing['build_sec'] = (perf_counter_ns() - t) / 1e9
        t = perf_counter_ns()
        solver.solve()
        timing['solve_sec'] = (perf_counter_ns() - t) / 1e9
        t = perf_counter_ns()
        result = solver.extract()
        timing['extract_sec'] = (perf_counter_ns() - t) / 1e9
        peak, method = peak_rss()
        # Đánh dấu kết thúc pha timed trước khi validate và ghi assignment.
        write_json(directory / 'phase_done.json', {'timing': timing, 'peak_memory_mb': peak,
                                                   'peak_memory_method': method})
        quality, checked = evaluate(instance, result)
        record.update(quality)
        if result.assignment is not None and np.asarray(result.assignment).dtype.kind in 'iu':
            np.save(directory / 'assignment.npy', result.assignment, allow_pickle=False)
        if checked.feasible:
            np.save(directory / 'workloads.npy', checked.workloads, allow_pickle=False)
        record['metrics'].update(runtime_sec=sum(timing.values()), peak_memory_mb=peak)
    except Exception as exc:
        traceback.print_exc()
        if started and not (directory / 'phase_done.json').exists():
            peak, method = peak_rss()
            write_json(directory / 'phase_done.json', {'timing': timing, 'peak_memory_mb': peak,
                                                       'peak_memory_method': method})
        record.update(status='ERROR', error=f'{type(exc).__name__}: {exc}',
                      metrics=dict(feasibility=False, maximum_load=None, optimality_gap_pct=None,
                                   runtime_sec=None, peak_memory_mb=peak))
    record.update(baseline_rss_mib=baseline, peak_memory_method=method)
    write_json(directory / 'result.json', record)


if __name__ == '__main__':
    run(sys.argv[1])
