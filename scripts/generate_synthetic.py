"""Sinh instance CSR và YAML benchmark tương ứng, không chạy benchmark."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

import yaml

from src.core.instance import save_instance, load_instance
from src.core.config import load_yaml
from src.datasets.synthetic import generate, SCENARIOS
from src.evaluation.benchmark_policy import EXCLUDED_SOLVERS, filter_benchmark_solvers
from src.datasets.midl import instance_sha256

ROOT = Path(__file__).resolve().parents[1]


def persist(config, output_root, experiment_root, time_limit=180,
            template=ROOT / 'configs/datasets/synthetic_benchmark_template.yaml'):
    if isinstance(time_limit, bool) or not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError('time limit must be finite and positive')
    instance, metadata = generate(config)
    output_root, experiment_root = Path(output_root), Path(experiment_root)
    destination = output_root / instance.instance_id
    experiment = experiment_root / (instance.instance_id + '.yaml')
    # Không ghi đè instance cũ: giữ kết quả và checksum đã benchmark trước đó.
    for path in (destination, experiment):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'{path} already exists; use another seed/config or move old files explicitly')
    settings = load_yaml(template)
    # Loại B02/B03 ở mọi kích thước; không thay đổi code solver hoặc registry.
    settings['solvers'], _ = filter_benchmark_solvers(settings['solvers'])
    metadata['benchmark_policy'] = dict(exclusion_rule='unconditional',
        excluded_solvers=list(EXCLUDED_SOLVERS),
        included_solvers=[x['solver_id'] for x in settings['solvers']],
        time_limit_sec=time_limit, num_threads=settings['num_threads'],
        planned_runs=sum(len(x['seeds'])*x['repeats'] for x in settings['solvers']))
    # Giữ seed/repeats/thread và hyperparameter như benchmark thật.
    # Instance path tương đối với repo root nếu có thể; engine chạy tại root.
    absolute = destination.resolve()
    try:
        instance_path = absolute.relative_to(ROOT).as_posix()
    except ValueError:
        instance_path = absolute.as_posix()
    settings.update(experiment_id=instance.instance_id + '_all_baselines',
                    instances=[instance_path], time_limit_sec=time_limit)
    config_text = yaml.safe_dump(settings, sort_keys=False, allow_unicode=True)
    output_root.mkdir(parents=True, exist_ok=True)
    experiment_root.mkdir(parents=True, exist_ok=True)
    # Lưu CSR vào staging, đọc lại và kiểm tra hash trước khi công bố dữ liệu.
    with tempfile.TemporaryDirectory(dir=output_root, prefix='.synthetic-') as tmp:
        stage = Path(tmp) / 'instance'
        save_instance(instance, stage, metadata)
        if instance_sha256(load_instance(stage)) != metadata['instance_content_sha256']:
            raise RuntimeError('CSR round-trip hash mismatch')
        meta_path = stage / 'metadata.json'
        saved = json.loads(meta_path.read_text(encoding='utf-8'))
        saved['instance_npz_sha256'] = hashlib.sha256((stage / 'instance.npz').read_bytes()).hexdigest()
        meta_path.write_text(json.dumps(saved, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
        stage.rename(destination)
        # Chế độ x tránh ghi đè cấu hình đã tồn tại.
        try:
            with experiment.open('x', encoding='utf-8') as f:
                f.write(config_text)
        except OSError as exc:
            raise RuntimeError(f'Instance saved at {destination}, but experiment config was not written: {exc}') from exc
    return destination, experiment, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/datasets/synthetic.yaml')
    parser.add_argument('--scenario', choices=SCENARIOS)
    parser.add_argument('--left', '--n-papers', dest='n_papers', type=int)
    parser.add_argument('--right', '--n-reviewers', dest='n_reviewers', type=int)
    parser.add_argument('--b', type=int)
    parser.add_argument('--k', type=int)
    parser.add_argument('--seed', type=int, help='Seed sinh đồ thị, độc lập seed solver')
    parser.add_argument('--blocks', '--chain-length', dest='blocks', type=int)
    parser.add_argument('--groups', type=int)
    parser.add_argument('--hot-fraction', type=float)
    parser.add_argument('--time-limit', type=float, default=180)
    parser.add_argument('--out', type=Path, default=ROOT / 'data/processed')
    parser.add_argument('--experiments-out', type=Path, default=ROOT / 'configs/experiments/synthetic')
    args = parser.parse_args()
    config = load_yaml(args.config)
    # Nếu đổi scenario trên CLI, không mang tham số riêng của scenario cũ sang.
    if args.scenario is not None and args.scenario != config.get('scenario', 'tight'):
        config['params'] = {}
    for key in ('scenario', 'n_papers', 'n_reviewers', 'b', 'k', 'seed'):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    params = config.get('params', {})
    if not isinstance(params, dict):
        parser.error('params must be a mapping')
    config['params'] = {**params, **{key: getattr(args, key) for key in
                         ('blocks', 'groups', 'hot_fraction')
                         if getattr(args, key) is not None}}
    try:
        path, experiment, metadata = persist(config, args.out, args.experiments_out, args.time_limit)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    s = metadata['statistics']
    print(f'Saved {path}')
    print(f"N={metadata['n_papers']} M={metadata['n_reviewers']} b={metadata['reviews_per_paper']} E={metadata['n_edges']}")
    print(f"Active reviewers: {s['active_reviewers']}; structural lower bound: {s['structural_lower_bound']}")
    print(f"Scenario details: {metadata['scenario_details']}")
    print(f"Content SHA-256: {metadata['instance_content_sha256']}")
    print(f"Benchmark policy: {metadata['benchmark_policy']}")
    print(f'Benchmark config: {experiment}')
    print(f'python -m src.cli benchmark --config "{experiment}"')
    print('No solver executed.')


if __name__ == '__main__':
    main()
