"""Summarize quality only over accepted assignments; never hide failed runs."""
import csv
import statistics
from collections import defaultdict, Counter
from pathlib import Path


def _stats(values):
    values = [v for v in values if v is not None]
    return (statistics.mean(values) if values else None,
            statistics.stdev(values) if len(values) >= 2 else None,
            len(values))


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[(r['instance_id'], r['solver_id'])].append(r)
    rows = []
    for (instance_id, solver_id), rs in sorted(groups.items()):
        good = [r for r in rs if r['metrics']['feasibility']]
        row = dict(instance_id=instance_id, solver_id=solver_id, n_runs=len(rs),
                   n_feasible=len(good), feasible_rate=len(good)/len(rs))
        counts = Counter(r['status'] for r in rs)
        # n_feasible đếm mọi assignment hợp lệ, kể cả OPTIMAL và TIMEOUT có incumbent.
        # Tách số run có status FEASIBLE để không ghi đè số nghiệm hợp lệ.
        row.update({f'n_{s.lower()}': counts[s] for s in ('OPTIMAL','INFEASIBLE','TIMEOUT','UNKNOWN','ERROR')})
        row['n_feasible_status'] = counts['FEASIBLE']
        # Runtime/RSS: mọi run có phép đo đầy đủ, kể cả không tìm được nghiệm.
        # Hard-killed run không có tổng ba pha đầy đủ, không gán giả runtime=0.
        for key, subset in [('maximum_load', good), ('optimality_gap_pct', good),
                            ('gap_to_structural_lower_bound_pct', good), ('runtime_sec', rs), ('peak_memory_mb', rs)]:
            mean, sd, n = _stats(r['metrics'].get(key) for r in subset)
            row.update({key+'_mean': mean, key+'_std': sd, key+'_n': n})
        for phase in ('build_sec','solve_sec','extract_sec'):
            mean, sd, n = _stats(r['timing'].get(phase) for r in rs if r['metrics'].get('runtime_sec') is not None)
            row.update({phase+'_mean': mean, phase+'_std': sd, phase+'_n': n})
        rows.append(row)
    return rows


def _csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def export_tables(output, records):
    output = Path(output)
    rows = []
    for r in records:
        row = {k:r.get(k) for k in ('run_id','instance_id','instance_npz_sha256','solver_id','seed','repeat','status','solver_status','solver_objective','lower_bound','certified_structural_lower_bound','baseline_rss_mib','peak_memory_method','sampled_worker_peak_mib','sampled_tree_peak_mib','child_process_observed','worker_returncode','watchdog_elapsed_sec','late_runtime_sec','error')}
        row.update(r['metrics'])
        row.update(r['timing'])
        row.update(time_limit_sec=r['config']['time_limit_sec'], num_threads=r['config']['num_threads'])
        rows.append(row)
    _csv(output/'raw_results.csv', rows)
    summary = summarize(records)
    _csv(output/'summary.csv', summary)
    def fmt(x, decimals):
        return 'N/A' if x is None else f'{x:.{decimals}f}'
    lines = ['# Benchmark summary', '', 'Quality over validated runs; runtime/RSS over available complete measurements. SD = sample standard deviation; N/A = unavailable.', '', '| Instance | Method | Feasible | Max load mean ± SD | Gap % mean ± SD | Runtime s mean ± SD | Peak RSS MiB mean ± SD |', '|---|---|---:|---:|---:|---:|---:|']
    for row in summary:
        values = []
        for k, d in [('maximum_load',2),('optimality_gap_pct',2),('runtime_sec',6),('peak_memory_mb',2)]:
            mean, sd, n = (row[k+s] for s in ('_mean','_std','_n'))
            values.append(f'{fmt(mean,d)} ± {fmt(sd,d)} (n={n})' if n else 'N/A')
        lines.append(f'| {row["instance_id"]} | {row["solver_id"]} | {row["n_feasible"]}/{row["n_runs"]} | ' + ' | '.join(values) + ' |')
    lines += ['', 'Official reference gap requires a validated OPTIMAL B10 run with matching bound. Structural-bound gap is separate in CSV.', 'Hard watchdog timeouts without completed extraction have no quality or full runtime/RSS measurement. Sampled memory and watchdog elapsed are diagnostic only.', 'See raw_results.csv for each status and summary.csv for counts and measurement denominators.']
    (output/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
