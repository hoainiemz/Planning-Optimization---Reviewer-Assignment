"""Independent quality metrics; no reference information enters solver config."""
import math
import numpy as np
from src.core.validator import validate


def structural_lower_bound(instance):
    # Capacity bound: tổng min(degree_j, z) phải đủ N*b lượt review.
    if instance.insufficient_candidate_papers().size:
        return None
    degrees = np.bincount(instance.reviewer_indices, minlength=instance.n_reviewers)
    demand = instance.n_papers * instance.reviews_per_paper
    lo, hi = math.ceil(demand / instance.n_reviewers), instance.n_papers
    while lo < hi:
        mid = (lo + hi) // 2
        if int(np.minimum(degrees, mid).sum()) >= demand:
            hi = mid
        else:
            lo = mid + 1
    return lo


def evaluate(instance, result):
    checked = validate(instance, result.assignment)
    status = result.status
    consistent = checked.objective == result.objective if checked.feasible else None
    errors = list(checked.errors)
    # Một incumbent FEASIBLE có thể có z slack; báo objective do validator tính.
    if status in ('OPTIMAL', 'FEASIBLE') and not checked.feasible:
        status = 'ERROR'
        errors.append('solver claimed a solution without a valid assignment')
    if result.assignment is not None and not checked.feasible:
        status = 'ERROR'
    if checked.feasible and (status in ('INFEASIBLE', 'ERROR') or (
            result.objective is not None and result.objective < checked.objective) or (
            status in ('OPTIMAL', 'FEASIBLE') and result.objective is None) or (
            status == 'OPTIMAL' and not consistent) or (
            result.lower_bound is not None and result.lower_bound > checked.objective + 1e-6)):
        status = 'ERROR'
        errors.append('inconsistent solver status/objective/bound')
    if status == 'OPTIMAL' and result.lower_bound is not None and not math.isclose(
            result.lower_bound, checked.objective, rel_tol=0, abs_tol=1e-6):
        status = 'ERROR'
        errors.append('OPTIMAL objective and reported bound disagree')
    feasible = checked.feasible and status != 'ERROR'
    lb = structural_lower_bound(instance)
    obj = checked.objective if feasible else None
    return {
        'status': status, 'solver_status': result.status,
        'solver_objective': result.objective, 'lower_bound': result.lower_bound,
        'objective_matches_validator': consistent, 'validation_errors': errors,
        'diagnostics': result.diagnostics, 'certified_structural_lower_bound': lb,
        'metrics': {'feasibility': feasible, 'maximum_load': obj,
                    'optimality_gap_pct': None,
                    'gap_to_structural_lower_bound_pct': (100 * (obj-lb)/lb if obj is not None and lb else None)}
    }, checked


def attach_references(records):
    # B10 là nguồn optimum tham chiếu duy nhất, được xử lý SAU tất cả run.
    # Không biến incumbent hoặc optimum do B01 tự báo thành reference chính thức.
    refs = {}
    for r in records:
        if r['solver_id'] != 'B10' or r['status'] != 'OPTIMAL' or not r['metrics']['feasibility']:
            continue
        z = r['metrics']['maximum_load']
        if r['lower_bound'] is None or not math.isclose(r['lower_bound'], z, rel_tol=0, abs_tol=1e-6):
            continue
        key = r['instance_id']
        if key in refs and refs[key]['optimal_load'] != z:
            raise ValueError(f'conflicting B10 optima: {key}')
        refs[key] = {'optimal_load': z, 'solver_id': 'B10', 'run_id': r['run_id'],
                     'instance_npz_sha256': r['instance_npz_sha256']}
    for r in records:
        ref = refs.get(r['instance_id'])
        z = r['metrics']['maximum_load']
        if ref and z is not None:
            if ref['instance_npz_sha256'] != r['instance_npz_sha256'] or z < ref['optimal_load']:
                raise ValueError('reference conflicts with instance or validated solution')
            r['metrics']['optimality_gap_pct'] = 100 * (z-ref['optimal_load'])/ref['optimal_load']
    return refs
