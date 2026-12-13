"""Independent of solvers, including solver status and objective."""
from dataclasses import dataclass
import numpy as np
from src.core.instance import ProblemInstance


@dataclass(frozen=True)
class ValidationResult:
    feasible: bool
    objective: int | None
    workloads: np.ndarray | None
    errors: tuple[str, ...] = ()


def validate(instance: ProblemInstance, assignment) -> ValidationResult:
    def fail(message):
        return ValidationResult(False, None, None, (message,))
    if assignment is None:
        return fail("no assignment")
    try:
        arr = np.asarray(assignment)
    except (ValueError, TypeError):
        return fail("invalid assignment array")
    if arr.shape != (instance.n_papers, instance.reviews_per_paper):
        return fail("incorrect assignment shape")
    if arr.dtype.kind not in "iu":
        return fail("reviewer IDs must be integers")
    if np.any(arr < 0) or np.any(arr >= instance.n_reviewers):
        return fail("reviewer ID out of range")
    arr = arr.astype(np.int64, copy=False)
    for i, row in enumerate(arr):
        if np.unique(row).size != instance.reviews_per_paper:
            return fail(f"duplicate reviewer in paper {i}")
        if not np.isin(row, instance.candidates(i)).all():
            return fail(f"ineligible reviewer in paper {i}")
    workloads = np.bincount(arr.ravel(), minlength=instance.n_reviewers)
    return ValidationResult(True, int(workloads.max()), workloads)
