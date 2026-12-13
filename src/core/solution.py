from dataclasses import dataclass, field
from enum import Enum
import numpy as np


class SolverStatus(str, Enum):
    OPTIMAL = "OPTIMAL"
    FEASIBLE = "FEASIBLE"
    INFEASIBLE = "INFEASIBLE"
    TIMEOUT = "TIMEOUT"
    UNKNOWN = "UNKNOWN"
    ERROR = "ERROR"


@dataclass
class SolverResult:
    assignment: np.ndarray | None
    status: str
    objective: int | None
    lower_bound: float | None
    diagnostics: dict = field(default_factory=dict)

    def __post_init__(self):
        self.status = SolverStatus(self.status).value
