from src.solvers.base import BaseSolver


class SolverRegistry:
    def __init__(self):
        self._solvers = {}

    def register(self, solver_id: str, solver_class: type[BaseSolver]):
        if not isinstance(solver_id, str) or not solver_id.strip():
            raise ValueError("solver_id must be a nonempty string")
        if solver_id in self._solvers:
            raise ValueError(f"duplicate solver ID: {solver_id}")
        if not isinstance(solver_class, type) or not issubclass(solver_class, BaseSolver):
            raise TypeError("solver class must inherit BaseSolver")
        self._solvers[solver_id] = solver_class

    def create(self, solver_id: str) -> BaseSolver:
        return self._solvers[solver_id]()

    def ids(self):
        return tuple(sorted(self._solvers))


from src.solvers.b01_ilp import B01ILP

registry = SolverRegistry()
registry.register("B01", B01ILP)

from src.solvers.b10_maxflow import B10MaxFlow
registry.register("B10", B10MaxFlow)

# Các baseline còn lại; backend native được import lazy trong build().
from src.solvers.b02_cp import B02CP
from src.solvers.b03_branch_bound import B03BranchBound
from src.solvers.b04_greedy import B04Greedy
from src.solvers.b05_local_search import B05LocalSearch
from src.solvers.b06_tabu_search import B06TabuSearch
from src.solvers.b07_simulated_annealing import B07SimulatedAnnealing
from src.solvers.b08_vns import B08VNS
from src.solvers.b09_lp_recovery import B09LPRecovery
for solver_id, cls in [('B02', B02CP), ('B03', B03BranchBound), ('B04', B04Greedy),
                       ('B05', B05LocalSearch), ('B06', B06TabuSearch),
                       ('B07', B07SimulatedAnnealing), ('B08', B08VNS), ('B09', B09LPRecovery)]:
    registry.register(solver_id, cls)
