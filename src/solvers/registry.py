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
