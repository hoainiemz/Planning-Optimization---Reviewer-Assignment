from abc import ABC, abstractmethod
from src.core.instance import ProblemInstance
from src.core.config import SolverConfig
from src.core.solution import SolverResult


class BaseSolver(ABC):
    @abstractmethod
    def build(self, instance: ProblemInstance, config: SolverConfig) -> None:
        raise NotImplementedError

    @abstractmethod
    def solve(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def extract(self) -> SolverResult:
        raise NotImplementedError
