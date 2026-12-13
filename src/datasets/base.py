from abc import ABC, abstractmethod
from pathlib import Path
from src.core.instance import ProblemInstance


class BaseDatasetAdapter(ABC):
    @abstractmethod
    def preprocess(self, raw_dir: Path, config: dict) -> tuple[ProblemInstance, dict]:
        """Return canonical instance and provenance metadata; do not solve."""
        raise NotImplementedError
