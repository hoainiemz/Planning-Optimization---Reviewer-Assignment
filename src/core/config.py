from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path
import math
import yaml


@dataclass
class SolverConfig:
    seed: int
    time_limit_sec: float
    num_threads: int
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if (isinstance(self.time_limit_sec, bool) or not isinstance(self.time_limit_sec, Real)
                or not math.isfinite(self.time_limit_sec) or self.time_limit_sec <= 0):
            raise ValueError("time_limit_sec must be finite and positive")
        if isinstance(self.num_threads, bool) or not isinstance(self.num_threads, Integral) or self.num_threads < 1:
            raise ValueError("num_threads must be a positive integer")
        if not isinstance(self.params, dict):
            raise ValueError("params must be a dictionary")
        self.params = dict(self.params)


def load_yaml(path):
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("configuration must be a mapping")
    return value
