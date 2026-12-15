"""Dữ liệu và thao tác chung cho B03–B08; không gọi solver tham chiếu."""
from collections import Counter
from time import perf_counter
import math
import random
import numpy as np
from src.core.solution import SolverResult
from src.solvers.base import BaseSolver


class SearchSolver(BaseSolver):
    defaults = {}

    def build(self, instance, config):
        # Dùng deadline mềm trước watchdog để còn thời gian trả incumbent.
        self.started = perf_counter()
        self.deadline = self.started + config.time_limit_sec - min(0.1, config.time_limit_sec * .05)
        if config.num_threads != 1:
            raise ValueError('Python search baselines require num_threads=1')
        if set(config.params) - self.defaults.keys():
            raise ValueError('unknown solver parameters')
        self.params = dict(self.defaults, **config.params)
        for k, v in self.params.items():
            default = self.defaults[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f'invalid {k}')
            if isinstance(default, int) and (not isinstance(v, int) or v < 1):
                raise ValueError(f'{k} must be a positive integer')
            if isinstance(default, float) and v <= 0:
                raise ValueError(f'{k} must be positive')
        self.instance = instance
        self.n, self.m, self.b = instance.n_papers, instance.n_reviewers, instance.reviews_per_paper
        self.rng = random.Random(config.seed)
        # CSR -> danh sách ứng viên sparse. Set hỗ trợ kiểm tra eligibility O(1).
        self.rows = [tuple(sorted(map(int, instance.candidates(i)))) for i in range(self.n)]
        self.allowed = [set(row) for row in self.rows]
        self.degree = np.bincount(instance.reviewer_indices, minlength=self.m).tolist()
        self.order = sorted(range(self.n), key=lambda i: (len(self.rows[i]), i))
        self.lb = (self.n*self.b + self.m-1)//self.m
        self.best = None
        self.best_score = None
        self.diag = {}
        self.status = 'UNKNOWN'
        self.reason = None
        self.done = False

    def expired(self):
        return perf_counter() >= self.deadline

    def begin(self):
        # Không có upper capacity cố định: thiếu b ứng viên là điều kiện vô nghiệm duy nhất.
        if not hasattr(self, "instance") or self.done:
            raise RuntimeError("call build() before solve(); rebuild for another run")
        if any(len(row) < self.b for row in self.rows):
            self.finish('INFEASIBLE', 'insufficient_candidates')
            return False
        if self.expired():
            self.finish('TIMEOUT', 'time_budget_before_search')
            return False
        return True

    def remember(self, state):
        # So sánh lexicographic: z là mục tiêu chính, tổng bình phương chỉ phá hòa.
        score = state.score()
        if self.best_score is None or score < self.best_score:
            self.best_score = score
            self.best = state.array()

    def finish(self, status=None, reason=None):
        if status is None:
            status = ('OPTIMAL' if self.best_score and self.best_score[0] == self.lb else
                      'TIMEOUT' if self.expired() or (reason and reason.startswith('time_budget')) else
                      'FEASIBLE' if self.best is not None else 'UNKNOWN')
        if status == 'OPTIMAL' and self.best_score is not None:
            self.lb = self.best_score[0]
        self.status, self.reason, self.done = status, reason, True

    def extract(self):
        if not getattr(self, "done", False):
            raise RuntimeError('solve must finish before extract')
        return SolverResult(self.best, self.status,
                            None if self.best_score is None else self.best_score[0],
                            None if self.status == 'INFEASIBLE' else float(self.lb),
                            dict(self.diag, stop_reason=self.reason))


class AssignmentState:
    def __init__(self, rows, m):
        # Mỗi paper giữ một set reviewer khác nhau; loads và inverse index cập nhật đồng bộ.
        self.rows = [set(row) for row in rows]
        self.papers = [set() for _ in range(m)]
        self.loads = [0]*m
        for i, row in enumerate(self.rows):
            for j in row:
                self.papers[j].add(i)
                self.loads[j] += 1
        self.hist = Counter(self.loads)
        self.squares = sum(w*w for w in self.loads)
        self.maximum = max(self.loads)

    def array(self):
        return np.asarray([sorted(row) for row in self.rows], dtype=np.int64)

    def key(self):
        return self.array().tobytes()

    def copy(self):
        return AssignmentState(self.rows, len(self.loads))

    def score(self):
        return self.maximum, self.squares

    def apply(self, moves):
        # Move (i, old, new) trên các cạnh hợp lệ; bỏ toàn bộ cạnh cũ trước khi thêm cạnh mới.
        # Hai đầu đường alternating có thay đổi tải; reviewer trung gian có delta = 0.
        delta = Counter()
        for i, old, new in moves:
            self.rows[i].remove(old)
            self.papers[old].remove(i)
            delta[old] -= 1
            delta[new] += 1
        for i, old, new in moves:
            self.rows[i].add(new)
            self.papers[new].add(i)
        for j, d in delta.items():
            if not d:
                continue
            w = self.loads[j]
            self.hist[w] -= 1
            self.loads[j] = w+d
            self.hist[w+d] += 1
            self.squares += (w+d)**2-w*w
        self.maximum = max(self.maximum, max((self.loads[j] for j in delta), default=0))
        while not self.hist[self.maximum]:
            self.maximum -= 1

    def preview(self, moves):
        # Tính delta mục tiêu mà không copy toàn bộ assignment.
        delta = Counter()
        for _, a, b in moves:
            delta[a] -= 1
            delta[b] += 1
        hist_delta = Counter()
        squares = self.squares
        z = self.maximum
        for j, d in delta.items():
            w = self.loads[j]
            hist_delta[w] -= 1
            hist_delta[w+d] += 1
            squares += (w+d)**2-w*w
            z = max(z, w+d)
        while self.hist[z]+hist_delta[z] == 0:
            z -= 1
        return z, squares


def greedy(solver):
    # Harvey ASM2 initialization: paper ít ứng viên trước, reviewer ít tải nhất,
    # phá hòa bằng degree nhỏ rồi ID. Chọn b reviewer khác nhau cho từng paper.
    loads = [0]*solver.m
    assigned = [None]*solver.n
    for i in solver.order:
        if solver.expired():
            return None
        row = sorted(solver.rows[i], key=lambda j: (loads[j], solver.degree[j], j))[:solver.b]
        assigned[i] = row
        for j in row:
            loads[j] += 1
    return AssignmentState(assigned, solver.m)


def random_initial(solver):
    # Lấy mẫu không hoàn lại: tất cả hard constraint được thỏa ngay khi khởi tạo.
    rows = []
    for row in solver.rows:
        if solver.expired():
            return None
        rows.append(solver.rng.sample(row, solver.b))
    return AssignmentState(rows, solver.m)


def relocation(solver, state):
    # Chọn paper và reviewer cũ ngẫu nhiên, chọn reviewer mới chưa được gán cho paper.
    i = solver.rng.randrange(solver.n)
    options = sorted(solver.allowed[i] - state.rows[i])
    if not options:
        return []
    return [(i, solver.rng.choice(sorted(state.rows[i])), solver.rng.choice(options))]


def swap(solver, state):
    # Đổi hai reviewer giữa hai paper: vẫn giữ eligibility và không trùng.
    if solver.n < 2:
        return []
    i, k = solver.rng.sample(range(solver.n), 2)
    a = sorted((state.rows[i] - state.rows[k]) & solver.allowed[k])
    b = sorted((state.rows[k] - state.rows[i]) & solver.allowed[i])
    if not a or not b:
        return []
    x, y = solver.rng.choice(a), solver.rng.choice(b)
    return [(i, x, y), (k, y, x)]


def undo(state, moves):
    state.apply([(i, b, a) for i, a, b in reversed(moves)])
