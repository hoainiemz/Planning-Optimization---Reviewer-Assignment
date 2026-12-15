"""B02: CP-SAT, integer reviewer slots and reified workload indicators."""
from time import perf_counter
import math
import numpy as np
from src.solvers.base import BaseSolver
from src.core.solution import SolverResult


class B02CP(BaseSolver):
    def build(self, instance, config):
        self.started = perf_counter()
        self.deadline = self.started+config.time_limit_sec-min(.1, .05*config.time_limit_sec)
        if config.params:
            raise ValueError('B02 does not accept additional parameters')
        if config.seed > 2**31-1:
            raise ValueError('CP-SAT seed exceeds signed int32')
        self.instance, self.config = instance, config
        self.result = None
        self.lb = (instance.n_papers*instance.reviews_per_paper+instance.n_reviewers-1)//instance.n_reviewers
        self.diag = {'backend': 'CP-SAT'}
        self.short = bool(instance.insufficient_candidate_papers().size)
        if self.short:
            return
        from ortools.sat.python import cp_model
        self.cp = cp_model
        self.model = model = cp_model.CpModel()
        n, m, b = instance.n_papers, instance.n_reviewers, instance.reviews_per_paper
        self.slots = []
        by_reviewer = [[] for _ in range(m)]
        indicators = 0
        self.build_timeout = False
        for i in range(n):
            if perf_counter() >= self.deadline:
                self.build_timeout = True
                return
            # b biến nguyên r_ik; domain chỉ chứa reviewer thuộc L(i).
            domain = cp_model.Domain.FromValues(sorted(map(int, instance.candidates(i))))
            row = [model.NewIntVarFromDomain(domain, f'r_{i}_{k}') for k in range(b)]
            self.slots.append(row)
            # AllDifferent đảm bảo reviewer phân biệt, tăng dần phá đối xứng slot.
            model.AddAllDifferent(row)
            for k in range(b-1):
                model.Add(row[k] < row[k+1])
            # y_ikj <=> (r_ik = j). Reify hai chiều để đếm tải chính xác.
            for k, r in enumerate(row):
                for j in instance.candidates(i):
                    if perf_counter() >= self.deadline:
                        self.build_timeout = True
                        return
                    j = int(j)
                    y = model.NewBoolVar(f'y_{i}_{k}_{j}')
                    model.Add(r == j).OnlyEnforceIf(y)
                    model.Add(r != j).OnlyEnforceIf(y.Not())
                    by_reviewer[j].append(y)
                    indicators += 1
        # w_j là tổng indicator của reviewer j; z đúng bằng max_j w_j.
        self.workloads = [model.NewIntVar(0, n, f'w_{j}') for j in range(m)]
        for w, terms in zip(self.workloads, by_reviewer):
            if perf_counter() >= self.deadline:
                self.build_timeout = True
                return
            model.Add(w == sum(terms))
        self.z = model.NewIntVar(0, n, 'z')
        model.AddMaxEquality(self.z, self.workloads)
        model.Minimize(self.z)
        proto = model.Proto()
        self.diag.update(n_slots=n*b, n_indicators=indicators, n_workload_variables=m,
                         n_variables=len(proto.variables), n_constraints=len(proto.constraints))

    def solve(self):
        if not hasattr(self, "short") or self.result is not None:
            raise RuntimeError("call build() before solve(); rebuild for another run")
        if self.short:
            self.result = SolverResult(None, 'INFEASIBLE', None, None, dict(self.diag, stop_reason='insufficient_candidates'))
            return
        remaining = self.deadline-perf_counter()
        if self.build_timeout or remaining <= 0:
            self.result = SolverResult(None, 'TIMEOUT', None, float(self.lb), dict(self.diag, stop_reason='build_budget'))
            return
        # CP-SAT dùng cùng seed, thread và ngân sách còn lại của framework.
        self.solver = solver = self.cp.CpSolver()
        solver.parameters.max_time_in_seconds = remaining
        solver.parameters.num_search_workers = self.config.num_threads
        solver.parameters.random_seed = int(self.config.seed)
        status = solver.Solve(self.model)
        self.diag.update(raw_status=solver.StatusName(status), branches=int(solver.NumBranches()),
                         conflicts=int(solver.NumConflicts()))
        if status in (self.cp.OPTIMAL, self.cp.FEASIBLE):
            # Trích xuất trực tiếp integer slots (không làm tròn biến nhị phân).
            assignment = np.asarray([[solver.Value(r) for r in row] for row in self.slots], dtype=np.int64)
            z = int(np.bincount(assignment.ravel(), minlength=self.instance.n_reviewers).max())
            bound = max(self.lb, math.ceil(solver.BestObjectiveBound()-1e-6))
            if bound > z:
                self.result = SolverResult(None, 'ERROR', None, None, dict(self.diag, stop_reason='bound_inconsistent'))
                return
            optimal = status == self.cp.OPTIMAL or bound == z
            self.result = SolverResult(assignment, 'OPTIMAL' if optimal else 'FEASIBLE', z,
                                       float(z if optimal else bound), self.diag)
        else:
            # UNKNOWN không có incumbent; không suy diễn vô nghiệm từ timeout.
            mapped = {self.cp.INFEASIBLE:'INFEASIBLE', self.cp.MODEL_INVALID:'ERROR', self.cp.UNKNOWN:'UNKNOWN'}
            st = mapped.get(status, 'ERROR')
            if st == 'UNKNOWN' and perf_counter() >= self.deadline-.01:
                st = 'TIMEOUT'
            self.result = SolverResult(None, st, None, None if st in ('INFEASIBLE','ERROR') else float(self.lb), self.diag)

    def extract(self):
        if getattr(self, "result", None) is None:
            raise RuntimeError('solve must finish before extract')
        return self.result
