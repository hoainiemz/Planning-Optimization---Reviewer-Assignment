"""B09: sparse GLOP LP relaxation, fixed integer cap recovery, exact bound certificate."""
from time import perf_counter
import math
import numpy as np
from src.solvers.base import BaseSolver
from src.core.solution import SolverResult


def weighted_lower_bound(rows, b, weights):
    # Với q_j >= 0, sum(q)<=1: z >= sum_j q_j*w_j >= sum_i b trọng số nhỏ nhất trong L(i).
    # Dùng số nguyên Python để chứng nhận ceil(LB) chính xác, không dựa vào rounding LP.
    scale = 10**9
    ints = [max(0, int(round(float(w)*scale))) for w in weights]
    denominator = max(scale, sum(ints))
    numerator = sum(sum(sorted(ints[j] for j in row)[:b]) for row in rows)
    return (numerator+denominator-1)//denominator, numerator, denominator


class B09LPRecovery(BaseSolver):
    def build(self, instance, config):
        self.started = perf_counter()
        self.deadline = self.started+config.time_limit_sec-min(.1,.05*config.time_limit_sec)
        if config.params or config.num_threads != 1:
            raise ValueError('B09 requires num_threads=1 and empty params')
        self.instance = instance
        self.result = None
        self.lb = (instance.n_papers*instance.reviews_per_paper+instance.n_reviewers-1)//instance.n_reviewers
        self.diag = {'backend':'GLOP', 'lp_relaxation_sec':None, 'lp_recovery_sec':None}
        self.short = bool(instance.insufficient_candidate_papers().size)
        self.build_timeout = False
        if self.short:
            return
        from ortools.linear_solver import pywraplp
        self.api = pywraplp
        self.solver = s = pywraplp.Solver.CreateSolver('GLOP')
        if s is None:
            raise RuntimeError('GLOP backend unavailable')
        n, m, b = instance.n_papers, instance.n_reviewers, instance.reviews_per_paper
        self.rows = [tuple(map(int, instance.candidates(i))) for i in range(n)]
        # LP1: x_ij liên tục [0,1] cho cạnh hợp lệ; z liên tục [0,N].
        self.z = s.NumVar(0,n,'z')
        self.coverage = [s.Constraint(b,b,f'paper_{i}') for i in range(n)]
        self.load = [s.Constraint(-s.infinity(),0,f'load_{j}') for j in range(m)]
        for c in self.load:
            c.SetCoefficient(self.z,-1)
        self.vars = []
        for i, row in enumerate(self.rows):
            if perf_counter() >= self.deadline:
                self.build_timeout = True
                return
            for j in row:
                if perf_counter() >= self.deadline:
                    self.build_timeout = True
                    return
                x = s.NumVar(0,1,f'x_{i}_{j}')
                self.coverage[i].SetCoefficient(x,1)
                self.load[j].SetCoefficient(x,1)
                self.vars.append(x)
        s.Minimize(self.z)
        self.diag.update(n_variables=s.NumVariables(),n_constraints=s.NumConstraints())

    def _run_lp(self, name):
        ms = int((self.deadline-perf_counter())*1000)
        if ms < 1:
            return None
        self.solver.SetTimeLimit(ms)
        start = perf_counter()
        params = self.api.MPSolverParameters()
        params.SetIntegerParam(params.LP_ALGORITHM, params.PRIMAL)
        status = self.solver.Solve(params)
        self.diag[name+'_sec'] = (self.diag.get(name+'_sec') or 0.0)+perf_counter()-start
        return status

    def _recover_assignment(self, cap):
        # Fixed-cap polytope b-matching có nghiệm đỉnh nguyên. Chỉ nhận x gần 0/1;
        # không làm tròn nghiệm phân số tùy ý. Kiểm tra coverage và cap lại.
        rows = [[] for _ in self.rows]
        index = 0
        max_error = 0.0
        for i,row in enumerate(self.rows):
            for j in row:
                v = self.vars[index].solution_value()
                index += 1
                if not math.isfinite(v):
                    return None
                err = min(abs(v),abs(v-1))
                max_error = max(max_error,err)
                if err > 1e-6:
                    self.diag['max_integrality_error'] = max_error
                    return None
                if abs(v-1) <= 1e-6:
                    rows[i].append(j)
            if len(rows[i]) != self.instance.reviews_per_paper:
                return None
        self.diag['max_integrality_error'] = max_error
        a = np.asarray([sorted(row) for row in rows], dtype=np.int64)
        if np.bincount(a.ravel(),minlength=self.instance.n_reviewers).max() > cap:
            return None
        return a

    def solve(self):
        if not hasattr(self, "short") or self.result is not None:
            raise RuntimeError("call build() before solve(); rebuild for another run")
        if self.short:
            self.result = SolverResult(None,'INFEASIBLE',None,None,dict(self.diag,stop_reason='insufficient_candidates'))
            return
        if self.build_timeout:
            self.result = SolverResult(None,'TIMEOUT',None,float(self.lb),dict(self.diag,stop_reason='build_budget'))
            return
        s, api = self.solver, self.api
        status = self._run_lp('lp_relaxation')
        self.diag['lp_relaxation_status'] = status
        if status != api.Solver.OPTIMAL:
            # LP không giải tới optimum: không lấy ceil của incumbent LP làm lower bound.
            st = 'TIMEOUT' if status is None or perf_counter() >= self.deadline-.01 else 'UNKNOWN'
            self.result = SolverResult(None,st,None,float(self.lb),dict(self.diag,stop_reason='lp_not_optimal'))
            return
        value = self.z.solution_value()
        if not math.isfinite(value):
            self.result = SolverResult(None,'ERROR',None,None,dict(self.diag,stop_reason='nonfinite_lp'))
            return
        self.diag['lp_objective'] = value
        # Dual của ràng buộc load <= z có dấu âm cho minimization.
        weights = [-c.dual_value() for c in self.load]
        if all(math.isfinite(w) for w in weights):
            cert, num, den = weighted_lower_bound(self.rows,self.instance.reviews_per_paper,weights)
            self.lb = max(self.lb,cert)
            self.diag.update(dual_certificate_numerator=num,dual_certificate_denominator=den)
        # LP2: khóa z ở ceil(z_LP); tolerance xử lý số gần nguyên.
        # Nếu cap bị thấp bởi tolerance, thử cap+1, vẫn không tuyên bố optimal nếu cận thiếu.
        cap = max(self.lb, min(self.instance.n_papers,math.ceil(value-1e-7)))
        a = None
        attempts = []
        for k in range(cap,min(cap+1,self.instance.n_papers)+1):
            self.z.SetBounds(k,k)
            status = self._run_lp('lp_recovery')
            attempts.append({'cap':k,'status':status})
            if status == api.Solver.OPTIMAL:
                a = self._recover_assignment(k)
                if a is not None:
                    break
            if status is None or perf_counter() >= self.deadline:
                break
        self.diag['recovery_attempts'] = attempts
        if a is None:
            st = 'TIMEOUT' if perf_counter() >= self.deadline-.01 or status is None else 'UNKNOWN'
            self.result = SolverResult(None,st,None,float(self.lb),dict(self.diag,stop_reason='integer_recovery_failed'))
            return
        z = int(np.bincount(a.ravel(),minlength=self.instance.n_reviewers).max())
        if self.lb > z:
            self.result = SolverResult(None,'ERROR',None,None,dict(self.diag,stop_reason='certificate_inconsistent'))
            return
        # Chỉ OPTIMAL khi cận dưới số nguyên đã chứng nhận bằng nghiệm hợp lệ.
        self.result = SolverResult(a,'OPTIMAL' if self.lb == z else 'FEASIBLE',z,float(self.lb),self.diag)

    def extract(self):
        if getattr(self, "result", None) is None:
            raise RuntimeError('solve must finish before extract')
        return self.result
