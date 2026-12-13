"""B01: sparse integer linear programming (OR-Tools MPSolver / SCIP)."""
import math
from time import perf_counter
import numpy as np

from src.core.config import SolverConfig
from src.core.instance import ProblemInstance
from src.core.solution import SolverResult, SolverStatus
from src.solvers.base import BaseSolver


def _map_status(code, api):
    # MPSolver không cung cấp lý do dừng chi tiết một cách portable.
    # FEASIBLE không đồng nghĩa với TIMEOUT; NOT_SOLVED cũng không phải INFEASIBLE.
    return {
        api.OPTIMAL: SolverStatus.OPTIMAL,
        api.FEASIBLE: SolverStatus.FEASIBLE,
        api.INFEASIBLE: SolverStatus.INFEASIBLE,
        api.NOT_SOLVED: SolverStatus.UNKNOWN,
    }.get(code, SolverStatus.ERROR)


class B01ILP(BaseSolver):
    """Minimize maximum reviewer workload, without affinity in the objective."""

    def build(self, instance: ProblemInstance, config: SolverConfig) -> None:
        # Bắt đầu tính ngân sách thời gian ngay từ khi xây dựng mô hình.
        self._started = perf_counter()
        self._state = "building"
        self._instance = instance
        self._config = config
        self._raw_status = None
        self._status = SolverStatus.UNKNOWN
        self._stop_reason = None
        self._solve_budget_ms = None

        # Baseline chỉ sử dụng các thiết lập chung: seed, time limit và threads.
        # Không chấp nhận tham số lạ để tránh âm thầm bỏ qua cấu hình.
        if config.params:
            raise ValueError("B01 does not support extra params")
        if config.seed > 2_147_483_647:
            raise ValueError("SCIP seed must be <= 2147483647")

        # Import backend khi build, để registry/core vẫn dùng được khi chưa cài OR-Tools.
        try:
            from ortools.linear_solver import pywraplp
        except ImportError as exc:
            raise RuntimeError("B01 requires OR-Tools; install ortools==9.14.6206") from exc
        self._api = pywraplp.Solver

        # Khởi tạo SCIP, một solver hỗ trợ biến nguyên và biến nhị phân.
        # Không tự chuyển sang solver khác vì sẽ thay đổi định nghĩa baseline.
        self._solver = self._api.CreateSolver("SCIP")
        if self._solver is None:
            raise RuntimeError("SCIP backend unavailable in installed OR-Tools")
        if not self._solver.SetNumThreads(int(config.num_threads)):
            raise RuntimeError("SCIP rejected num_threads")
        if not self._solver.SetSolverSpecificParametersAsString(
            f"randomization/randomseedshift = {int(config.seed)}"
        ):
            raise RuntimeError("SCIP rejected random seed configuration")

        n = instance.n_papers
        m = instance.n_reviewers
        b = instance.reviews_per_paper

        # Biến nguyên z: tải lớn nhất (số paper tối đa giao cho một reviewer).
        # 0 <= z <= N vì mỗi reviewer chỉ được nhận mỗi paper tối đa một lần.
        self._z = self._solver.IntVar(0, n, "z")

        # Tạo N ràng buộc coverage: tổng x_ij trên mỗi paper i phải bằng b.
        # Mỗi paper cần đúng b reviewer khác nhau.
        coverage = [self._solver.Constraint(b, b, f"coverage_{i}") for i in range(n)]

        # Tạo M ràng buộc workload: sum_i x_ij - z <= 0 cho reviewer j.
        # Nghĩa là tải của từng reviewer không được vượt quá z.
        workload = [self._solver.Constraint(-self._solver.infinity(), 0, f"workload_{j}")
                    for j in range(m)]
        for constraint in workload:
            constraint.SetCoefficient(self._z, -1)

        # Biến nhị phân x_ij: 1 nếu paper i được giao cho reviewer j, 0 nếu không.
        # Chỉ tạo biến trên cạnh hợp lệ j thuộc L(i), đọc trực tiếp từ CSR.
        # Vì mỗi cặp chỉ có một biến nhị phân, reviewer không thể lặp trong một paper.
        # Danh sách biến theo paper cũng dùng để trích xuất nghiệm sau khi giải.
        self._x_by_paper = []
        for i in range(n):
            row = []
            for reviewer_id in instance.candidates(i):
                j = int(reviewer_id)
                x = self._solver.BoolVar(f"x_{i}_{j}")

                # x_ij đóng góp 1 review cho coverage của paper i.
                coverage[i].SetCoefficient(x, 1)

                # x_ij đóng góp 1 paper vào workload của reviewer j.
                workload[j].SetCoefficient(x, 1)
                row.append((j, x))
            self._x_by_paper.append(row)

        # Hàm mục tiêu min z: cân bằng tải bằng cách giảm tải lớn nhất.
        # Không thêm affinity, lower/upper workload từ MIDL hoặc mục tiêu phụ.
        objective = self._solver.Objective()
        objective.SetCoefficient(self._z, 1)
        objective.SetMinimization()
        self._state = "built"

    def solve(self) -> None:
        if getattr(self, "_state", None) != "built":
            raise RuntimeError("call build() before solve(); rebuild for another run")

        # Dành phần thời gian còn lại sau build cho SCIP.
        # Đây là soft solver budget; hard end-to-end timeout sẽ do runner M05 quản lý.
        remaining = self._config.time_limit_sec - (perf_counter() - self._started)
        self._solve_budget_ms = math.floor(remaining * 1000)
        if self._solve_budget_ms <= 0:
            self._status = SolverStatus.TIMEOUT
            self._stop_reason = "budget_exhausted_before_solve"
            self._state = "solved"
            return
        self._solver.SetTimeLimit(self._solve_budget_ms)

        # SCIP tìm nghiệm nguyên.
        self._raw_status = self._solver.Solve()
        self._status = _map_status(self._raw_status, self._api)
        self._state = "solved"

    def extract(self) -> SolverResult:
        if getattr(self, "_state", None) != "solved":
            raise RuntimeError("call solve() before extract()")
        diagnostics = {
            "backend": "SCIP",
            "backend_version": self._solver.SolverVersion(),
            "raw_status": self._raw_status,
            "stop_reason": self._stop_reason,
            "n_variables": self._solver.NumVariables(),
            "n_constraints": self._solver.NumConstraints(),
            "seed": int(self._config.seed),
            "num_threads": int(self._config.num_threads),
            "time_limit_sec": float(self._config.time_limit_sec),
            "solve_budget_ms": self._solve_budget_ms,
        }

        # Không đọc solution_value() nếu SCIP chưa báo có incumbent hợp lệ.
        if self._status not in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE):
            return SolverResult(None, self._status, None, None, diagnostics)

        # Đọc cận dưới từ SCIP; không biến cận thành nghiệm tối ưu tham chiếu.
        bound = float(self._solver.Objective().BestBound())
        lower_bound = bound if math.isfinite(bound) else None

        # Chuyển x_ij = 1 thành danh sách reviewer của paper i.
        # Dùng ngưỡng 0.5 để tránh sai số dấu phẩy động của biến nhị phân.
        instance = self._instance
        assignment = np.empty((instance.n_papers, instance.reviews_per_paper), dtype=np.int64)
        for i, row in enumerate(self._x_by_paper):
            selected = sorted(j for j, x in row if x.solution_value() > 0.5)
            if len(selected) != instance.reviews_per_paper:
                diagnostics["extraction_error"] = f"paper {i}: extracted {len(selected)} reviewers"
                return SolverResult(None, SolverStatus.ERROR, None, lower_bound, diagnostics)
            assignment[i] = selected

        # Giá trị z do SCIP báo; independent validator sẽ tính lại từ assignment.
        z_value = float(self._z.solution_value())
        if not math.isfinite(z_value) or abs(z_value - round(z_value)) > 1e-5:
            diagnostics["extraction_error"] = "nonintegral or nonfinite z"
            return SolverResult(None, SolverStatus.ERROR, None, lower_bound, diagnostics)
        return SolverResult(assignment, self._status, int(round(z_value)), lower_bound, diagnostics)
