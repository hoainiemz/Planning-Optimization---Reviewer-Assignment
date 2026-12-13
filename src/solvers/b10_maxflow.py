"""B10: exact minimum maximum workload via maximum flow and binary search."""
from time import perf_counter
import numpy as np
from src.core.config import SolverConfig
from src.core.instance import ProblemInstance
from src.core.solution import SolverResult, SolverStatus
from src.solvers.base import BaseSolver


def _new_flow():
    # Import lazy để core và các solver khác vẫn hoạt động nếu thiếu OR-Tools.
    from ortools.graph.python import max_flow
    return max_flow.SimpleMaxFlow()


class B10MaxFlow(BaseSolver):
    """Mỗi lần max flow kiểm tra có thể phân công với tải tối đa K hay không."""

    def build(self, instance: ProblemInstance, config: SolverConfig) -> None:
        # Ngân sách thời gian bao gồm cả xây dựng đồ thị và trích xuất nghiệm.
        self._started = perf_counter()
        self._state = 'building'
        if config.params:
            raise ValueError('B10 does not support extra params')
        if config.num_threads != 1:
            raise ValueError('B10 requires num_threads=1; SimpleMaxFlow has no thread setting')
        self._instance, self._config = instance, config
        n, m, b = instance.n_papers, instance.n_reviewers, instance.reviews_per_paper
        e = instance.n_edges
        if max(n + m + 2, n + e + m) > np.iinfo(np.int32).max:
            raise ValueError('B10 graph exceeds int32 index range')
        self._demand = n * b
        self._status = SolverStatus.UNKNOWN
        self._best_flows = None
        self._best_k = None
        self._stop_reason = None
        self._probes = []

        # Đánh số đỉnh: source=0; paper=1..N; reviewer=N+1..N+M; sink=N+M+1.
        self._source, self._sink = 0, n + m + 1
        papers = np.arange(1, n + 1, dtype=np.int32)
        reviewers = np.arange(n + 1, n + m + 1, dtype=np.int32)

        # Cạnh source -> paper, capacity b: mỗi paper cần đúng b lượt review
        # khi tổng luồng đạt N*b (tất cả các cạnh nguồn đều bão hòa).
        # Cạnh paper -> reviewer, capacity 1: chỉ tạo trên L(i) từ CSR,
        # mỗi reviewer chỉ được giao một lần cho cùng paper.
        # Cạnh reviewer -> sink, capacity K: giới hạn workload của reviewer.
        # Khởi tạo K=N; binary search sẽ cập nhật đúng nhóm cạnh cuối này.
        tails = np.concatenate((np.zeros(n, dtype=np.int32),
                                np.repeat(papers, np.diff(instance.paper_offsets)), reviewers))
        heads = np.concatenate((papers, (instance.reviewer_indices + n + 1).astype(np.int32),
                                np.full(m, self._sink, dtype=np.int32)))
        capacities = np.concatenate((np.full(n, b, dtype=np.int64),
                                     np.ones(e, dtype=np.int64), np.full(m, n, dtype=np.int64)))
        self._flow = _new_flow()
        # Thêm cạnh theo mảng, tránh gọi Python một lần cho từng cạnh.
        arcs = np.asarray(self._flow.add_arcs_with_capacity(tails, heads, capacities), dtype=np.int32)
        self._candidate_arcs = arcs[n:n + e]
        self._sink_arcs = arcs[n + e:]
        self._n_arcs = int(arcs.size)
        self._batch_update = hasattr(self._flow, 'set_arcs_capacity')

        # Cận dưới ban đầu: trung bình workload làm tròn lên.
        # Giữ đúng khoảng tìm kiếm baseline trong project_plan.md, không thêm bound riêng.
        self._lo, self._hi = (self._demand + m - 1) // m, n
        self._state = 'built'

    def solve(self) -> None:
        if getattr(self, '_state', None) != 'built':
            raise RuntimeError('call build() before solve(); rebuild for another run')
        # Nếu có paper thiếu ứng viên, không thể phân đủ b reviewer khác nhau.
        if self._instance.insufficient_candidate_papers().size:
            self._status = SolverStatus.INFEASIBLE
            self._stop_reason = 'insufficient_candidates'
            self._state = 'solved'
            return

        # Tính đơn điệu: khả thi tại K => khả thi tại mọi K lớn hơn.
        # Chỉ nâng cận dưới khi max flow đã chứng minh không đủ N*b.
        while self._lo <= self._hi:
            # SimpleMaxFlow không có time-limit nội bộ. Kiểm tra giữa các lần giải;
            # hard timeout toàn process vẫn do Evaluation Engine M05 đảm nhiệm.
            if perf_counter() - self._started >= self._config.time_limit_sec:
                self._status = SolverStatus.TIMEOUT
                self._stop_reason = 'budget_exhausted_between_flow_calls'
                break
            k = (self._lo + self._hi) // 2
            # Giữ nguyên topology, chỉ thay đổi capacity reviewer -> sink thành K.
            if self._batch_update:
                self._flow.set_arcs_capacity(self._sink_arcs, np.full(self._sink_arcs.size, k, dtype=np.int64))
            else:
                for arc in self._sink_arcs:
                    self._flow.set_arc_capacity(int(arc), k)

            # Max flow tính số review lớn nhất có thể phân ở giới hạn K này.
            status = self._flow.solve(self._source, self._sink)
            if status != self._flow.OPTIMAL:
                # Backend không chứng minh max flow: không được suy ra infeasible.
                self._status = SolverStatus.ERROR
                self._stop_reason = f'nonoptimal_maxflow_status: {status}'
                break
            value = int(self._flow.optimal_flow())
            feasible = value == self._demand
            self._probes.append({'k': k, 'flow': value, 'feasible': feasible})
            if feasible:
                # Lưu ngay luồng trên các cạnh paper -> reviewer. Lần solve sau
                # sẽ ghi đè luồng của backend, nên phải giữ bản sao incumbent.
                self._best_flows = np.asarray(self._flow.flows(self._candidate_arcs), dtype=np.int64).copy()
                self._best_k = k
                self._hi = k - 1
            else:
                # Min-cut chứng minh không thể phân đủ review với K hiện tại.
                self._lo = k + 1
        else:
            # Khi khoảng tìm kiếm rỗng, K tốt nhất đã được chứng minh tối ưu.
            # Với mọi paper đủ b ứng viên, K=N chắc chắn khả thi; nếu backend
            # không tìm ra incumbent ở bất kỳ K nào thì đó là lỗi không nhất quán.
            if self._best_k is None:
                self._status = SolverStatus.ERROR
                self._stop_reason = 'no_incumbent_despite_structural_feasibility'
            else:
                self._status = SolverStatus.OPTIMAL
        self._state = 'solved'

    def extract(self) -> SolverResult:
        if getattr(self, '_state', None) != 'solved':
            raise RuntimeError('call solve() before extract()')
        diagnostics = {
            'backend': 'OR-Tools SimpleMaxFlow', 'n_nodes': self._sink + 1,
            'n_arcs': self._n_arcs, 'n_flow_calls': len(self._probes),
            'probes': self._probes, 'best_feasible_k': self._best_k,
            'batch_capacity_update': self._batch_update, 'stop_reason': self._stop_reason,
            'seed': int(self._config.seed), 'seed_used': False,
            'num_threads': int(self._config.num_threads),
            'time_limit_sec': float(self._config.time_limit_sec),
        }
        if self._status in (SolverStatus.ERROR, SolverStatus.INFEASIBLE):
            return SolverResult(None, self._status, None, None, diagnostics)
        bound = float(self._lo)
        if self._best_flows is None:
            return SolverResult(None, self._status, None, bound, diagnostics)

        # Luồng 1 trên cạnh paper i -> reviewer j tương đương x_ij=1.
        # CSR lưu cạnh theo từng paper; kiểm tra đúng b lựa chọn trên từng hàng
        # trước khi chuyển về ma trận assignment chuẩn N x b.
        inst = self._instance
        assignment = np.empty((inst.n_papers, inst.reviews_per_paper), dtype=np.int64)
        for i in range(inst.n_papers):
            start, end = inst.paper_offsets[i:i+2]
            flows = self._best_flows[start:end]
            if not np.all((flows == 0) | (flows == 1)) or np.count_nonzero(flows) != inst.reviews_per_paper:
                diagnostics['stop_reason'] = f'invalid_candidate_flow_paper_{i}'
                return SolverResult(None, SolverStatus.ERROR, None, bound, diagnostics)
            assignment[i] = np.sort(inst.reviewer_indices[start:end][flows == 1])

        # Objective là workload thực tế của incumbent, không phải K nếu K còn slack.
        # Evaluation Engine sẽ kiểm tra độc lập nghiệm và objective một lần nữa.
        objective = int(np.bincount(assignment.ravel(), minlength=inst.n_reviewers).max())
        if objective > self._best_k or objective < self._lo or (
                self._status == SolverStatus.OPTIMAL and objective != self._best_k):
            diagnostics['stop_reason'] = 'inconsistent_incumbent_or_certificate'
            return SolverResult(None, SolverStatus.ERROR, None, bound, diagnostics)
        return SolverResult(assignment, self._status, objective, bound, diagnostics)
