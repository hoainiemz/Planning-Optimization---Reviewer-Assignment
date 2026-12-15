"""B05: bounded alternating-path local search, adapted from Harvey ASM2."""
from src.solvers._assignment_search import SearchSolver, greedy


def reducing_path(solver, state):
    # Đồ thị residual: reviewer -> paper qua cạnh đã chọn;
    # paper -> reviewer qua cạnh ứng viên chưa chọn. Tìm đường đơn bằng DFS.
    for root in sorted(range(solver.m), key=lambda j: (-state.loads[j], j)):
        if solver.expired():
            return None, False
        if state.loads[root] < 2:
            break
        start = solver.n + root
        parent = {start: None}
        stack = [start]
        while stack:
            if solver.expired():
                return None, False
            u = stack.pop()
            if u >= solver.n:
                j = u-solver.n
                if state.loads[root] >= state.loads[j]+2:
                    # Lật các cạnh dọc đường, tải giảm 1 ở root và tăng 1 ở j.
                    path = [u]
                    while parent[path[-1]] is not None:
                        path.append(parent[path[-1]])
                    path.reverse()
                    return [(path[k+1], path[k]-solver.n, path[k+2]-solver.n)
                            for k in range(0, len(path)-2, 2)], True
                neighbors = sorted(state.papers[j])
            else:
                neighbors = [solver.n+j for j in solver.rows[u] if j not in state.rows[u]]
            for v in reversed(neighbors):
                if v not in parent:
                    parent[v] = u
                    stack.append(v)
    return None, True


class B05LocalSearch(SearchSolver):
    def solve(self):
        if not self.begin():
            return
        state = greedy(self)
        if state is None:
            self.finish(reason='time_budget_initialization')
            return
        self.remember(state)
        self.diag.update(accepted_paths=0, longest_path=0)
        reason = 'lower_bound'
        while state.maximum > self.lb:
            moves, complete = reducing_path(self, state)
            if moves is None:
                reason = 'no_reducing_path' if complete else 'time_budget'
                break
            # Đường giảm cost có delta sum(w²) < 0, max workload không tăng.
            state.apply(moves)
            self.diag['accepted_paths'] += 1
            self.diag['longest_path'] = max(self.diag['longest_path'], len(moves))
            self.remember(state)
        # Không tự nhận optimal dựa trên định lý b=1; chỉ chứng minh bằng cận chung.
        self.finish(reason=reason)
