"""B03: custom exact depth-first branch and bound, iterative stack."""
from itertools import combinations
from src.solvers._assignment_search import SearchSolver, AssignmentState, greedy


class B03BranchBound(SearchSolver):
    def solve(self):
        if not self.begin():
            return
        # B04 tạo incumbent hợp lệ; chi phí khởi tạo thuộc solve của B03.
        state = greedy(self)
        if state is None:
            self.finish(reason='time_budget_initialization')
            return
        self.remember(state)
        loads = [0]*self.m
        assigned = [None]*self.n
        self.diag.update(nodes=0, pruned=0, incumbent_initial=self.best_score[0])
        # Mỗi frame lưu iterator tổ hợp b reviewer của một paper.
        # Dùng stack tường minh để không đụng recursion limit ở dataset lớn.
        def choices(depth):
            i = self.order[depth]
            # Chỉ xét reviewer có thể nhận thêm tải mà vẫn cải thiện incumbent.
            eligible = [j for j in self.rows[i] if loads[j]+1 < self.best_score[0]]
            eligible.sort(key=lambda j: (loads[j], self.degree[j], j))
            return iter(combinations(eligible, self.b))

        stack = [choices(0)]
        while stack and not self.expired() and self.best_score[0] > self.lb:
            depth = len(stack)-1
            i = self.order[depth]
            # Khi quay lui, hoàn tác quyết định trước của cùng paper.
            if assigned[i] is not None:
                for j in assigned[i]:
                    loads[j] -= 1
                assigned[i] = None
            row = next(stack[-1], None)
            if row is None:
                stack.pop()
                continue
            self.diag['nodes'] += 1
            # Cận dưới tại node = max(tải hiện tại, ceil(Nb/M)).
            # Iterator cũ có thể được tạo trước khi incumbent được cải thiện.
            bound = max(self.lb, max(loads), max(loads[j]+1 for j in row))
            if bound >= self.best_score[0]:
                self.diag['pruned'] += 1
                continue
            assigned[i] = row
            for j in row:
                loads[j] += 1
            if depth+1 == self.n:
                self.remember(AssignmentState(assigned, self.m))
            else:
                stack.append(choices(depth+1))
        # Hết toàn bộ cây hoặc chạm cận: chứng minh optimal. Timeout giữ incumbent.
        proven = not stack or self.best_score[0] == self.lb
        self.finish('OPTIMAL' if proven else 'TIMEOUT',
                    'tree_exhausted_or_bound' if proven else 'time_budget')
