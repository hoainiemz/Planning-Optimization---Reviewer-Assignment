"""B04: Harvey et al. (2006), greedy initialization của ASM2."""
from src.solvers._assignment_search import SearchSolver, greedy


class B04Greedy(SearchSolver):
    def solve(self):
        if not self.begin():
            return
        # Duyệt paper theo degree tăng; ưu tiên reviewer tải thấp (xem greedy chung).
        state = greedy(self)
        if state is not None:
            self.remember(state)
        # Chỉ OPTIMAL nếu nghiệm chạm cận dưới độc lập; greedy không tự chứng minh tối ưu.
        self.finish(reason='greedy_complete' if state is not None else 'time_budget')
