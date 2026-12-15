"""B06: adaptation of Kolasa & Król (2011), Algorithm 9."""
from collections import deque
from src.solvers._assignment_search import SearchSolver, random_initial, relocation, swap, undo


class B06TabuSearch(SearchSolver):
    defaults = dict(tabu_tenure=20, neighborhood_size=50, max_iterations=1000)

    def solve(self):
        if not self.begin():
            return
        # Random initial solution và bộ nhớ FIFO các nghiệm đã thăm (không phải move tabu).
        state = random_initial(self)
        if state is None:
            self.finish(reason='time_budget_initialization')
            return
        self.remember(state)
        tabu = deque([state.key()], maxlen=self.params['tabu_tenure'])
        iterations = tested = 0
        reason = 'iteration_limit'
        for _ in range(self.params['max_iterations']):
            if self.expired() or self.best_score[0] == self.lb:
                reason = 'time_budget' if self.expired() else 'lower_bound'
                break
            chosen = chosen_score = chosen_key = None
            # Algorithm 9: sinh tập láng giềng, chọn nghiệm tốt nhất không thuộc tabu.
            # SwitchMove gốc giữ nguyên tải; bổ sung relocation để z có thể thay đổi.
            for _ in range(self.params['neighborhood_size']):
                if self.expired():
                    break
                moves = (swap if self.rng.random() < .5 else relocation)(self, state)
                if not moves:
                    continue
                tested += 1
                score = state.preview(moves)
                state.apply(moves)
                key = state.key()
                undo(state, moves)
                if key not in tabu and (chosen_score is None or score < chosen_score):
                    chosen, chosen_score, chosen_key = moves, score, key
            if chosen is None:
                # Sample rỗng/tabu hết không chứng minh local optimum; tiếp tục lấy mẫu.
                iterations += 1
                continue
            # Chấp nhận cả bước xấu hơn để thoát local optimum; lưu best riêng.
            state.apply(chosen)
            tabu.append(chosen_key)
            self.remember(state)
            iterations += 1
        self.diag.update(iterations=iterations, evaluated_neighbors=tested,
                         tabu_tenure=self.params['tabu_tenure'])
        self.finish(reason="time_budget" if self.expired() else reason)
