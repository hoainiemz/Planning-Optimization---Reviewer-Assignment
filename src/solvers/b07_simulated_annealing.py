"""B07: Chown, Cook & Wilding (2018), adapted sampling and cooling."""
import math
from src.solvers._assignment_search import SearchSolver, random_initial, relocation


class B07SimulatedAnnealing(SearchSolver):
    defaults = dict(initial_temperature=5.0, temperature_step=0.05,
                    attempts_per_assignment=10, accepted_per_assignment=1,
                    stage_cap_multiplier=5)

    def solve(self):
        if not self.begin():
            return
        # Không có giới hạn supervisor cố định trong đề tài: lấy b reviewer hợp lệ
        # ngay từ đầu, không cần Monte Carlo repair như bài gốc.
        state = random_initial(self)
        if state is None:
            self.finish(reason='time_budget_initialization')
            return
        self.remember(state)
        demand = self.n*self.b
        # E=z+sum(w²)/(N*Nb+1): hạng phụ <1, không lấn át mục tiêu chính z.
        scale = self.n*demand+1
        def energy(score):
            return score[0]+score[1]/scale
        attempted = accepted = stages = 0
        t0 = self.params['initial_temperature']
        step = self.params['temperature_step']
        minimum = self.params['attempts_per_assignment']*demand
        target = self.params['accepted_per_assignment']*demand
        cap = self.params['stage_cap_multiplier']*max(minimum, target)
        reason = 'cooling_complete'
        # Cooling tuyến tính như paper, với số bước rút gọn công bố trong spec.
        while True:
            temperature = max(0.0, t0-stages*step)
            if self.expired() or self.best_score[0] == self.lb:
                reason = 'time_budget' if self.expired() else 'lower_bound'
                break
            count = successes = 0
            # Đếm cả trial bị từ chối; giới hạn stage tránh vòng lặp vô hạn khi T=0.
            while (count < minimum or successes < target) and count < cap:
                if self.expired() or self.best_score[0] == self.lb:
                    break
                moves = relocation(self, state)
                count += 1
                attempted += 1
                if not moves:
                    continue
                score = state.preview(moves)
                delta = energy(score)-energy(state.score())
                # Metropolis: downhill luôn nhận; uphill nhận với xác suất exp(-delta/T).
                if delta <= 0 or (temperature > 0 and self.rng.random() < math.exp(-delta/temperature)):
                    state.apply(moves)
                    successes += 1
                    accepted += 1
                    self.remember(state)
            stages += 1
            if temperature == 0:
                break
        self.diag.update(attempted_moves=attempted, accepted_moves=accepted,
                         temperature_stages=stages)
        self.finish(reason="time_budget" if self.expired() else reason)
