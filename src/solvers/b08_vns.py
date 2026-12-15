"""B08: Lusa & Potts (2008), GVNS + VND with five adapted neighborhoods."""
from src.solvers._assignment_search import SearchSolver, greedy, relocation, swap


def cluster(solver, state, kind):
    # N3: cùng reviewer nguồn -> một reviewer đích.
    # N4: nhiều reviewer nguồn -> một reviewer đích.
    # N5: giải phóng toàn bộ paper của một reviewer nguồn nếu có thể.
    rng = solver.rng
    source = rng.randrange(solver.m)
    dest = rng.randrange(solver.m)
    if kind == 5:
        # Ưu tiên reviewer có tải (không làm một bước rỗng).
        nonempty = [j for j, w in enumerate(state.loads) if w]
        if not nonempty:
            return []
        source = rng.choice(nonempty)
        tmp = state.copy()
        moves = []
        # Reallocate lần lượt tất cả task ở nguồn; chọn đích tốt nhất theo workload.
        for i in sorted(state.papers[source]):
            if solver.expired():
                return []
            options = sorted(solver.allowed[i]-tmp.rows[i])
            if not options:
                return []  # Không trả partial emptying.
            new = min(options, key=lambda j: (tmp.preview([(i, source, j)]), j))
            move = (i, source, new)
            tmp.apply([move])
            moves.append(move)
        return moves
    if kind == 3 and source == dest:
        return []
    # Chọn task seed như Figure 3/4; không còn communication/assignment cost.
    # Tập ứng viên phải hợp lệ; mỗi paper chuyển tối đa một lượt review tới đích.
    pool = ([(i, source, dest) for i in sorted(state.papers[source])
             if dest in solver.allowed[i] and dest not in state.rows[i]] if kind == 3 else
            [(i, old, dest) for i in range(solver.n)
             if dest in solver.allowed[i] and dest not in state.rows[i]
             for old in sorted(state.rows[i])])
    if not pool or solver.expired():
        return []
    # 0.7 seed probability từ paper; random shake vẫn có thể đi lên.
    if rng.random() > .7:
        return []
    tmp = state.copy()
    first = rng.choice(pool)
    moves = [first]
    tmp.apply([first])
    used = {first[0]}
    # Tăng cluster khi làm tốt hơn score workload; bounded cluster size để kiểm soát cost.
    while len(moves) < solver.params['cluster_size'] and not solver.expired():
        candidates = [v for v in pool if v[0] not in used]
        if not candidates:
            break
        chosen = None
        best = tmp.score()
        for v in candidates:
            if solver.expired():
                break
            score = tmp.preview([v])
            if score < best:
                best, chosen = score, v
        if chosen is None:
            break
        tmp.apply([chosen])
        moves.append(chosen)
        used.add(chosen[0])
    return moves


def neighbor(solver, state, k):
    if k == 1:
        return relocation(solver, state)
    if k == 2:
        return swap(solver, state)
    return cluster(solver, state, k)


class B08VNS(SearchSolver):
    defaults = dict(neighborhood_samples=12, cluster_size=8, max_no_improve=20)

    def vnd(self, state):
        # Variable Neighborhood Descent: best improvement trong mẫu Nu;
        # khi cải thiện reset u=1, nếu không thì thử neighborhood tiếp theo.
        u = 1
        while u <= 5 and not self.expired() and state.maximum > self.lb:
            best_score = state.score()
            best_moves = None
            for _ in range(self.params['neighborhood_samples']):
                if self.expired():
                    break
                moves = neighbor(self, state, u)
                if moves:
                    self.diag['evaluated_neighbors'] += 1
                    score = state.preview(moves)
                    if score < best_score:
                        best_score, best_moves = score, moves
            if best_moves is not None:
                state.apply(best_moves)
                self.remember(state)
                u = 1
            else:
                u += 1
        return state

    def solve(self):
        if not self.begin():
            return
        # Bài gốc khởi tạo bằng cluster theo fixed/communication cost; ở đây dùng
        # greedy workload vì hai loại cost không tồn tại trong ProblemInstance.
        state = greedy(self)
        if state is None:
            self.finish(reason='time_budget_initialization')
            return
        self.remember(state)
        self.diag.update(shakes=0, evaluated_neighbors=0, neighborhood_hits=[0]*5)
        state = self.vnd(state)
        stale = 0
        # GVNS: shaking ngẫu nhiên, VND, chấp nhận khi cải thiện; reset u về 1.
        while stale < self.params['max_no_improve'] and not self.expired() and self.best_score[0] > self.lb:
            u = 1
            improved = False
            while u <= 5 and not self.expired() and self.best_score[0] > self.lb:
                moves = neighbor(self, state, u)
                if not moves:
                    u += 1
                    continue
                self.diag['shakes'] += 1
                self.diag['neighborhood_hits'][u-1] += 1
                trial = state.copy()
                trial.apply(moves)
                self.remember(trial)
                trial = self.vnd(trial)
                if trial.score() < state.score():
                    state = trial
                    improved = True
                    u = 1
                else:
                    u += 1
            stale = 0 if improved else stale+1
        self.diag['no_improvement_rounds'] = stale
        self.finish(reason='time_budget' if self.expired() else 'lower_bound' if self.best_score[0] == self.lb else 'no_improvement_limit')
