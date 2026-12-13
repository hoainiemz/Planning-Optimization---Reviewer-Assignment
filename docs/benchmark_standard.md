# Benchmark Framework — Chuẩn triển khai

## 1. Kiến trúc tổng thể

![Kiến trúc tổng thể](figures/01_architecture.svg)

*Mọi dataset và thuật toán giao tiếp thông qua hai chuẩn dữ liệu chung. Proposed Method sau này cũng tuân theo đúng giao diện này.*

Hệ thống được chia thành 5 thành phần độc lập:

| Thành phần | Nhiệm vụ |
|---|---|
| Dataset Adapter | Đọc và chuẩn hóa dữ liệu gốc |
| Standard Instance | Biểu diễn bài toán thống nhất |
| Solver | Triển khai thuật toán tối ưu |
| Validator | Kiểm tra tính hợp lệ của nghiệm |
| Evaluation Engine | Đo metrics, chạy thực nghiệm và tổng hợp kết quả |

## 2. Chuẩn biểu diễn dữ liệu đầu vào

### 2.1. Mathematical representation

Mọi dataset sau khi preprocessing đều phải đưa về cùng một bài toán:

$$
\mathcal I=(N,M,b,L)
$$

| Ký hiệu | Ý nghĩa |
|---|---|
| $N$ | Số lượng paper |
| $M$ | Số lượng reviewer |
| $b$ | Số reviewer cần phân cho mỗi paper |
| $L(i)$ | Tập reviewer có thể review paper $i$ |
| $E$ | Tổng số cặp paper–reviewer hợp lệ |

$$
E=\sum_{i=0}^{N-1}|L(i)|
$$

Không đưa affinity score vào hàm mục tiêu của solver, vì bài toán gốc chỉ quan tâm đến tính hợp lệ và cân bằng workload.

Affinity score chỉ được sử dụng tại bước preprocessing để xây dựng $L(i)$.

### 2.2. Data structure

Có ba cách biểu diễn đáng cân nhắc:

| Representation | Bộ nhớ | Đánh giá |
|---|---|---|
| Dense matrix | $O(NM)$ | Không nên dùng làm chuẩn |
| Adjacency list | $O(N+E)$ | Dễ triển khai |
| Compressed Sparse Row (CSR) | $O(N+E)$ | **Đề xuất sử dụng** |

Mình chọn CSR vì sau này chúng ta sẽ chạy trên những dataset lớn hơn MIDL rất nhiều, đồng thời cần đánh giá cả peak memory.

Ví dụ, có ba paper và năm reviewer:

![Biểu diễn CSR](figures/02_csr.svg)

*Paper i lấy danh sách reviewer từ reviewer_indices[paper_offsets[i]:paper_offsets[i+1]].*

Định nghĩa class dùng chung:

```python
@dataclass(frozen=True)
class ProblemInstance:
    instance_id: str

    n_papers: int
    n_reviewers: int
    reviews_per_paper: int

    paper_offsets: np.ndarray
    reviewer_indices: np.ndarray

    def candidates(self, paper_id: int):
        start = self.paper_offsets[paper_id]
        end = self.paper_offsets[paper_id + 1]

        return self.reviewer_indices[start:end]
```

Mọi thuật toán đều nhận `ProblemInstance`. Nếu một thuật toán cần biểu diễn riêng, chẳng hạn residual graph của Maximum Flow, nó sẽ tự xây dựng từ instance này và thời gian chuyển đổi được tính vào runtime của thuật toán.

### 2.3. Chuẩn lưu trữ dataset

Mỗi instance đã preprocess được lưu thành:

```text
data/processed/midl_b3_k20/
├── instance.npz
└── metadata.json
```

`instance.npz` chứa các thông tin toán học cần thiết để giải bài toán.

`metadata.json` chứa thông tin phục vụ reproducibility:

```json
{
    "schema_version": 1,
    "instance_id": "midl_b3_k20",
    "dataset": "MIDL",
    "n_papers": 118,
    "n_reviewers": 177,
    "reviews_per_paper": 3,
    "preprocessing": {
        "method": "top_k_affinity",
        "k": 20
    }
}
```

Khi triển khai thực tế, metadata cần bổ sung source URL, source commit, checksum, quy tắc loại conflict, cách xử lý đồng điểm và số cạnh thực tế.

File này chỉ là ví dụ schema, chưa phải dữ liệu MIDL đã được preprocess.

## 3. Chuẩn biểu diễn đầu ra

Tất cả thuật toán đều phải trả về nghiệm dưới dạng:

$$
S\in\mathbb{Z}^{N\times b}
$$

Trong đó $S_{ik}$ là reviewer thứ $k$ được phân công cho paper $i$.

Ví dụ với $N=3,b=2$:

$$
S=\begin{bmatrix}
0&2\\
1&3\\
1&4
\end{bmatrix}
$$

![Workload tương ứng](figures/03_workload.svg)

Định nghĩa output chung:

```python
@dataclass
class SolverResult:
    assignment: np.ndarray | None

    status: str
    objective: int | None
    lower_bound: float | None

    diagnostics: dict
```

Các trạng thái chuẩn:

| Status | Ý nghĩa |
|---|---|
| `OPTIMAL` | Có nghiệm và chứng minh tối ưu |
| `FEASIBLE` | Có nghiệm hợp lệ, chưa chứng minh tối ưu |
| `INFEASIBLE` | Đã chứng minh vô nghiệm |
| `TIMEOUT` | Hết thời gian, có thể có incumbent |
| `UNKNOWN` | Chưa xác định được trạng thái bài toán |
| `ERROR` | Lỗi trong quá trình thực thi |

**Không tin tuyệt đối vào objective hoặc status mà solver tự báo cáo.** Evaluation Engine sẽ kiểm tra lại nghiệm và tính objective độc lập.

## 4. Chuẩn interface của mọi thuật toán

Mình đề xuất tất cả method kế thừa cùng một abstract class.

```python
class BaseSolver(ABC):

    @abstractmethod
    def build(self, instance, config):
        pass

    @abstractmethod
    def solve(self):
        pass

    @abstractmethod
    def extract(self) -> SolverResult:
        pass
```

Tách thành ba giai đoạn:

| Giai đoạn | Ví dụ đối với ILP |
|---|---|
| `build()` | Tạo biến, ràng buộc, objective |
| `solve()` | Gọi SCIP để tối ưu |
| `extract()` | Đọc nghiệm và chuyển về chuẩn chung |

Đối với heuristic, `build()` có thể khởi tạo cấu trúc dữ liệu; `solve()` thực hiện greedy hoặc local search; `extract()` trả về assignment.

Mọi cấu hình cũng được truyền qua chuẩn chung:

```python
@dataclass
class SolverConfig:
    seed: int
    time_limit_sec: float
    num_threads: int

    params: dict
```

Như vậy, muốn thêm B11 – Proposed Method thì chỉ cần implement class mới và đăng ký vào Solver Registry.

Không cần sửa dataset, validator hay evaluation engine.

## 5. Thiết kế hệ thống đo 5 metrics

Đây là phần mình nghĩ cần làm cẩn thận ngay từ đầu, tránh đến cuối project mới phải sửa lại tất cả các thuật toán.

### Metric 1 — Feasibility

Xây dựng một validator hoàn toàn độc lập với solver.

```python
validate(instance, assignment)
```

Validator phải kiểm tra:

- Kích thước nghiệm đúng $N\times b$.
- Reviewer ID nằm trong miền hợp lệ.
- Mỗi paper được phân đúng $b$ reviewer khác nhau.
- Mọi reviewer được phân cho paper $i$ đều thuộc $L(i)$.

Nếu không có nghiệm hoặc nghiệm không hợp lệ, không đưa objective của nghiệm đó vào bảng so sánh chất lượng.

### Metric 2 — Maximum workload

Tính lại trực tiếp từ assignment:

```python
workloads = np.bincount(
    assignment.flatten(),
    minlength=instance.n_reviewers
)

objective = workloads.max()
```

$$
z(S)=\max_j w_j
$$

Ngoài maximum workload, có thể lưu toàn bộ workload distribution để phân tích sau này, nhưng không bổ sung thành metric chính.

### Metric 3 — Optimality gap

Sử dụng B10 (Maximum Flow + Binary Search) để xác định nghiệm tối ưu tham chiếu $z^*$ cho từng instance.

$$
\operatorname{Gap}(S)=\frac{z(S)-z^*}{z^*}\times100\%
$$

Ví dụ:

![Optimality gap](figures/04_optimality_gap.svg)

Nếu B10 chưa chứng minh được tối ưu thì không sử dụng best-known solution như thể đó là $z^*$. Khi đó, lưu gap theo certified lower bound dưới một trường riêng.

Nghiệm tối ưu tham chiếu chỉ được cung cấp cho evaluation engine, không truyền vào heuristic để tránh tạo lợi thế không công bằng.

### Metric 4 — Runtime

$$
T_{\text{total}}=T_{\text{build}}+T_{\text{solve}}+T_{\text{extract}}
$$

![Phân rã runtime](figures/05_runtime.svg)

Đo bằng `time.perf_counter_ns()`.

Không tính thời gian tải dataset, preprocessing dataset, validation và ghi báo cáo vào runtime của solver. Những thời gian này có thể ghi riêng để phân tích end-to-end.

Việc tách ba thành phần rất hữu ích cho Proposed Method sau này. Chúng ta sẽ biết bottleneck nằm ở quá trình xây dựng mô hình hay thực sự nằm ở thuật toán tối ưu.

### Metric 5 — Peak memory

**Mỗi lần chạy thuật toán nên được thực thi trong một process riêng.**

![Isolated process runner](figures/06_peak_memory.svg)

*Các process được chạy lần lượt trong benchmark chính thức để hạn chế tranh chấp tài nguyên.*

Đề xuất sử dụng:

- `resource.getrusage()` trên Linux để đo peak RSS của worker.
- `psutil` để theo dõi bộ nhớ và process con nếu cần.
- Fresh process cho từng lần thực nghiệm.
- Ghi thêm baseline RSS trước khi build model để hỗ trợ phân tích overhead.

Không nên chỉ dùng `tracemalloc`, vì các solver như SCIP, CP-SAT và Maximum Flow sử dụng code native C/C++, có thể cấp phát bộ nhớ bên ngoài Python.

Peak RSS toàn process là metric chính. Nếu một solver tạo process con, cần đo thêm toàn process tree và công bố cách đo nhất quán; phương pháp lấy mẫu có thể bỏ sót các đỉnh bộ nhớ rất ngắn.

## 6. Cấu trúc repository đề xuất

```text
reviewer-assignment/
│
├── configs/
│   ├── datasets/
│   │   └── midl.yaml
│   ├── solvers/
│   └── experiments/
│       └── midl_pilot.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── core/
│   │   ├── instance.py
│   │   ├── solution.py
│   │   ├── config.py
│   │   └── validator.py
│   │
│   ├── datasets/
│   │   ├── base.py
│   │   ├── midl.py
│   │   ├── aamas.py
│   │   ├── iclr.py
│   │   └── cvpr.py
│   │
│   ├── solvers/
│   │   ├── base.py
│   │   ├── registry.py
│   │   ├── b01_ilp.py
│   │   ├── b02_cp.py
│   │   ├── b03_branch_bound.py
│   │   ├── b04_greedy.py
│   │   ├── b05_local_search.py
│   │   ├── b06_tabu_search.py
│   │   ├── b07_simulated_annealing.py
│   │   ├── b08_vns.py
│   │   ├── b09_lp_recovery.py
│   │   └── b10_maxflow.py
│   │
│   ├── evaluation/
│   │   ├── runner.py
│   │   ├── worker.py
│   │   ├── metrics.py
│   │   ├── profiler.py
│   │   └── aggregate.py
│   │
│   └── cli.py
│
├── tests/
├── results/
├── docs/
│   ├── project_plan.md
│   ├── data_standard.md
│   └── baseline_specs/
│
├── requirements.txt
└── README.md
```

Cấu trúc này không phụ thuộc vào MIDL. MIDL chỉ là một adapter trong thư mục `datasets`.

## 7. Chuẩn lưu kết quả thực nghiệm

Mỗi lần chạy sẽ sinh ra một bản ghi kết quả riêng:

```json
{
    "instance_id": "midl_b3_k20",
    "solver_id": "B10",
    "seed": 42,
    "status": "OPTIMAL",
    "metrics": {
        "feasibility": true,
        "maximum_load": 2,
        "optimality_gap_pct": 0.0,
        "runtime_sec": 0.025,
        "peak_memory_mb": 48.2
    },
    "timing": {
        "build_sec": 0.005,
        "solve_sec": 0.018,
        "extract_sec": 0.002
    }
}
```

Đây là **kết quả giả định để minh họa schema**, không phải kết quả đã chạy.

Thư mục results:

```text
results/midl_pilot/
├── experiment_config.yaml
├── environment.json
├── reference_optima.json
├── runs/
│   ├── midl_b3_k20/
│   │   ├── B01/
│   │   ├── B02/
│   │   └── B10/
│   └── ...
├── raw_results.csv
└── summary.csv
```

Lưu cả nghiệm assignment của từng run để có thể kiểm tra lại mà không phải chạy lại solver.

Bảng báo cáo tự động cuối cùng sẽ có dạng:

| Method | Feasible rate ↑ | Max load ↓ | Gap ↓ | Runtime ↓ | Memory ↓ |
|---|---:|---:|---:|---:|---:|
| B01 – ILP | — | — | — | — | — |
| B02 – CP | — | — | — | — | — |
| B03 – B&B | — | — | — | — | — |
| B04 – Greedy | — | — | — | — | — |
| B05 – LS | — | — | — | — | — |
| B06 – TS | — | — | — | — | — |
| B07 – SA | — | — | — | — | — |
| B08 – VNS | — | — | — | — | — |
| B09 – LP | — | — | — | — | — |
| B10 – Flow | — | — | — | — | — |

Báo cáo mean và standard deviation đối với các thuật toán ngẫu nhiên; thống kê chất lượng nghiệm trên các run hợp lệ và luôn đi kèm feasible rate để tránh che giấu những lần chạy thất bại.
