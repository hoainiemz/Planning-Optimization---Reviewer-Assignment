# IT4663 — Paper Reviewer Assignment

Starter repository v0.1.0 · Roadmap 01 · M00–M02

Bài toán đề tài 14: phân đúng b reviewer khác nhau thuộc L(i) cho mỗi paper i, tối thiểu hóa workload lớn nhất. Không dùng affinity trong objective.

## Tài liệu chuẩn

- [Project plan](docs/project_plan.md): 10 baselines, dataset, mục tiêu và fair evaluation.
- [Benchmark standard](docs/benchmark_standard.md): CSR, output, interfaces và metrics.
- [Milestone status](docs/milestone_status.md): phạm vi đã thực hiện và điều kiện nghiệm thu.

Hai file MD gốc được giữ nguyên byte. Các SVG mà benchmark_standard.md tham chiếu không có trong file upload; có thể bổ sung đúng các hình gốc vào `docs/figures/` sau.

## 1. Khởi tạo repository (Linux / WSL2)

Giải nén ZIP, mở terminal ở thư mục `reviewer-assignment/` chứa README này. Khuyến nghị Python 3.12, hỗ trợ 3.11–3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m scripts.check_env
python -m pytest -q
```

Nếu chỉ muốn chạy M01 trước hoặc chưa cài được OR-Tools, dùng `python -m pip install -r requirements-core.txt` và `python -m scripts.check_env --core-only`. B01/B10 vẫn chưa được implement; OR-Tools chỉ được chuẩn bị môi trường.

Trên Windows PowerShell, thay `source .venv/bin/activate` bằng `.\.venv\Scripts\Activate.ps1`. Các lệnh Python khác giữ nguyên. Khi benchmark chính thức, khuyến nghị Linux/WSL2 để đo RSS nhất quán.

Khởi tạo Git nếu chưa có:

```bash
git init -b main
git add .
git commit -m "Initialize reviewer assignment benchmark framework"
```

Tạo repo trống trên GitHub (không tạo README trước) rồi thay URL bên dưới bằng URL thật:

```bash
git remote add origin <YOUR_REPO_URL>
git push -u origin main
```

## 2. M02 — Tải và khảo sát dữ liệu MIDL

Chạy từ root repo khi đã activate môi trường:

```bash
python -m scripts.download_midl
python -m scripts.inspect_midl
```

Downloader lấy 4 file `.npy` từ [iesl/fair-matching](https://github.com/iesl/fair-matching/tree/d91d907fc6313fa9d4e3a1839eb384c59279ba64/data/midl), kiểm tra kích thước và Git blob SHA-1 theo `configs/datasets/midl_source.json`. SHA-256 và URL của file thực tải được ghi vào `data/raw/midl/source_manifest.json`. Nếu file đã tồn tại, script xác minh thay vì tải lại; file sai checksum gây lỗi, không bị ghi đè âm thầm.

Sau khi chạy thành công:

```text
data/raw/midl/
  covs.npy
  loads.npy
  loads-lb.npy
  scores.npy
  source_manifest.json
docs/datasets/
  midl_inspection.md
  midl_inspection.json
```

Inspection báo shape, dtype, phạm vi, quantile, số giá trị âm/0/dương, NaN/Inf, checksum và hướng ma trận tương thích với kích thước. Đây là khảo sát thô, không tự coi score bằng 0 hoặc âm là conflict. Cần đọc code/data documentation upstream để xác nhận ngữ nghĩa trước M03. Con số 118 papers, 177 reviewers trong plan vẫn là kỳ vọng cho đến khi kiểm chứng dữ liệu thật.

Raw data, processed data và kết quả thực nghiệm được ignore mặc định. Hai báo cáo inspection trong docs có thể commit để chia sẻ:

```bash
git add docs/datasets/midl_inspection.md docs/datasets/midl_inspection.json
git commit -m "Inspect MIDL raw dataset"
git push
```

## 3. Cấu trúc và phạm vi

```text
configs/datasets/        # MIDL draft config + pinned source manifest
configs/solvers/         # dành cho M04+
configs/experiments/     # dành cho M05+
data/raw/                # nguyên bản, không commit mặc định
data/processed/          # CSR instances, M03+
docs/                    # 2 MD gốc và milestone status
scripts/                 # env check, MIDL download, inspection
src/core/                # ProblemInstance, SolverConfig, SolverResult, validator
src/datasets/            # BaseDatasetAdapter; chưa có MIDL adapter
src/solvers/             # BaseSolver, SolverRegistry rỗng
src/evaluation/          # dành cho M05+
tests/                   # unit tests
results/                 # dành cho benchmark thật
```

Input zero-based CSR. `ProblemInstance` kiểm tra cấu trúc, không loại bỏ instance vô nghiệm. `validate()` trả `ValidationResult` gồm feasible, objective, workloads, errors và không sử dụng objective/status từ solver. `save_instance()`/`load_instance()` sử dụng `instance.npz` + `metadata.json`.

## 4. Bước tiếp theo

Khi M02 hoàn thành: review `midl_inspection.md` và `midl_inspection.json`, xác nhận quy tắc conflict/missing, orientation, b và K. Sau đó triển khai M03 (MIDL adapter) và M04 (B01 sparse ILP/SCIP). Không chạy benchmark hay tạo số liệu giả ở starter này.
