# Roadmap 01 — Handoff M00–M02

| Milestone | Trạng thái khi giao | Nghiệm thu tiếp trên máy người dùng |
|---|---|---|
| M00 — Setup | Skeleton, dependencies trực tiếp, env check, 2 MD gốc | Cài full requirements; check SCIP/GLOP/CP-SAT/Flow; git init và push |
| M01 — Core | Interfaces, CSR, serialization, validator, registry và unit tests | `python -m pytest -q` |
| M02 — Acquisition & inspection | Xác nhận danh sách upstream, commit, blob SHA; script download/inspect; test với dữ liệu tự tạo | Tải dữ liệu thật, đọc báo cáo và xác nhận ngữ nghĩa upstream |
| M03 trở đi | Chưa triển khai | Adapter → B01 → evaluation engine → smoke test → B10 |

## Verification khi đóng gói

- Python 3.13.5, NumPy 2.3.5, PyYAML 6.0.3, pytest 9.0.2.
- `python -m pytest -q`: 27 passed.
- `python -m scripts.check_env --core-only`: passed.
- OR-Tools chưa có trong môi trường đóng gói, không xác nhận được full environment hoặc SCIP.
- Network đến raw GitHub bị chặn trong môi trường đóng gói; chưa có dữ liệu MIDL thật, chưa thực hiện kiểm tra end-to-end qua mạng. Kiểm tra download/inspect bằng dữ liệu tự tạo (local path, checksum mismatch, NaN, negative values).
- Nguồn dữ liệu xác nhận qua GitHub API: `iesl/fair-matching`, commit `d91d907fc6313fa9d4e3a1839eb384c59279ba64`.
- Không có số liệu benchmark thật.

## Quyết định bổ sung (có thể review)

- Dùng Python 3.12 khuyến nghị; hỗ trợ 3.11–3.13. `requirements.txt` pin direct dependencies, chưa phải lockfile toàn bộ transitive dependencies.
- `ValidationResult` là kiểu kết quả validation bổ sung, giữ nguyên SolverResult trong spec.
- `BaseDatasetAdapter.preprocess(raw_dir, config)` trả instance + metadata; đây là chữ ký đề xuất vì spec chưa chốt adapter interface.
- CSR dùng int64, copy và read-only flag để hạn chế thay đổi vô ý. Empty candidate rows được giữ lại để kiểm tra infeasibility.
- MIDL b=3, K=20 và tie-break reviewer ID tăng dần là cấu hình nháp. Conflict policy để null đến khi xác minh nguồn. Không tự mặc định score 0 là conflict.
- SVG gốc của benchmark_standard không có trong upload nên không được tạo thay thế. Hai MD giữ nguyên.
