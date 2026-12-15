# Synthetic v2 — purpose-driven benchmark

Thay thế sáu scenario cũ bằng bốn scenario có mục đích rõ. Bài toán, CSR, validator, solver, runtime end-to-end, memory và B10 reference không đổi. Không phải bản tái hiện nguyên văn graph family của Harvey. Các giả thuyết độ khó cần kiểm chứng bằng benchmark; generator không chạy solver để lựa chọn seed/instance.

## Bốn kịch bản

| Scenario | Cấu hình đầu tiên | Mục đích |
|---|---|---|
| `tight` | N=M=1000, b=4, K=5 | Cân bằng tuyệt đối, rất ít lựa chọn; optimum được chứng nhận bằng planted assignment. |
| `chain` | N=M=1000, b=4, K=8, blocks=20 | Phụ thuộc có hướng qua chuỗi block; optimum b, không được dùng cạnh liên block tại optimum. |
| `overlap` | N=M=1000, b=4, K=10, groups=8, hot_fraction=.6 | Các pool chồng lấn, cận dưới toàn cục lỏng. |
| `large` | N=M=10000, b=4, K=50 | 500.000 cạnh, stress runtime/memory; có thể tăng đến 50.000 mỗi phía (2,5 triệu cạnh). |

### Công thức sinh

- `tight`: yêu cầu Nb chia hết M và b < K <= b+2. Gán Nb slot theo vòng tròn trên hoán vị reviewer (b ID phân biệt/paper), tải bằng Nb/M; bổ sung K-b cạnh ngẫu nhiên ngoài witness. Xáo paper ID. Validator kiểm chứng witness; không lưu witness vào NPZ hoặc đưa optimum vào solver.
- `chain`: yêu cầu N=M, blocks>=2, floor(N/blocks)>=K. Chia hai phía thành các block bằng kích thước tương ứng, hoán vị ID. Mỗi paper ở block g có b cạnh cyclic nội bộ, K-b cạnh tới block g+1 (block cuối có toàn bộ K cạnh nội bộ). Nghiệm chỉ dùng cạnh cyclic có tải b. Tại cap b, block cuối có nhu cầu bằng capacity, không có cạnh ra, nên không nhận được phân công từ block trước. Quy nạp ngược: mọi cạnh cross đều không được chọn tại optimum. Một assignment sử dụng bridge có thể cần tái phân công xuyên nhiều block; không khẳng định Greedy luôn chọn bridge hay bắt buộc có path dài đúng số block.
- `overlap`: chia M reviewer thành G block, pool của nhóm g là R_g ∪ R_(g+1 mod G). Đưa floor(N*hot_fraction) paper vào hai nhóm đầu, phần còn lại chia đều các nhóm khác. Mỗi paper chọn K cạnh không hoàn lại trong pool. Hai nhóm nóng chỉ dùng tối đa ba block reviewer. Cận dưới ceil(b*hot_papers / hot_reviewer_union) phải lớn hơn ceil(Nb/M); metadata cũng tính cận trên mọi khoảng nhóm liên tiếp theo vòng. Cận dưới không phải optimum, B10 xác nhận optimum khi chạy.
- `large`: mỗi paper chọn K reviewer ngẫu nhiên không hoàn lại trên M, không cài witness. Kịch bản đối chứng quy mô, không cam kết Greedy kém về chất lượng.

Tất cả giữ đúng NK cạnh, b<K<=M, không drop paper. Seed PCG64 mặc định 2027, metadata lưu phiên bản NumPy, thông số, checksum, thống kê và policy benchmark. Có thể thay đổi N/M cho tight (đúng điều kiện chia hết), overlap, large. Chain yêu cầu N=M để giữ chứng nhận.

## CLI

```powershell
python -m scripts.generate_synthetic --scenario tight --left 1000 --right 1000 --b 4 --k 5 --time-limit 180
python -m scripts.generate_synthetic --scenario chain --left 1000 --right 1000 --b 4 --k 8 --time-limit 180
python -m scripts.generate_synthetic --scenario overlap --left 1000 --right 1000 --b 4 --k 10 --time-limit 180
python -m scripts.generate_synthetic --scenario large --left 10000 --right 10000 --b 4 --k 50 --time-limit 300
```

Mỗi lệnh sinh `data/processed/<ID>/{instance.npz,metadata.json}` và `configs/experiments/synthetic/<ID>.yaml`, in sẵn lệnh benchmark. Có thể chỉnh `--seed`, `--blocks` (chain), `--groups` / `--hot-fraction` (overlap). ID chứa scenario, N/M/b/K/seed; tham số riêng phi mặc định thêm hash. Không tự ghi đè dataset hoặc YAML đã sinh, để không làm sai checksum của kết quả cũ. Muốn đổi riêng time limit của instance đã sinh thì chỉnh YAML experiment. Scenario v1 không còn hỗ trợ sinh mới; không xóa các artifact v1 đã sinh.

## Chính sách solver

- Mọi quy mô: B01 và B04–B10, 40 runs; B02/B03 không được đánh giá. Registry không đổi. Generator loại hai baseline ngay khi sinh YAML; runner cũng lọc mọi YAML cũ (kể cả real-world). Không gắn nhãn INFEASIBLE cho baseline bị loại. Nếu YAML có B02/B03, runner lưu `requested_experiment_config.yaml` (bản gốc), `experiment_config.yaml` (bản thực chạy), `benchmark_policy.json`. Không đổi metadata và kết quả lịch sử.
- Tất cả solver còn lại dùng chung time limit theo YAML, 1 thread, 5 runs/baseline, hyperparameters cũ. B10 vẫn là reference độc lập; metadata chứng nhận không cung cấp cho solver. Giữ cách đo total runtime. Không smoke benchmark.
- Nên chạy cùng các seed sinh đồ thị đã định trước (2027; mở rộng 2028, 2029 nếu cần), không lọc theo kết quả B04. So sánh độ khó và khả năng mở rộng riêng; không gộp baseline bị loại vào thống kê 0% feasibility.
