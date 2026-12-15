# D03 — ICLR 2018

Giải nén patch vào thư mục gốc reviewer-assignment đã có M03–M07 và B02–B09. Không sửa solver hoặc evaluation engine.

1. Đặt file gốc `iclr2018.npz` vào `data/raw/iclr2018/`.
2. `python -m scripts.preprocess_iclr`
3. `python -m src.cli benchmark --config configs/experiments/iclr_all_baselines.yaml`

Mặc định b=4, K=20, time limit 240 giây end-to-end, 1 thread, 50 runs. Không có smoke test. Khi đổi b/K, đồng bộ `reviews_per_paper`, `preprocessing.k`, `instance_id` trong `configs/datasets/iclr.yaml` và `instances`, `experiment_id` trong config benchmark. Yêu cầu 1 <= b <= K <= 2435. Không dùng --force trừ khi thực sự muốn tạo lại instance cùng ID.

Đã kiểm tra preprocessing trên file thật (911 paper, 2435 reviewer, 18220 cạnh, 430 reviewer cô lập, 0 paper bị loại) và 8 unit tests adapter. Chưa chạy solver. Gửi metadata.json, raw_results.csv, summary.csv, reference_optima.json, environment.json sau benchmark.
