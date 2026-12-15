# Synthetic generator v2 — chỉ tám baseline

Giải nén ZIP vào root repository, chọn Replace All. Bản này bao gồm đầy đủ generator v2 và chính sách benchmark mới; không sửa implementation solver, registry, dữ liệu hoặc kết quả cũ.

Mọi kích thước: chỉ B01, B04–B10 (40 runs nếu 5 run/baseline). Generator mới loại B02/B03 khỏi YAML. Runner cũng bỏ B02/B03 trước lập lịch kể cả khi YAML cũ còn hai ID đó; không cần sinh lại dữ liệu hoặc chỉnh YAML. Nếu YAML chỉ có B02/B03 thì báo lỗi trước khi chạy. Khi runner lọc, lưu YAML thực chạy cùng bản YAML yêu cầu gốc và benchmark_policy.json. Metadata cũ là snapshot tại lúc sinh dữ liệu, không bị ghi đè.

Các baseline bị loại là Not evaluated, không phải INFEASIBLE. Giữ nguyên time limit, seed, hyperparameter, runtime end-to-end, 1 thread và B10 reference. Không chạy smoke benchmark.

Cách dùng: `docs/datasets/SYNTHETIC.md`. Kiểm tra không chạy solver: `python -m pytest tests/test_synthetic.py tests/test_benchmark_policy.py -q`.
