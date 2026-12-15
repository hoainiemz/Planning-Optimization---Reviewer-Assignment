"""Chính sách loại baseline khỏi benchmark kể từ đợt synthetic v2."""

# Không phụ thuộc vào N, M hoặc kịch bản: chỉ so sánh tám baseline còn lại.
EXCLUDED_SOLVERS = ("B02", "B03")


def filter_benchmark_solvers(solvers):
    # Giữ nguyên thứ tự, seed và hyperparameter của mọi solver còn lại.
    kept = [item for item in solvers if item['solver_id'] not in EXCLUDED_SOLVERS]
    skipped = [sid for sid in EXCLUDED_SOLVERS
               if any(item['solver_id'] == sid for item in solvers)]
    return kept, skipped
