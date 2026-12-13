"""Direct B01 smoke test; not the official M05 benchmark runner."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from src.core.config import SolverConfig, load_yaml
from src.core.instance import load_instance
from src.core.validator import validate
from src.solvers.registry import registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=Path, default=Path("data/processed/midl_b3_k20"))
    parser.add_argument("--config", type=Path, default=Path("configs/solvers/b01.yaml"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    # Đọc instance đã khóa; xác minh checksum NPZ nếu metadata có khai báo.
    metadata = json.loads((args.instance / "metadata.json").read_text(encoding="utf-8"))
    checksum = hashlib.sha256((args.instance / "instance.npz").read_bytes()).hexdigest()
    if metadata.get("instance_npz_sha256", checksum) != checksum:
        raise ValueError("instance.npz checksum mismatch")
    instance = load_instance(args.instance)
    settings = load_yaml(args.config)
    if settings.pop("solver_id") != "B01":
        raise ValueError("run_b01 requires solver_id: B01")
    config = SolverConfig(**settings)
    solver = registry.create("B01")

    # Mỗi lần chạy có thư mục riêng; không ghi đè kết quả cũ.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir or Path("results/m04_b01_smoke") / instance.instance_id / stamp
    output.mkdir(parents=True, exist_ok=False)
    timing = {"build_sec": None, "solve_sec": None, "extract_sec": None}
    record = {"instance_id": instance.instance_id, "instance_npz_sha256": checksum,
              "solver_id": "B01", "config": settings, "timing": timing,
              "run_type": "direct_smoke_test_not_official_benchmark"}
    exit_code = 0
    try:
        # Đo riêng từng pha; chưa bao gồm process isolation hoặc Peak RSS của M05.
        t = perf_counter_ns()
        solver.build(instance, config)
        timing["build_sec"] = (perf_counter_ns() - t) / 1e9
        t = perf_counter_ns()
        solver.solve()
        timing["solve_sec"] = (perf_counter_ns() - t) / 1e9
        t = perf_counter_ns()
        result = solver.extract()
        timing["extract_sec"] = (perf_counter_ns() - t) / 1e9

        # Validator độc lập kiểm tra nghiệm và tính lại maximum workload.
        checked = validate(instance, result.assignment)
        consistent = None if not checked.feasible else checked.objective == result.objective
        # Với FEASIBLE, z có thể lớn hơn max load thực tế (biến slack).
        # z nhỏ hơn workload hoặc OPTIMAL có z không khớp là lỗi nhất quán.
        bad_objective = checked.feasible and (
            result.objective is None or result.objective < checked.objective or
            (result.status == "OPTIMAL" and not consistent))
        effective_status = result.status
        if (result.status in ("OPTIMAL", "FEASIBLE") and not checked.feasible) or bad_objective:
            effective_status = "ERROR"
        record.update(status=effective_status, solver_status=result.status,
                      solver_objective=result.objective, lower_bound=result.lower_bound,
                      objective_matches_validator=consistent, diagnostics=result.diagnostics,
                      validation_errors=list(checked.errors),
                      metrics={"feasibility": checked.feasible,
                               "maximum_load": checked.objective,
                               "optimality_gap_pct": None,
                               "runtime_sec": sum(timing.values()),
                               "peak_memory_mb": None})
        if result.assignment is not None:
            np.save(output / "assignment.npy", result.assignment, allow_pickle=False)
        if checked.feasible:
            np.save(output / "workloads.npy", checked.workloads, allow_pickle=False)
        if effective_status == "ERROR" or not checked.feasible:
            exit_code = 1
    except Exception as exc:
        # Giữ lại thông tin lỗi để debug, không biến lỗi thực thi thành INFEASIBLE.
        record.update(status="ERROR", error=f"{type(exc).__name__}: {exc}",
                      metrics={"feasibility": False, "maximum_load": None,
                               "optimality_gap_pct": None, "runtime_sec": None,
                               "peak_memory_mb": None})
        exit_code = 1
    (output / "result.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2, allow_nan=False))
    print(f"Output: {output}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
