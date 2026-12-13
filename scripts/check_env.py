"""Check core dependencies and (optionally) future OR-Tools backends."""
import argparse
import importlib.metadata as md
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--core-only", action="store_true")
    args = p.parse_args()
    if not (3, 11) <= sys.version_info[:2] < (3, 14):
        raise SystemExit("Use Python 3.11–3.13; recommended 3.12")
    names = ["numpy", "PyYAML", "pytest"]
    if not args.core_only:
        names += ["scipy", "pandas", "psutil", "ortools"]
    print(sys.version)
    for name in names:
        print(f"{name}=={md.version(name)}")
    if not args.core_only:
        from ortools.linear_solver import pywraplp
        from ortools.sat.python import cp_model
        from ortools.graph.python import max_flow
        for name in ("SCIP", "GLOP"):
            solver = pywraplp.Solver.CreateSolver(name)
            if solver is None:
                raise SystemExit(f"Backend unavailable: {name}")
            print(solver.SolverVersion())
        cp_model.CpSolver()
        max_flow.SimpleMaxFlow()
        print("CP-SAT / SimpleMaxFlow import OK")
    print("Environment check passed")


if __name__ == "__main__":
    main()
