# D02 — AAMAS 2021 (derived PC-only cohort)

## Source and policy

- PrefLib dataset 00037, AAMAS 2021, files `00037-00000003.cat` and `00037-00000003.csv`.
- SHA-256 and byte sizes of the provided source files are pinned in `configs/datasets/aamas_source.json`. No upstream commit is claimed.
- CSV identifies 596 PC and 71 SPC. CAT contains complete categorized profiles; its `no` group includes unrecorded pairs from CSV. Both representations match as multisets of 667 profiles.
- Use PC only, Yes/Maybe only; exclude conflict, No and missing bids. No top-K. No affinity objective.
- All 526 papers with b=3 are structurally infeasible: 16 have fewer than 3 PC candidates; even using PC+SPC, 10 would be insufficient. Drop the 16 PC-insufficient papers, record original IDs, retain all 596 PC reviewers. This is a derived cohort, not the full conference instance.
- Without reviewer capacity constraints other than the optimized maximum workload, every retained paper can be assigned independently, so candidate count >= b establishes existence of a feasible assignment. It does not prove the optimal max load.

## Verified statistics

| Quantity | Value |
|---|---:|
| Raw papers | 526 |
| Raw reviewers | 667 |
| CSV explicit Yes / Maybe / Conflict / No | 6665 / 6253 / 2945 / 0 |
| Missing pairs | 334979 |
| PC eligible edges before filtering | 10724 |
| Removed papers | 16 |
| Removed eligible edges | 23 |
| Retained papers | 510 |
| Retained reviewers (active) | 596 (596) |
| Retained eligible edges | 10701 |
| Required reviews | 1530 |
| Candidates per paper min / mean / max | 3 / 20.98235 / 67 |
| Density | 3.52053% |
| Elementary lower bound | 3 |

Original dropped paper IDs (1-based): 78, 86, 93, 106, 142, 177, 188, 223, 283, 298, 333, 342, 409, 416, 431, 439. All original IDs and source-to-CSR mappings are saved in metadata. Canonical CSR IDs are zero-based.

## Protocol

Use `configs/experiments/aamas_all_baselines.yaml`: 10 existing solvers, 5 runs each, 1 thread, same seeds and parameters as MIDL, 180 s total runtime limit per run. 180 s is a proposed dataset-specific budget, not a measured requirement. Total runtime includes build, solve, extract. B10 supplies reference only after solver runs. No smoke or pilot runs required.

No solver changes. MIDL results remain separate. No claim about AAMAS solver performance or optimum prior to official runs.
