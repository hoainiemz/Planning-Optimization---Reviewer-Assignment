# MIDL raw-data inspection

Source commit: `d91d907fc6313fa9d4e3a1839eb384c59279ba64`

| File | Shape | Dtype | Min | Max | Negative | Zero | NaN | Inf |
|---|---|---|---:|---:|---:|---:|---:|---:|
| covs.npy | [118] | int64 | 3.0 | 3.0 | 0 | 0 | 0 | 0 |
| loads-lb.npy | [177] | int64 | 2.0 | 2.0 | 0 | 0 | 0 | 0 |
| loads.npy | [177] | int64 | 4.0 | 4.0 | 0 | 0 | 0 | 0 |
| scores.npy | [177, 118] | float64 | -1.0 | 1.0000000000000027 | 2380 | 6751 | 0 | 0 |

## Inferred dimensions (not yet confirmed)

```json
{
  "n_papers_from_covs_length": 118,
  "n_reviewers_from_loads_length": 177,
  "loads_lb_length": 177,
  "shape_compatible_orientations": [
    "reviewer_by_paper"
  ]
}
```

## Limitations

- Dimensions/orientation inferred from array shapes; confirm semantics in upstream code.
- Negative, zero and nonfinite counts are descriptive, not a conflict mask.
- No adapter, candidate selection or benchmark executed.

## Before implementing M03

- [ ] Confirm orientation and coverage/load semantics in upstream code.
- [ ] Establish whether conflicts or missing pairs are encoded; do not infer from score zero alone.
- [ ] Lock b, K and deterministic tie-breaking.
- [ ] Record any unavailable conflict metadata honestly.
