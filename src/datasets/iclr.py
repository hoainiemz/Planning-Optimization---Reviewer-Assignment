"""ICLR 2018: lọc conflict, top-K similarity và chuyển sang CSR."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from src.core.instance import ProblemInstance
from src.datasets.base import BaseDatasetAdapter
from src.datasets.midl import instance_sha256, _distribution, _positive_int

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'configs/datasets/iclr_source.json'
POLICY = dict(method='top_k_similarity', conflict_value=1,
              exclude_negative_scores=True, exclude_nonfinite_scores=True,
              allow_zero_scores=True, tie_breaking='reviewer_id_ascending',
              insufficient_papers='drop_and_record')


def build_cohort(scores, mask, b, k, instance_id):
    # Ma trận có M hàng reviewer và N cột paper. Mask=1 là conflict tác giả.
    b = _positive_int(b, 'reviews_per_paper')
    k = _positive_int(k, 'k')
    if (scores.ndim != 2 or not all(scores.shape) or scores.dtype.kind not in 'iuf'
            or mask.shape != scores.shape or mask.dtype.kind not in 'biu'
            or not np.all((mask == 0) | (mask == 1))):
        raise ValueError('Invalid similarity/mask matrices')
    m, n = scores.shape
    if not b <= k <= m:
        raise ValueError('Require 1 <= b <= k <= n_reviewers')
    # Loại conflict trước khi xếp hạng, giữ score=0 như MIDL; loại score lỗi/âm.
    finite = np.isfinite(scores)
    eligible = (mask == 0) & finite & (scores >= 0)
    if np.any(finite & (scores > 1)):
        raise ValueError('Similarity outside [0,1]')
    rows, kept, dropped = [], [], []
    for i in range(n):
        ids = np.flatnonzero(eligible[:, i])
        # Chọn tối đa K ứng viên theo điểm giảm dần, hòa điểm ưu tiên ID nhỏ.
        order = np.lexsort((ids, -scores[ids, i].astype(np.float64)))
        row = ids[order[:k]]
        # Không có nghiệm nếu |L(i)| < b; bỏ paper, lưu chỉ số cột gốc.
        if row.size < b:
            dropped.append(dict(source_paper_id=i, candidate_count=int(row.size)))
        else:
            kept.append(i)
            rows.append(row)
    if not kept:
        raise ValueError('No paper has enough eligible candidates')
    # Giữ cả reviewer cô lập để không âm thầm đổi mẫu số của benchmark.
    instance = ProblemInstance.from_candidates(instance_id, m, b, rows)
    degrees = np.diff(instance.paper_offsets)
    rdeg = np.bincount(instance.reviewer_indices, minlength=m)
    active = int(np.count_nonzero(rdeg))
    demand = instance.n_papers*b
    # Cận dưới đếm tải, không chạy solver và không dùng optimum tham chiếu.
    stats = dict(raw_papers=n, raw_reviewers=m, raw_pairs=m*n,
                 conflict_pairs=int(np.count_nonzero(mask)),
                 excluded_nonfinite=int(np.count_nonzero(~finite)),
                 excluded_negative_finite=int(np.count_nonzero(finite & (scores < 0))),
                 eligible_zero_scores=int(np.count_nonzero(eligible & (scores == 0))),
                 eligible_pairs_before_top_k=int(eligible.sum()),
                 eligible_count_before_top_k_per_paper=_distribution(eligible.sum(axis=0)),
                 dropped_papers=dropped, dropped_edges=sum(d['candidate_count'] for d in dropped),
                 selected_edges=instance.n_edges, selected_density=instance.n_edges/(instance.n_papers*m),
                 candidate_count_per_paper=_distribution(degrees),
                 candidate_count_per_reviewer=_distribution(rdeg),
                 insufficient_candidate_paper_ids=instance.insufficient_candidate_papers().tolist(),
                 isolated_reviewer_ids=np.flatnonzero(rdeg == 0).tolist(),
                 active_reviewers=active, required_assignments=demand,
                 average_load_lower_bound=(demand+m-1)//m,
                 active_reviewer_lower_bound=(demand+active-1)//active,
                 feasibility_status='FEASIBLE_BY_CANDIDATE_COUNT')
    return instance, dict(statistics=stats, source_paper_ids=kept,
                          source_reviewer_ids=list(range(m)))


class ICLRAdapter(BaseDatasetAdapter):
    def __init__(self, manifest_path=MANIFEST):
        self.manifest_path = Path(manifest_path)

    def preprocess(self, raw_dir, config):
        # Kiểm tra b, K và ID đồng bộ để mỗi cấu hình có thư mục riêng.
        b = _positive_int(config.get('reviews_per_paper'), 'reviews_per_paper')
        policy = config.get('preprocessing')
        if config.get('dataset') != 'ICLR2018' or not isinstance(policy, dict) or set(policy) != set(POLICY)|{'k'}:
            raise ValueError('Unsupported ICLR config/policy')
        for key, value in POLICY.items():
            if type(policy[key]) is not type(value) or policy[key] != value:
                raise ValueError(f'Unsupported ICLR policy: {key}')
        k = _positive_int(policy['k'], 'k')
        expected_id = f'iclr2018_b{b}_k{k}'
        if config.get('instance_id') != expected_id:
            raise ValueError(f'instance_id must be {expected_id}')
        # Khóa nguồn bằng SHA-256; chỉ đọc mảng số, không giải pickle metadata.
        manifest = json.loads(self.manifest_path.read_text(encoding='utf-8'))
        payload = (Path(raw_dir)/'iclr2018.npz').read_bytes()
        if len(payload) != manifest['size'] or hashlib.sha256(payload).hexdigest() != manifest['sha256']:
            raise ValueError('Raw ICLR file checksum/size mismatch')
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            scores, mask = data['similarity_matrix'], data['mask_matrix']
        if scores.shape != (manifest['n_reviewers'], manifest['n_papers']):
            raise ValueError('Unexpected ICLR matrix orientation/shape')
        instance, meta = build_cohort(scores, mask, b, k, expected_id)
        # Chỉ số gốc là row/column zero-based; không cần tên cá nhân để tối ưu tải.
        meta.update(dataset='ICLR2018', source=manifest, preprocessing=dict(policy),
                    source_id_semantics='zero-based matrix row/column indices; pickled mappings not loaded',
                    conflict_metadata='source authorship mask only; not a complete conference COI record',
                    cohort_type='derived_top_k_drop_insufficient_papers',
                    instance_content_sha256=instance_sha256(instance))
        return instance, meta
