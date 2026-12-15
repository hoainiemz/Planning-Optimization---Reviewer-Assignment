"""AAMAS 2021 PrefLib bidding data -> canonical CSR (PC-only cohort)."""
import csv
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from src.core.instance import ProblemInstance
from src.datasets.base import BaseDatasetAdapter
from src.datasets.midl import instance_sha256, _distribution

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'configs/datasets/aamas_source.json'
CSV_NAME = '00037-00000003.csv'
CAT_NAME = '00037-00000003.cat'
CATEGORIES = ('yes', 'maybe', 'no', 'conflict')
POLICY = dict(reviewer_role='pc', eligible_bids=['yes', 'maybe'],
              missing_bid='exclude', insufficient_papers='drop_and_record',
              candidate_order='reviewer_id_ascending')


def read_csv(payload, n, roles):
    # CSV giữ vai trò PC/SPC; mỗi cặp bidder-paper chỉ có tối đa một bid.
    profiles = {f'{role}-{j}': {k: set() for k in CATEGORIES}
                for role, count in roles.items() for j in range(1, count+1)}
    observed, seen = set(), set()
    reader = csv.DictReader(io.StringIO(payload.decode('utf-8-sig'), newline=''))
    if reader.fieldnames != ['Bidder', 'Submission', 'Bid']:
        raise ValueError('Unexpected AAMAS CSV columns')
    for row in reader:
        if None in row or None in row.values():
            raise ValueError('Malformed CSV row')
        name, paper, bid = row['Bidder'], int(row['Submission']), row['Bid']
        if name not in profiles or not 1 <= paper <= n or bid not in CATEGORIES:
            raise ValueError(f'Invalid bid: {row}')
        if (name, paper) in seen:
            raise ValueError(f'Duplicate bidder-paper pair: {name}, {paper}')
        seen.add((name, paper))
        observed.add(name)
        profiles[name][bid].add(paper)
    # Không âm thầm bỏ reviewer không xuất hiện hoặc suy diễn role từ CAT.
    if observed != set(profiles):
        raise ValueError('CSV bidder IDs differ from source manifest')
    return profiles


def read_cat(payload, n, m):
    # CAT chứa các profile phân loại đầy đủ; nhóm singleton có thể không có {}.
    universe = set(range(1, n+1))
    header, profiles = {}, Counter()
    group = r'(?:\{\s*(?:\d+(?:\s*,\s*\d+)*)?\s*\}|\d+)'
    pattern = re.compile(r'\s*(\d+)\s*:\s*(' + group + r')\s*,\s*(' + group + r')\s*,\s*(' + group + r')\s*,\s*(' + group + r')\s*')
    for line in payload.decode('utf-8-sig').splitlines():
        if not line.strip():
            continue
        if line.startswith('#'):
            key, _, value = line[1:].partition(':')
            header[key.strip()] = value.strip()
            continue
        match = pattern.fullmatch(line)
        if not match or int(match[1]) <= 0:
            raise ValueError('Malformed CAT preference')
        groups = [list(map(int, re.findall(r'\d+', s))) for s in match.groups()[1:]]
        flat = [i for g in groups for i in g]
        if len(flat) != n or set(flat) != universe:
            raise ValueError('CAT profile is not a partition of paper IDs')
        profiles[tuple(map(frozenset, groups))] += int(match[1])
    if (header.get('TITLE') != 'AAMAS 2021' or header.get('DATA TYPE') != 'cat'
            or int(header['NUMBER ALTERNATIVES']) != n or int(header['NUMBER VOTERS']) != m
            or int(header['NUMBER CATEGORIES']) != 4
            or tuple(header[f'CATEGORY NAME {i}'] for i in range(1,5)) != CATEGORIES
            or sum(profiles.values()) != m
            or len(profiles) != int(header['NUMBER UNIQUE PREFERENCES'])):
        raise ValueError('CAT header/count mismatch')
    if {int(k.split()[-1]) for k in header if k.startswith('ALTERNATIVE NAME ')} != universe:
        raise ValueError('CAT alternative IDs mismatch')
    return profiles


def verify_profiles(csv_profiles, cat_profiles, n):
    # CAT gộp các cặp không ghi bid vào nhóm no; so sánh multiset, không dựa vào thứ tự dòng.
    universe = set(range(1, n+1))
    expected = Counter((frozenset(p['yes']), frozenset(p['maybe']),
                        frozenset(universe-p['yes']-p['maybe']-p['conflict']),
                        frozenset(p['conflict'])) for p in csv_profiles.values())
    if expected != cat_profiles:
        raise ValueError('CAT and CSV bidding profiles disagree')


def build_cohort(profiles, n, b, instance_id):
    # Chỉ PC, giữ reviewer có degree bằng 0 nếu có; không dùng affinity trong solver.
    names = sorted((r for r in profiles if r.startswith('pc-')), key=lambda r: int(r.split('-')[1]))
    rows = [[] for _ in range(n)]
    for j, name in enumerate(names):
        for i in profiles[name]['yes'] | profiles[name]['maybe']:
            rows[i-1].append(j)
    # Paper có |L(i)| < b chắc chắn vô nghiệm: loại khỏi cohort dẫn xuất, ghi ID gốc.
    kept = [i for i, row in enumerate(rows) if len(row) >= b]
    dropped = [{'source_paper_id': i+1, 'candidate_count': len(row)}
               for i, row in enumerate(rows) if len(row) < b]
    if not kept or not names:
        raise ValueError('Empty eligible cohort')
    instance = ProblemInstance.from_candidates(instance_id, len(names), b, [rows[i] for i in kept])
    degrees = np.diff(instance.paper_offsets)
    reviewer_degrees = np.bincount(instance.reviewer_indices, minlength=len(names))
    active = int(np.count_nonzero(reviewer_degrees))
    demand = instance.n_papers*b
    # Lưu cận dưới toán học đơn giản, không gọi solver và không cấp optimum cho solver.
    stats = dict(raw_papers=n, raw_reviewers=len(profiles), pc_reviewers=len(names),
                 spc_reviewers=len(profiles)-len(names), raw_pairs=n*len(profiles),
                 csv_bid_counts={k: sum(len(p[k]) for p in profiles.values()) for k in CATEGORIES},
                 csv_missing_pairs=n*len(profiles)-sum(len(p[k]) for p in profiles.values() for k in CATEGORIES),
                 pc_eligible_edges_before_filter=sum(map(len, rows)),
                 all_eligible_edges_before_filter=sum(len(p['yes'])+len(p['maybe']) for p in profiles.values()),
                 all_insufficient_paper_ids=[], dropped_papers=dropped,
                 dropped_edges=sum(d['candidate_count'] for d in dropped),
                 selected_edges=instance.n_edges, selected_density=instance.n_edges/(instance.n_papers*len(names)),
                 candidate_count_per_paper=_distribution(degrees),
                 candidate_count_per_reviewer=_distribution(reviewer_degrees),
                 insufficient_candidate_paper_ids=instance.insufficient_candidate_papers().tolist(),
                 isolated_reviewer_ids=np.flatnonzero(reviewer_degrees == 0).tolist(),
                 active_reviewers=active, required_assignments=demand,
                 average_load_lower_bound=(demand+len(names)-1)//len(names),
                 active_reviewer_lower_bound=(demand+active-1)//active,
                 feasibility_status='FEASIBLE_BY_CANDIDATE_COUNT')
    all_degrees = Counter(i for p in profiles.values() for i in p['yes']|p['maybe'])
    stats['all_insufficient_paper_ids'] = [i for i in range(1,n+1) if all_degrees[i]<b]
    return instance, dict(statistics=stats, source_paper_ids=[i+1 for i in kept], source_reviewer_ids=names)


class AAMASAdapter(BaseDatasetAdapter):
    def __init__(self, manifest_path=MANIFEST):
        self.manifest_path = Path(manifest_path)

    def preprocess(self, raw_dir, config):
        # Khóa policy và provenance, không tự thay b, role hoặc thêm cạnh từ no response.
        if config.get('dataset') != 'AAMAS2021' or config.get('preprocessing') != POLICY:
            raise ValueError('Unsupported AAMAS policy')
        b = config.get('reviews_per_paper')
        if type(b) is not int or b <= 0 or config.get('instance_id') != f'aamas2021_pc_b{b}_eligible':
            raise ValueError('Invalid b or instance_id')
        manifest = json.loads(self.manifest_path.read_text(encoding='utf-8'))
        if set(manifest['files']) != {CSV_NAME, CAT_NAME}:
            raise ValueError('Invalid manifest file list')
        payloads = {}
        for name, expected in manifest['files'].items():
            data = (Path(raw_dir)/name).read_bytes()
            if len(data) != expected['size'] or hashlib.sha256(data).hexdigest() != expected['sha256']:
                raise ValueError(f'Raw file checksum mismatch: {name}')
            payloads[name] = data
        n, roles = manifest['n_papers'], manifest['roles']
        profiles = read_csv(payloads[CSV_NAME], n, roles)
        cat = read_cat(payloads[CAT_NAME], n, sum(roles.values()))
        verify_profiles(profiles, cat, n)
        instance, meta = build_cohort(profiles, n, b, config['instance_id'])
        meta.update(dataset='AAMAS2021', source=manifest, preprocessing=dict(POLICY),
                    cat_csv_crosscheck='exact_multiset_match',
                    cohort_type='derived_pc_only_drop_insufficient_papers',
                    instance_content_sha256=instance_sha256(instance))
        return instance, meta
