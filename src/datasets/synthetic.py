"""Synthetic v2: bốn họ đồ thị kiểm tra các cơ chế khó khác nhau."""
import hashlib
import json
import math
from numbers import Integral, Real

import numpy as np

from src.core.instance import ProblemInstance
from src.core.validator import validate
from src.datasets.midl import instance_sha256

VERSION = 2
SCENARIOS = ('tight', 'chain', 'overlap', 'large')
OPTIONS = {
    'tight': {}, 'chain': {'blocks': 20},
    'overlap': {'groups': 8, 'hot_fraction': 0.6}, 'large': {},
}


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def normalize_config(config):
    # Bài toán chỉ cần b cạnh phân biệt trên mỗi paper; K điều khiển số lựa chọn.
    allowed = {'scenario', 'n_papers', 'n_reviewers', 'b', 'k', 'seed', 'params'}
    if set(config) - allowed:
        raise ValueError(f'Unknown generator fields: {sorted(set(config)-allowed)}')
    scenario = config.get('scenario', 'tight')
    if scenario not in SCENARIOS:
        raise ValueError(f'Unknown scenario: {scenario}; choose {SCENARIOS}')
    n = _integer(config.get('n_papers', 1000), 'n_papers')
    m = _integer(config.get('n_reviewers', 1000), 'n_reviewers')
    b = _integer(config.get('b', 4), 'b')
    default_k = {'tight': b+1, 'chain': 2*b, 'overlap': max(b+1,10), 'large': max(b+1,50)}[scenario]
    k = _integer(config.get('k', min(m, default_k)), 'k')
    seed = _integer(config.get('seed', 2027), 'seed', 0)
    if not b < k <= m:
        raise ValueError('Require 1 <= b < k <= n_reviewers (K=b is a forced assignment)')
    supplied = config.get('params', {})
    if not isinstance(supplied, dict) or set(supplied)-set(OPTIONS[scenario]):
        raise ValueError(f'Allowed params for {scenario}: {list(OPTIONS[scenario])}')
    p = {**OPTIONS[scenario], **supplied}
    if scenario == 'tight':
        if n*b % m or k > b+2:
            raise ValueError('tight requires N*b divisible by M and b < K <= b+2')
    elif scenario == 'chain':
        p['blocks'] = _integer(p['blocks'], 'blocks', 2)
        if n != m or n//p['blocks'] < k:
            raise ValueError('chain requires N=M and floor(N/blocks)>=K')
    elif scenario == 'overlap':
        p['groups'] = _integer(p['groups'], 'groups', 4)
        fraction = p['hot_fraction']
        if isinstance(fraction, bool) or not isinstance(fraction, Real) or not math.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError('hot_fraction must be strictly between 0 and 1')
        p['hot_fraction'] = float(fraction)
        g = p['groups']
        hot = math.floor(n*p['hot_fraction'])
        if g > m or 2*(m//g) < k or hot < 2 or n-hot < g-2:
            raise ValueError('overlap needs enough papers for each group and 2*floor(M/groups)>=K')
        # Ba block đầu tạo hợp của hai pool nóng: phải có cận dưới lớn hơn cận toàn cục.
        union_size = 3*(m//g)+min(3,m%g)
        if (hot*b+union_size-1)//union_size <= (n*b+m-1)//m:
            raise ValueError('hot_fraction too small to certify a strict bottleneck; increase it or groups')
    return dict(scenario=scenario, n_papers=n, n_reviewers=m, b=b, k=k, seed=seed, params=p)


def make_id(config):
    # Tên scenario v2 mới hoàn toàn, không trùng ID dữ liệu v1; hash cho tham số riêng.
    c = normalize_config(config)
    s = c['scenario']
    name = f"syn_{s}_n{c['n_papers']}_m{c['n_reviewers']}_b{c['b']}_k{c['k']}_s{c['seed']}"
    if c['params'] != OPTIONS[s]:
        raw = json.dumps(c['params'], sort_keys=True, separators=(',', ':')).encode()
        name += '_p' + hashlib.sha256(raw).hexdigest()[:12]
    return name


def _dist(values):
    # Histogram bậc dùng để kiểm tra độ thưa và mức lệch phân bố, không phải độ khó đo được.
    values = np.asarray(values)
    keys, counts = np.unique(values, return_counts=True)
    return dict(min=int(values.min()), max=int(values.max()), mean=float(values.mean()),
                std=float(values.std()), histogram={str(int(x)): int(y) for x,y in zip(keys,counts)})


def _extras(rng, m, chosen, count):
    # Lấy mẫu không hoàn lại trên phần bù của chosen, O(b+K) bộ nhớ phụ thay vì O(M).
    ranks = rng.choice(m-len(chosen), count, replace=False)
    for j in sorted(chosen):
        ranks += ranks >= j
    return ranks


def generate(config):
    c = normalize_config(config)
    n,m,b,k,seed = (c[x] for x in ('n_papers','n_reviewers','b','k','seed'))
    scenario,p = c['scenario'],c['params']
    rng = np.random.Generator(np.random.PCG64(seed))
    # CSR có đúng NK cạnh; ghi trực tiếp mảng số nguyên thay vì giữ hàng triệu Python int.
    indices = np.empty((n,k), dtype=np.int64)
    details = {}
    witness = None
    if scenario == 'tight':
        # Nb slot liên tiếp theo vòng tròn => mỗi reviewer có đúng Nb/M lượt trong witness.
        # Thêm K-b cạnh nhiễu ngẫu nhiên, xáo ID để không tiết lộ witness cho solver.
        order = rng.permutation(m)
        witness = np.empty((n,b), dtype=np.int64)
        for t,i in enumerate(rng.permutation(n)):
            chosen = order[(t*b+np.arange(b)) % m]
            witness[i] = chosen
            indices[i] = np.concatenate((chosen,_extras(rng,m,chosen,k-b)))
        details.update(exact_balance_required=True, extra_candidates_per_paper=k-b)
    elif scenario == 'chain':
        # Các block có |P_g|=|R_g|. b cạnh nội bộ cyclic tạo witness tải b;
        # mọi cạnh bổ sung ở block g (trừ cuối) đi sang g+1, không có cạnh ngược.
        # Tại z=b, block CUỐI không có cạnh ra nên dùng hết capacity nội bộ,
        # suy ngược về đầu: mọi cạnh cross phải không được chọn trong nghiệm tối ưu.
        # Do đó nếu nghiệm dùng nhiều bridge, có thể cần chuỗi tái phân công để sửa.
        g = p['blocks']
        left_blocks = np.array_split(rng.permutation(n),g)
        right_blocks = np.array_split(rng.permutation(m),g)
        witness = np.empty((n,b),dtype=np.int64)
        for h,(left,right) in enumerate(zip(left_blocks,right_blocks)):
            size = len(right)
            for t,i in enumerate(left):
                local = (t+np.arange(b)) % size
                chosen = right[local]
                witness[i] = chosen
                if h < g-1:
                    extra = rng.choice(right_blocks[h+1],k-b,replace=False)
                else:
                    extra = right[_extras(rng,size,local,k-b)]
                indices[i] = np.concatenate((chosen,extra))
        details.update(blocks=g,block_sizes=[len(x) for x in right_blocks],
                       cross_edges=int((n-len(left_blocks[-1]))*(k-b)),
                       optimum_requires_no_cross_edges=True,
                       dependency_note='directed block chain; repair length depends on assignment')
    elif scenario == 'overlap':
        # Pool g = R_g union R_(g+1). Hai nhóm paper nóng cùng tranh R_1;
        # hợp pool của chúng chỉ gồm 3 block reviewer, sinh cận dưới theo tập con.
        g=p['groups']
        blocks=np.array_split(rng.permutation(m),g)
        pools=[np.concatenate((blocks[h],blocks[(h+1)%g])) for h in range(g)]
        hot=math.floor(n*p['hot_fraction'])
        counts=[hot//2,hot-hot//2]+[len(x) for x in np.array_split(np.arange(n-hot),g-2)]
        left_blocks=np.split(rng.permutation(n),np.cumsum(counts)[:-1])
        for h,left in enumerate(left_blocks):
            for i in left:
                indices[i]=rng.choice(pools[h],k,replace=False)
        # Xét mọi khoảng liên tiếp trên vòng, dùng kích thước HỢP pool (không đếm trùng).
        # Cận này có thể lỏng so với optimum thực; không công bố optimum nếu chưa chứng nhận.
        best_lb=(n*b+m-1)//m
        best_subset=list(range(g))
        for start in range(g):
            demand=0
            pool_size=len(blocks[start])
            for length in range(1,g):
                demand+=counts[(start+length-1)%g]*b
                pool_size+=len(blocks[(start+length)%g])
                lb=(demand+pool_size-1)//pool_size
                if lb>best_lb:
                    best_lb=lb
                    best_subset=[(start+j)%g for j in range(length)]
        details.update(group_paper_counts=counts,group_reviewer_counts=[len(x) for x in blocks],
                       hot_papers=hot,hot_reviewer_union=sum(len(x) for x in blocks[:3]),
                       hot_subset_lower_bound=(hot*b+sum(len(x) for x in blocks[:3])-1)//sum(len(x) for x in blocks[:3]),
                       overlap_lower_bound=best_lb, bound_groups=best_subset)
    else:
        # Đối chứng scalability: K cạnh đều ngẫu nhiên, không chủ ý tạo bẫy cho một baseline.
        for i in range(n):
            indices[i]=rng.choice(m,k,replace=False)
        details['purpose']='scalability; no planted optimum'
    # Sắp ID trong từng hàng và tạo CSR chuẩn, không drop paper hay thêm hard constraint.
    indices.sort(axis=1)
    instance=ProblemInstance(make_id(c),n,m,b,np.arange(n+1,dtype=np.int64)*k,indices.ravel())
    degrees=np.bincount(instance.reviewer_indices,minlength=m)
    active=int(np.count_nonzero(degrees))
    base_lb=(n*b+m-1)//m
    active_lb=(n*b+active-1)//active
    structural_lb=max(active_lb,details.get('overlap_lower_bound',0))
    if instance.insufficient_candidate_papers().size or instance.n_edges!=n*k:
        raise RuntimeError('Generated graph violates structural invariants')
    # Chỉ dùng validator để chứng nhận witness đạt LB; không gọi solver, không lưu assignment.
    if witness is not None:
        check=validate(instance,witness)
        if not check.feasible or check.objective!=base_lb:
            raise RuntimeError('Planted optimum certificate invalid')
        details['planted_optimal_load']=base_lb
        details['planted_certificate']='validated hidden assignment equals global lower bound'
    metadata=dict(dataset='SYNTHETIC',generator_version=VERSION,generator_config=c,
                  numpy_version=np.__version__,rng='PCG64',dropped_papers=[],
                  instance_content_sha256=instance_sha256(instance),scenario_details=details,
                  statistics=dict(total_demand=n*b,paper_candidate_degree=_dist(np.diff(instance.paper_offsets)),
                                  reviewer_candidate_degree=_dist(degrees),active_reviewers=active,
                                  isolated_reviewers=m-active,global_lower_bound=base_lb,
                                  active_reviewer_lower_bound=active_lb,structural_lower_bound=structural_lb,
                                  feasibility_status='structurally_feasible',density=k/m))
    return instance,metadata
