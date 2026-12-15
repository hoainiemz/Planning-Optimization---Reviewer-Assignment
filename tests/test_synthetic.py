"""Kiểm tra cấu trúc và chứng nhận của generator, không chạy baseline."""
import hashlib
import numpy as np
import pytest
import yaml
from src.core.instance import load_instance
from src.datasets.synthetic import generate, SCENARIOS
from scripts.generate_synthetic import persist


@pytest.mark.parametrize('scenario', SCENARIOS)
def test_invariants_and_reproducibility(scenario):
    # Giữ đủ K candidate, seed tái lập đúng CSR và ID; seed khác tạo đồ thị khác.
    k={'tight':4,'chain':6,'overlap':6,'large':8}[scenario]
    c=dict(scenario=scenario,n_papers=240,n_reviewers=240,b=3,k=k,seed=19)
    a,ma=generate(c)
    other,mb=generate(c)
    assert a.n_papers==a.n_reviewers==240 and a.n_edges==240*k
    assert np.all(np.diff(a.paper_offsets)==k)
    assert not a.insufficient_candidate_papers().size
    assert np.array_equal(a.reviewer_indices,other.reviewer_indices) and ma==mb
    assert ma['generator_version']==2
    assert ma['statistics']['global_lower_bound']==3
    assert ma['dropped_papers']==[]
    different,_=generate({**c,'seed':20})
    assert different.instance_id!=a.instance_id
    assert not np.array_equal(a.reviewer_indices,different.reviewer_indices)


@pytest.mark.parametrize('n,m,b,k', [(100,100,4,5),(50,25,3,5),(25,50,4,5),(15,10,2,3)])
def test_tight_certificate(n,m,b,k):
    # Tải cân bằng tuyệt đối: chứng nhận được kiểm tra bằng validator trong generator.
    a,meta=generate(dict(scenario='tight',n_papers=n,n_reviewers=m,b=b,k=k))
    assert meta['scenario_details']['planted_optimal_load']==n*b//m
    assert a.n_edges==n*k
    assert meta['statistics']['active_reviewers']==m


@pytest.mark.parametrize('blocks',[2,5,10,20])
def test_chain_certificate(blocks):
    # Mỗi cầu nối hướng tới block kế tiếp; optimum b tồn tại không dùng cầu.
    n=240
    a,meta=generate(dict(scenario='chain',n_papers=n,n_reviewers=n,b=3,k=6,params={'blocks':blocks}))
    d=meta['scenario_details']
    assert d['planted_optimal_load']==3
    assert d['optimum_requires_no_cross_edges'] is True
    assert d['cross_edges']==(n-d['block_sizes'][-1])*3
    assert sum(d['block_sizes'])==n
    assert a.n_edges==n*6


def test_overlap_lower_bound():
    # Hai nhóm nóng 600 paper có pool hợp tối đa 375 reviewer: LB=7, lớn hơn 4.
    _,meta=generate(dict(scenario='overlap',n_papers=1000,n_reviewers=1000,b=4,k=10))
    d=meta['scenario_details']
    assert d['hot_papers']==600 and d['hot_reviewer_union']==375
    assert d['hot_subset_lower_bound']==7
    assert meta['statistics']['structural_lower_bound']>=7
    assert 'planted_optimal_load' not in d


def test_param_id():
    c=dict(scenario='chain',n_papers=240,n_reviewers=240,b=3,k=6)
    a,_=generate(c)
    other,_=generate({**c,'params':{'blocks':10}})
    assert a.instance_id!=other.instance_id and '_p' in other.instance_id


@pytest.mark.parametrize('c', [dict(b=0),dict(n_papers=0),dict(k=4,b=4),dict(k=1001),dict(seed=-1),
    dict(scenario='tight',n_papers=1001),dict(scenario='tight',b=3,k=6),
    dict(scenario='chain',n_reviewers=999),dict(scenario='chain',params={'blocks':999}),
    dict(scenario='overlap',params={'groups':2}),dict(scenario='overlap',params={'hot_fraction':.1}),
    dict(scenario='large',params={'alpha':1}),dict(scenario='uniform')])
def test_invalid(c):
    with pytest.raises(ValueError):
        generate(c)


@pytest.mark.parametrize('n,m', [(20,20),(9999,10),(10000,10),(10,10000)])
def test_persist_policy(tmp_path,n,m):
    # Bỏ hai baseline ở mọi quy mô, kể cả đồ thị nhỏ và không cân bằng.
    excluded = ['B02', 'B03']
    c=dict(scenario='large',n_papers=n,n_reviewers=m,b=2,k=3)
    path,exp,meta=persist(c,tmp_path/'data',tmp_path/'experiments',time_limit=123)
    a=load_instance(path)
    assert a.instance_id==meta['instance_id']
    assert hashlib.sha256((path/'instance.npz').read_bytes()).hexdigest()==meta['instance_npz_sha256']
    conf=yaml.safe_load(exp.read_text())
    assert conf['instances']==[path.as_posix()]
    assert conf['time_limit_sec']==123 and conf['num_threads']==1
    ids=[x['solver_id'] for x in conf['solvers']]
    assert ids==[f'B{i:02d}' for i in range(1,11) if f'B{i:02d}' not in excluded]
    assert meta['benchmark_policy']['exclusion_rule']=='unconditional'
    assert meta['benchmark_policy']['excluded_solvers']==excluded
    assert meta['benchmark_policy']['planned_runs']==(10-len(excluded))*5
    assert sum(len(x['seeds'])*x['repeats'] for x in conf['solvers'])==(10-len(excluded))*5
    with np.load(path/'instance.npz',allow_pickle=False) as data:
        assert 'witness' not in data.files and 'assignment' not in data.files
    with pytest.raises(FileExistsError):
        persist(c,tmp_path/'data',tmp_path/'experiments')
