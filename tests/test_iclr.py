import numpy as np
import pytest
from src.datasets.iclr import build_cohort


def test_filter_before_topk_and_tie():
    # Reviewer 0 có điểm cao nhất nhưng conflict; 1 và 2 hòa điểm.
    s = np.array([[1., .2], [.5, .3], [.5, .4], [.1, .1]])
    mask = np.array([[1,0], [0,0], [0,0], [0,0]])
    x, meta = build_cohort(s, mask, 1, 2, 'toy')
    assert x.candidates(0).tolist() == [1,2]
    assert x.candidates(1).tolist() == [2,1]
    assert meta['statistics']['conflict_pairs'] == 1


def test_drop_and_preserve_reviewer_ids():
    # Paper 0 chỉ có một ứng viên; paper 1 có 2, bao gồm similarity=0.
    s = np.array([[.7,0.], [.8,.2], [np.nan,-1.]])
    mask = np.array([[0,0],[1,0],[0,0]])
    x, meta = build_cohort(s, mask, 2, 2, 'toy')
    assert x.n_papers == 1 and x.n_reviewers == 3
    assert x.candidates(0).tolist() == [1,0]
    assert meta['source_paper_ids'] == [1]
    assert meta['statistics']['dropped_papers'] == [{'source_paper_id':0,'candidate_count':1}]
    assert meta['statistics']['isolated_reviewer_ids'] == [2]
    assert meta['statistics']['active_reviewer_lower_bound'] == 1


@pytest.mark.parametrize('b,k', [(0,2),(3,2),(1,4),(True,2)])
def test_bad_parameters(b,k):
    with pytest.raises(ValueError):
        build_cohort(np.ones((3,2)),np.zeros((3,2),dtype=int),b,k,'toy')


def test_bad_mask():
    with pytest.raises(ValueError):
        build_cohort(np.ones((2,2)),np.full((2,2),2),1,1,'toy')


def test_empty_cohort():
    with pytest.raises(ValueError):
        build_cohort(np.ones((2,2)),np.ones((2,2),dtype=int),1,1,'toy')
