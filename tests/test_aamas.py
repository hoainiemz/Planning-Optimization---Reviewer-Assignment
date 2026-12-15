"""Tests dữ liệu và adapter; không chạy benchmark solver."""
from collections import Counter
import pytest
from src.datasets.aamas import read_csv, read_cat, verify_profiles, build_cohort

CSV = b'''Bidder,Submission,Bid
pc-1,1,yes
pc-1,2,conflict
pc-2,1,maybe
pc-2,3,no
spc-1,2,yes
'''
CAT = b'''# TITLE: AAMAS 2021
# DATA TYPE: cat
# NUMBER ALTERNATIVES: 3
# NUMBER VOTERS: 3
# NUMBER UNIQUE PREFERENCES: 3
# NUMBER CATEGORIES: 4
# CATEGORY NAME 1: yes
# CATEGORY NAME 2: maybe
# CATEGORY NAME 3: no
# CATEGORY NAME 4: conflict
# ALTERNATIVE NAME 1: A
# ALTERNATIVE NAME 2: B
# ALTERNATIVE NAME 3: C
1: 1, {}, 3, 2
1: {}, 1, {2,3}, {}
1: 2, {}, {1,3}, {}
'''
ROLES = {'pc': 2, 'spc': 1}


def test_crosscheck_and_cohort():
    profiles = read_csv(CSV, 3, ROLES)
    verify_profiles(profiles, read_cat(CAT, 3, 3), 3)
    instance, meta = build_cohort(profiles, 3, 2, 'tiny')
    assert instance.n_papers == 1 and instance.n_reviewers == 2
    assert instance.candidates(0).tolist() == [0, 1]
    assert meta['source_paper_ids'] == [1]
    assert meta['source_reviewer_ids'] == ['pc-1', 'pc-2']
    assert meta['statistics']['dropped_papers'] == [dict(source_paper_id=2, candidate_count=0), dict(source_paper_id=3, candidate_count=0)]
    assert meta['statistics']['csv_missing_pairs'] == 4


@pytest.mark.parametrize('extra', [b'pc-1,1,maybe\n', b'pc-9,2,yes\n', b'pc-1,4,yes\n', b'pc-1,3,unknown\n'])
def test_csv_rejects_invalid(extra):
    with pytest.raises(ValueError):
        read_csv(CSV+extra, 3, ROLES)


def test_cat_rejects_duplicate_paper():
    with pytest.raises(ValueError):
        read_cat(CAT.replace(b'1: 1, {}, 3, 2', b'1: 1, {}, 1, 2'), 3, 3)


def test_crosscheck_rejects_disagreement():
    profiles = read_csv(CSV, 3, ROLES)
    cat = read_cat(CAT, 3, 3)
    with pytest.raises(ValueError):
        verify_profiles(profiles, Counter(), 3)
