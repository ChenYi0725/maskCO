import numpy as np
import pytest
from benchmarks.metrics import (feasible,gap,jaccard,diversity,refinement,time_to_target,
                                 anytime,gap_integral,paired_bootstrap)


def test_gap_provenance_negative_and_zero():
    assert gap(4,5,proven_optimal=True)==dict(gap=20.,absolute_difference=1.,gap_type='optimality_gap')
    assert gap(6,5)['gap']==-20
    assert gap(6,5,maximize=False)['gap']==20
    assert gap(0,0)['gap']==0
    assert gap(2,0)['gap'] is None and gap(2,0)['absolute_difference']==-2
    assert gap(None,5)['gap'] is None


def test_feasibility_tasks():
    a=np.array([[0,1,0],[1,0,1],[0,1,0]])
    assert feasible(a,[1,0,1]) and not feasible(a,[1,1,0])
    assert feasible(a,[0,1,0],'mvc') and not feasible(a,[1,0,0],'mvc')
    assert feasible(a,[1,1,0],'maxclique') and not feasible(a,[1,0,1],'maxclique')
    assert not feasible(a,[2,0,0]) and not feasible(a,[1,0])


def test_anytime_and_censoring():
    trace=[dict(seconds=1.,nfe=2,objective=2,feasible=True),dict(seconds=3.,nfe=4,objective=4,feasible=True)]
    assert anytime(trace,[0,1,2,3])==[None,2,2,4]
    assert time_to_target(trace,5,5)==dict(reached=False,censored=True,time=5.)
    assert time_to_target(trace,4,5)['time']==3
    assert time_to_target(trace,4,2)['censored']
    assert gap_integral(trace,4,5)['gap_time_integral'] is None
    assert gap_integral(trace,4,5,missing_penalty=100)['gap_time_integral']==200


def test_diversity_duplicates_empty_failed_and_single():
    a=np.zeros((3,3))
    result=diversity([[1,0,0],[1,0,0],[0,1,0],None],a,1)
    assert result['unique_feasible_count']==2 and result['uniqueness_ratio']==.5
    assert result['pairwise_jaccard']==pytest.approx(2/3)
    assert result['best_of_b']==1 and result['feasibility_rate']==.75
    assert jaccard([0,0],[0,0])==0
    assert diversity([[1,0,0]],a,1)['pairwise_jaccard'] is None
    assert diversity([None],a,1)['best_of_b'] is None


def test_refinement_zero_and_exceed_reference():
    assert refinement(0,2,3)['relative_gain'] is None
    assert refinement(3,4,3)['gap_closure'] is None
    assert refinement(2,5,4)['gap_closure']==1.5


def test_paired_bootstrap_common_subset_and_seeds():
    left={(42,'a'):3,(42,'b'):5,(43,'a'):4}
    right={(42,'a'):2,(42,'b'):5,(43,'a'):5,(44,'c'):8}
    result=paired_bootstrap(left,right,100,42)
    assert result['common_count']==3 and result['training_seed_count']==2
    assert (result['wins'],result['ties'],result['losses'])==(1,1,1)
    assert paired_bootstrap({},right)['ci95'] is None
    assert result==paired_bootstrap(left,right,100,42)
