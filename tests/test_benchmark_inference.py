import numpy as np
import pytest
import jax.numpy as jnp
from benchmarks.inference import ModelSolver
from benchmarks.common import Unsupported
from benchmarks.metrics import feasible


def test_actual_nfe_sync_monotonic_and_reproducible(monkeypatch):
    import benchmarks.inference as module
    calls={'encoder':0,'decoder':0}
    def encode(graphdef,params,a,key):
        calls['encoder']+=1
        return jnp.zeros((1,a.shape[1],1))
    def decode(graphdef,params,features,current,t,a,nodes):
        calls['decoder']+=1
        return jnp.arange(a.shape[1],dtype=float)[None],None
    monkeypatch.setattr(module,'_encode',encode)
    monkeypatch.setattr(module,'_decode',decode)
    a=np.array([[0,1,0],[1,0,1],[0,1,0]],bool)
    solver=ModelSolver(None,None)
    first=solver.solve(a,42,nfe_budget=4)
    assert calls=={'encoder':1,'decoder':3}
    assert first['nfe']==4 and first['encoder_nfe']==1 and first['decoder_nfe']==3
    assert feasible(a,first['solution'])
    objectives=[e['objective'] for e in first['trace']]
    assert objectives==sorted(objectives)
    second=solver.solve(a,42,nfe_budget=4)
    assert first['solution']==second['solution']


def test_zero_time_budget_keeps_only_prior_feasible_incumbent():
    solver=ModelSolver(None,None)
    result=solver.solve(np.zeros((3,3),bool),42,seconds_budget=0.,initial=[1,0,0])
    assert result['status']=='timeout' and result['solution']==[1,0,0] and result['nfe']==0


def test_native_warm_start_is_explicitly_unsupported():
    with pytest.raises(Unsupported,match='cold-start'):
        ModelSolver(None,None,'original_native').solve(np.zeros((3,3),bool),42,initial=[1,0,0])
