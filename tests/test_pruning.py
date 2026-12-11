from types import SimpleNamespace
import pytest
import torch
from neural_snake import pruning
from neural_snake.env import SnakeEnv
from neural_snake.network import create_model, parameters
from neural_snake.resize import resize, dimensions


def test_targets_include_all_single_coordinate_reductions(monkeypatch):
    monkeypatch.setattr(pruning,"dimensions",lambda model:([4,2],3))
    assert list(pruning.targets(None))==[([3,1],2),([3,2],3),([4,2],2),([4,1],3)]
    monkeypatch.setattr(pruning,"dimensions",lambda model:([1,1],1))
    assert not list(pruning.targets(None))


def test_paired_audit_rejects_any_integral_loss(tmp_path,monkeypatch):
    import random
    original,candidate=object(),object()
    peers=[original,object(),object(),object()]
    monkeypatch.setattr(pruning,"integral",lambda models,*args: int(models[0] is original))
    result=pruning.audit(peers,original,candidate,0,[(0,1)],random.Random(1),
                         tmp_path/"stop",lambda *a:None)
    assert not result["accepted"] and result["tested"]==1
    monkeypatch.setattr(pruning,"integral",lambda *args:1)
    result=pruning.audit(peers,original,candidate,0,[(0,1)],random.Random(1),
                         tmp_path/"stop",lambda *a:None)
    assert result["accepted"] and result["tested"]==800
    assert result["lower_bound"]>=-.005


@pytest.mark.parametrize("rollback",[False,True])
def test_sequential_pruning_and_rollback(tmp_path,monkeypatch,rollback):
    models=[SimpleNamespace(width=2,num_timesteps=0,tag=i) for i in range(4)]
    state=dict(players=2,rounds=3,agents=[dict(name=n) for n in "ABCD"])
    for n in "ABCD":
        (tmp_path/n).mkdir()
    original=list(models)
    monkeypatch.setattr(pruning,"parameters",lambda m:m.width)
    monkeypatch.setattr(pruning,"dimensions",lambda m:([m.width],1))
    monkeypatch.setattr(pruning,"targets",lambda m:[([1],1)] if m.width>1 else [])
    monkeypatch.setattr(pruning,"resize",lambda m,*a:SimpleNamespace(width=1,num_timesteps=0,tag=m.tag))
    monkeypatch.setattr(pruning,"detach",lambda m:None)
    monkeypatch.setattr(pruning,"atomic_save",lambda m,p:p.write_text(str(m.width)))
    monkeypatch.setattr(pruning,"benchmark",lambda m:dict(p50_ms=m.width))
    seen=[]
    def screen(peers,candidate,i,*a):
        seen.append([m.width for m in peers])
        return True
    monkeypatch.setattr(pruning,"screen",screen)
    monkeypatch.setattr(pruning,"audit",lambda *a:dict(accepted=True,tested=800,lower_bound=-.004))
    monkeypatch.setattr(pruning,"integral",lambda models,*a:int(not rollback or all(m.width==2 for m in models)))
    monkeypatch.setattr(pruning.PPO,"load",lambda p,**k:original[ord(p.stem[-1])-65])
    assert pruning.prune_population(models,state,tmp_path,lambda:None,tmp_path/"stop",42)
    assert seen==[[2,2,2,2],[1,2,2,2],[1,1,2,2],[1,1,1,2]]
    assert [m.width for m in models]==([2]*4 if rollback else [1]*4)
    assert state["pruning"]["stage"]==("restored" if rollback else "complete")


def test_fine_tune_changes_only_candidate(tmp_path,monkeypatch):
    torch.set_num_threads(1)
    models=[create_model(SnakeEnv(players=2),[4,4],8,i) for i in range(4)]
    candidate=resize(models[0],[3,3],6,"prune")
    original=[{k:v.clone() for k,v in m.policy.state_dict().items()} for m in models]
    monkeypatch.setattr(pruning,"FINE_TUNE_STEPS",256)
    try:
        pruning.fine_tune(candidate,models,0,2,42,tmp_path/"stop")
        assert candidate.num_timesteps==256
        assert candidate.get_env() is None
        assert candidate.rollout_buffer is None
        assert dimensions(candidate)==([3,3],6)
        for m,before in zip(models,original):
            assert all(torch.equal(v,m.policy.state_dict()[k]) for k,v in before.items())
    finally:
        for m in models:
            pruning.detach(m)
        pruning.detach(candidate)
