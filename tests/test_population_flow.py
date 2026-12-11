"""Controller tests with scripted outcomes; PPO math is covered separately."""
import json
from types import SimpleNamespace
import pytest

from neural_snake import population


@pytest.mark.parametrize("scenario",["unqualified","retry","incomplete_validation"])
def test_population_stage_gates(tmp_path,monkeypatch,scenario):
    args=SimpleNamespace(output=tmp_path,players=2,seed=42,channels=[4],features=8,
                         matches=2,opponent=["train1","train2"],validation=["heldout"],
                         validation_rounds=1)
    observed=[]
    original_write=population.write_json
    def capture(path,data):
        if path.name=="population.json":
            observed.append(json.loads(json.dumps(data)))
        original_write(path,data)
    monkeypatch.setattr(population,"write_json",capture)
    calls={"qualify":0,"learn":0,"verify":0,"update":0,"validate":0}
    class Model:
        num_timesteps=0
        def get_env(self):
            return SimpleNamespace(close=lambda:None)
    monkeypatch.setattr(population.OpponentManager,"resolve",lambda self,refs:refs)
    monkeypatch.setattr(population,"validate_pools",lambda *a:None)
    monkeypatch.setattr(population,"load_opponents",lambda refs:[object() for _ in refs])
    monkeypatch.setattr(population,"make_vec_env",lambda *a,**k:None)
    monkeypatch.setattr(population,"create_model",lambda *a:Model())
    monkeypatch.setattr(population,"atomic_save",lambda model,path:path.write_bytes(b"test"))

    order=[]
    def qualify(model,monitor,goal,directory,**kwargs):
        assert kwargs["interleave"]
        calls["qualify"]+=1
        name=directory.name
        order.append(name)
        yield None
        order.append(name)
        if scenario=="unqualified" and name=="B":
            return "match_limit"
        return "all_opponents_beaten"

    def play(models,group,seed,*,learn,on_frame,reward_config):
        key="learn" if learn else "verify"
        calls[key]+=1
        # All learning rounds fill the board, first frozen match fails in retry case.
        success=learn or scenario!="retry" or calls["verify"]>1
        return dict(group=list(group),winner=None,full_board_draw=success,turns=10,
                    occupancy=1.0 if success else .5,rewards={str(i):0.0 for i in group},
                    turns_played={str(i):10 for i in group},survived_turns={str(i):10 for i in group},
                    fruits_eaten={str(i):0 for i in group},death_causes={str(i):() for i in group},reward_bonus={str(i):0. for i in group},
                    reward_loss={str(i):0. for i in group},victory_kind={str(i):"" for i in group},survivors=list(group)),{i:SimpleNamespace(buffer_size=256) for i in group} if learn else {}

    def update(models,buffers):
        assert set(buffers)==set(range(4))
        calls["update"]+=1

    def validate(*a,**k):
        calls["validate"]+=1
        return {"complete":scenario!="incomplete_validation"}

    monkeypatch.setattr(population,"match_batches",qualify)
    monkeypatch.setattr(population,"play_match",play)
    monkeypatch.setattr(population,"update_round",update)
    monkeypatch.setattr(population,"validate",validate)
    def prune(models,state,*args):
        assert state["verification"]["complete"]
        state["phase"]="pruning"
        return True
    monkeypatch.setattr(population,"prune_population",prune)
    population.run(args)
    state=json.loads((tmp_path/"population.json").read_text())
    assert calls["qualify"]==4
    assert order==list("ABCDABCD")
    preparation=[x["setup"]["done"] for x in observed if x["phase"]=="preparation" and x["setup"]]
    assert preparation==[0,0,1,1,2]
    initialized=[x["initialized"] for x in observed if x["phase"]=="initialization"]
    assert initialized==[0,1,2,3,4]
    assert all((tmp_path/f"model_{name}.zip").exists() for name in "ABCD")
    if scenario=="unqualified":
        assert state["reason"]=="qualification_incomplete"
        assert calls["learn"]==calls["verify"]==calls["validate"]==0
    elif scenario=="retry":
        assert state["phase"]=="completed"
        assert state["reason"]=="full_board_verified"
        assert calls["learn"]==12 and calls["update"]==6
        assert calls["verify"]==8 and calls["validate"]==4
    else:
        assert state["phase"]=="stopped"
        assert state["reason"]=="validation_incomplete"
        assert calls["learn"]==6 and calls["validate"]==4
