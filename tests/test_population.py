from itertools import combinations
import tempfile
import zipfile

import pytest
import json
import torch
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from neural_snake.game import Game, Snake
from neural_snake.env import SnakeEnv
from neural_snake.network import create_model
from neural_snake.tournament import schedule
from neural_snake.self_play import play_match, update_round
from neural_snake.checkpoint import atomic_save, export_population, population_checkpoint


def test_schedule_complete_and_disjoint():
    for players in (2,4):
        rounds=schedule(players,42)
        assert len(rounds)==(3 if players==2 else 35)
        groups=[]
        for left,right in rounds:
            assert len(left)==len(right)==players
            assert set(left).isdisjoint(right)
            assert set(left+right)==set(range(players*2))
            groups.extend([tuple(sorted(left)),tuple(sorted(right))])
        assert set(groups)==set(combinations(range(players*2),players))
        assert len(set(groups))==len(groups)
    assert schedule(2)==[((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2))]


def test_full_board_terminal_preserves_rewards():
    from neural_snake.rewards import LEGACY_REWARDS
    game=Game(size=7,players=2,reward_config=LEGACY_REWARDS)
    body_b=[(0,0),(1,0),(1,1),(0,1)]
    free=(6,6)
    head=(5,6)
    body_a=[head]+[(x,y) for y in range(7) for x in range(7)
                  if (x,y) not in body_b+[head,free]]
    game.snakes=[Snake(body_a),Snake(body_b),Snake([],alive=False),Snake([],alive=False)]
    game.food={free}
    rewards=game.step([3,1,0,0])
    assert game.finished and game.full_board_draw
    assert game.occupancy==1 and game.winner is None
    assert rewards==[0.1,0,0,0]


@pytest.mark.parametrize('players',[2,4])
def test_two_matches_learn_independently_after_round(tmp_path,players):
    torch.set_num_threads(1)
    env=make_vec_env(SnakeEnv,n_envs=1)
    models=[create_model(env,[4],8,42+i) for i in range(players*2)]
    for model in models:
        model.set_logger(configure(folder=str(tmp_path),format_strings=[]))
    before=[{k:v.clone() for k,v in m.policy.state_dict().items()} for m in models]
    buffers={}
    for group in schedule(players)[0]:
        result,part=play_match(models,group,1,learn=True,max_turns=4)
        buffers.update(part)
        assert set(part)==set(group)
        assert result["turns"]<=4
    for m,weights in zip(models,before):
        assert m.num_timesteps==0
        assert all(torch.equal(v,m.policy.state_dict()[k]) for k,v in weights.items())
    with pytest.raises(ValueError,match="every model"):
        update_round(models,{0:buffers[0]})
    assert all(m.num_timesteps==0 for m in models)
    with pytest.raises(ValueError,match="every model"):
        update_round(models,{i:buffers[0] for i in range(len(models))})
    assert all(m.num_timesteps==0 for m in models)
    with pytest.raises(ValueError,match="group"):
        play_match(models,(0,0),1,learn=True)
    update_round(models,buffers)
    for m in models:
        assert m.num_timesteps>0 and m._n_updates>0
        assert m.rollout_buffer is None
        assert all(torch.isfinite(v).all() for v in m.policy.state_dict().values())
    steps=[m.num_timesteps for m in models]
    frozen=[{k:v.clone() for k,v in m.policy.state_dict().items()} for m in models]
    play_match(models,tuple(range(players)),2,learn=False,max_turns=3)
    assert steps==[m.num_timesteps for m in models]
    for m,weights in zip(models,frozen):
        assert all(torch.equal(v,m.policy.state_dict()[k]) for k,v in weights.items())
    env.close()


def test_population_export(tmp_path,monkeypatch):
    volatile=tmp_path/"volatile"
    volatile.mkdir()
    monkeypatch.setattr(tempfile,"tempdir",str(volatile))
    env=make_vec_env(SnakeEnv,n_envs=1)
    for name in "ABCD":
        atomic_save(create_model(env,[4],8,42),volatile/f"model_{name}.zip")
    (volatile/"population.json").write_text(json.dumps({"players":2}))
    dest=export_population(volatile,tmp_path/"population.zip")
    with zipfile.ZipFile(dest) as archive:
        assert set(archive.namelist())=={f"model_{name}.zip" for name in "ABCD"} | {"population.json","checkpoint_manifest.json"}
        assert archive.testzip() is None
    env.close()


def test_population_export_recovers_latest_and_rejects_missing(tmp_path,monkeypatch):
    volatile=tmp_path/"volatile"
    volatile.mkdir()
    monkeypatch.setattr(tempfile,"tempdir",str(volatile))
    torch.set_num_threads(1)
    env=make_vec_env(SnakeEnv,n_envs=1)
    model=create_model(env,[4],8,42)
    (volatile/"population.json").write_text(json.dumps({"players":2}))
    for name in "ABC":
        atomic_save(model,volatile/f"model_{name}.zip")
    model.num_timesteps=256
    latest=volatile/"A/checkpoints/ppo_256_steps.zip"
    atomic_save(model,latest)
    latest.with_name("ppo_512_steps.zip").write_bytes(b"broken")
    assert population_checkpoint(volatile,"model_A.zip")==latest
    destination=tmp_path/"population.zip"
    with pytest.raises(ValueError,match="model_D"):
        export_population(volatile,destination)
    assert not destination.exists()
    atomic_save(model,volatile/"model_D.zip")
    export_population(volatile,destination)
    with zipfile.ZipFile(destination) as archive:
        assert archive.read("model_A.zip")==latest.read_bytes()
        manifest=json.loads(archive.read("checkpoint_manifest.json"))
        assert manifest["model_A.zip"]["steps"]==256
        assert manifest["model_B.zip"]["steps"]==0
    env.close()


def test_qualified_model_can_be_saved_and_resumed_without_environment(tmp_path):
    from neural_snake.population import release_qualification
    from stable_baselines3 import PPO
    import weakref
    import gc
    torch.set_num_threads(1)
    env=make_vec_env(SnakeEnv,n_envs=1)
    model=create_model(env,[4],8,42)
    old_buffer=weakref.ref(model.rollout_buffer)
    release_qualification(model)
    gc.collect()
    assert old_buffer() is None
    assert model.get_env() is None
    assert model.rollout_buffer is None
    atomic_save(model,tmp_path/"qualified.zip")
    restored=PPO.load(tmp_path/"qualified.zip",env=env,device="cpu")
    assert restored.rollout_buffer is not None
    for key,value in model.policy.state_dict().items():
        torch.testing.assert_close(value,restored.policy.state_dict()[key])
    env.close()


def test_accumulation_keeps_gae_and_weights_until_one_update(tmp_path):
    import numpy as np
    from neural_snake.self_play import RoundBatch, BUFFER_FIELDS
    torch.set_num_threads(1)
    env=make_vec_env(SnakeEnv,n_envs=1)
    models=[create_model(env,[4],8,42+i) for i in range(4)]
    for m in models:
        m.set_logger(configure(folder=str(tmp_path),format_strings=[]))
    before=[{k:v.clone() for k,v in m.policy.state_dict().items()} for m in models]
    batch=RoundBatch(4,target=1000,maximum=1000,max_rounds=3)
    expected=[[] for m in models]
    try:
        for turn,pair in enumerate(schedule(2)):
            buffers={}
            for group in pair:
                _,part=play_match(models,group,turn+42,learn=True,max_turns=3)
                buffers.update(part)
            for i,b in buffers.items():
                expected[i].append({k:getattr(b,k).copy() for k in BUFFER_FIELDS})
            batch.add(buffers)
            assert batch.ready==(turn==2)
        for m,weights in zip(models,before):
            assert m.num_timesteps==0
            assert all(torch.equal(v,m.policy.state_dict()[k]) for k,v in weights.items())
        merged=batch.drain()
        assert batch.rounds==0
        for i,b in merged.items():
            for k in BUFFER_FIELDS:
                np.testing.assert_array_equal(getattr(b,k),np.concatenate([x[k] for x in expected[i]]))
        update_round(models,merged)
        assert all(m.num_timesteps==merged[i].buffer_size and m._n_updates<=5 for i,m in enumerate(models))
        assert all(m.n_epochs==10 and m.target_kl==.02 for m in models)
    finally:
        env.close()
