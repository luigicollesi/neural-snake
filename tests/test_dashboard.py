"""Headless dashboard contracts and an optional real Tk smoke test."""
import os
from pathlib import Path

import pytest

tk=pytest.importorskip("tkinter")
from neural_snake import dashboard


def test_desktop_always_unlimited_population(tmp_path):
    cmd=dashboard.population_command(tmp_path,2,
        ["battlesnake:snork@auto","battlesnake:snek@auto"],
        ["battlesnake:hovering-hobbs@auto"],42)
    assert "neural_snake.population" in cmd
    assert cmd[cmd.index("--matches")+1]=="0"
    assert cmd[cmd.index("--players")+1]=="2"
    assert "--resume" not in cmd and "--validation-rounds" not in cmd
    assert cmd.count("--opponent")==2
    assert cmd.count("--validation")==1


def test_bounded_occupancy_tail(tmp_path):
    path=tmp_path/"self_play.csv"
    with path.open("w") as f:
        f.write("cycle,round,arena,group,winner,turns,occupancy,full_board_draw\n")
        for i in range(10000):
            f.write(f"{i},1,1,AB,,20,{(i%10)/10},False\n")
        f.write("10000,1,1,AB,,20,0.99")
    values=dashboard.recent_occupancy(path,limit=600)
    assert len(values)==600
    assert values[-1]==.9 and .99 not in values


def test_phase_progress_not_global_percentage():
    data={"phase":"qualification","agents":[{"status":"qualified"},{"status":"pending"}],
          "round":2,"rounds":3,"verification":{"passed":4,"total":6}}
    assert dashboard.phase_progress(data,{})[:2]==(1,2)
    data["phase"]="self_play"
    assert dashboard.phase_progress(data,{})[:2]==(2,3)
    data["phase"]="verification"
    assert dashboard.phase_progress(data,{})[:2]==(4,6)
    data["phase"]="validation"
    assert dashboard.phase_progress(data,{"A":{"complete":True}})[:2]==(1,2)


@pytest.mark.skipif(os.name=="posix" and not os.environ.get("DISPLAY"),reason="Requires a Tk display")
def test_dashboard_real_widgets(monkeypatch,tmp_path):
    from neural_snake import opponents
    monkeypatch.setattr(opponents,"config_path",lambda:tmp_path/"opponents.json")
    monkeypatch.setattr(Path,"home",lambda:tmp_path)
    root=tk.Tk()
    app=dashboard.Dashboard(root)
    try:
        root.update_idletasks()
        assert len(app.table.get_children())==4
        assert app.reward_config==dashboard.DEFAULT_REWARDS
        app.edit_rewards()
        root.update_idletasks()
        dialogs=[w for w in root.winfo_children() if isinstance(w,tk.Toplevel)]
        assert len(dialogs)==1 and dialogs[0].title()=="Configuração de recompensas"
        dialogs[0].destroy()
        app.players.set("Battle Royale")
        app.refresh_idle()
        assert len(app.table.get_children())==8
        app.draw_arenas()
        assert app.display_names==list("ABCDEFGH")
        texts=[app.board.itemcget(item,"text") for item in app.board.find_all() if app.board.type(item)=="text"]
        assert all(f"Rede {name}" in texts for name in "ABCDEFGH")
        from neural_snake.game import Game
        from neural_snake.telemetry import snapshot
        board=snapshot(Game(players=4,seed=2))
        for i,name in enumerate("ABCDEFGH"):
            group="ABCD" if i<4 else "EFGH"
            clip=dict(id=i+1,kind="fruit",phase="self_play",group=list(group),seat=i%4,
                      reward=.1,event_index=1,frames=[board,board])
            app.highlight_data[name]=dict(events={"fruit":clip},counts={"fruit":1})
        assert app.advance_highlights()
        app.draw_arenas()
        assert all(app.playback(name)["clip"]["kind"]=="fruit" for name in "ABCDEFGH")
        app.draw_chart()
        app.directory=tmp_path
        (tmp_path/"train.log").write_text("[Setup] test ready\n"*500)
        app.update_log()
        assert int(app.console.index("end-1c").split(".")[0])<=dashboard.LOG_LINES
        assert "test ready" in app.console.get("1.0","end")
        app.update_log()
        app.directory=None
        app.set_phase("self_play")
        assert app.last_phase=="self_play"
        assert app.process is None
    finally:
        app.close()


def test_clip_selection_does_not_starve_rare_event():
    events={"death":{"kind":"death","id":99},"fruit":{"kind":"fruit","id":100},
            "win":{"kind":"win","id":4}}
    assert dashboard.next_clip(events,{})["kind"]=="win"
    assert dashboard.next_clip(events,{"win":4})["kind"]=="death"
    assert dashboard.next_clip(events,{"win":4,"death":99})["kind"]=="fruit"
    assert dashboard.next_clip(events,{"win":4,"death":99,"fruit":100}) is None


def test_measured_setup_and_member_progress():
    agents=[dict(name="A",status="qualified",covered=2),dict(name="B",status="training",covered=1)]
    data=dict(phase="preparation",agents=agents,setup=dict(done=3,total=10),opponent_count=2,rounds=3)
    assert dashboard.phase_progress(data,{})[:2]==(3,10)
    data.update(phase="initialization",initialized=1)
    assert dashboard.phase_progress(data,{})[:2]==(1,2)
    assert dashboard.member_progress(data,agents[0]).startswith("100%")
    assert dashboard.member_progress(data,agents[1]).startswith("0%")
    data["phase"]="qualification"
    assert dashboard.phase_progress(data,{})[:2]==(3,4)
    assert dashboard.member_progress(data,agents[1]).startswith("50%")
    agents[1]["covered"]=0
    assert dashboard.phase_progress(data,{})[:2]==(2,4)
    data.update(phase="self_play",cycle_integrals=1,round=3,completed_rounds=3)
    assert dashboard.phase_progress(data,{})[:2]==(1,6)
    data.update(phase="validation_setup",setup=dict(done=2,total=5))
    assert dashboard.phase_progress(data,{})[:2]==(2,5)
    data.update(phase="validation",validation_progress={"A":{"done":3,"total":4},"B":{"done":0,"total":4}})
    assert dashboard.phase_progress(data,{})[:2]==(3,8)
    assert dashboard.member_progress(data,agents[0]).startswith("75%")


def test_console_reads_only_new_bytes_and_caps_backlog(tmp_path):
    path=tmp_path/"train.log"
    path.write_bytes(b"\x1b[31mfirst\x1b[0m\r\n")
    pos,text=dashboard.read_log_chunk(path,0)
    assert text=="first\n"
    assert dashboard.read_log_chunk(path,pos)==(pos,"")
    with path.open("ab") as stream:
        stream.write(b"second\n")
    pos,text=dashboard.read_log_chunk(path,pos)
    assert text=="second\n"
    with path.open("ab") as stream:
        stream.write(b"x"*100000)
    end,text=dashboard.read_log_chunk(path,pos,limit=128)
    assert end==path.stat().st_size
    assert text.endswith("x"*128)
    assert len(text)<250
    path.write_text("new\n")
    assert dashboard.read_log_chunk(path,end)[1]=="new\n"


def test_pruning_progress_is_not_compression_target():
    data=dict(phase="pruning",agents=[dict(status="qualified") for _ in range(4)],
              pruning=dict(done=4,stage="population_check"))
    assert dashboard.phase_progress(data,{})[:2]==(4,5)
    data["pruning"]["stage"]="complete"
    assert dashboard.phase_progress(data,{})[:2]==(5,5)
    agent=dict(prune_status="finished",prune_original_parameters=100,parameters=75)
    assert dashboard.member_progress(data,agent)=="−25% · pronta"


def test_reward_profile_is_passed_to_worker(tmp_path):
    profile=tmp_path/"rewards.json"
    dashboard.RewardConfig(wall=-15).save(profile)
    cmd=dashboard.population_command(tmp_path,2,["battlesnake:snork@auto","battlesnake:snek@auto"],["battlesnake:hovering-hobbs@auto"],42,profile)
    assert cmd[cmd.index("--reward-config")+1]==str(profile)
    assert dashboard.RewardConfig.load(profile).wall==-15


def test_experimental_command_and_budget(tmp_path):
    cmd=dashboard.experiment_command(tmp_path,["battlesnake:snek@auto","battlesnake:snork@auto"],42,tmp_path/"rewards.json")
    assert "neural_snake.experiment" in cmd
    assert "--validation" not in cmd
    assert cmd[cmd.index("--suite")+1]=="ddqn"
    assert cmd[cmd.index("--steps")+1]=="65536"
    legacy=dashboard.experiment_command(tmp_path,["battlesnake:snek@auto","battlesnake:snork@auto"],42,tmp_path/"rewards.json",131072,"legacy")
    assert legacy[legacy.index("--suite")+1]=="legacy"
    assert legacy[legacy.index("--steps")+1]=="131072"
    agents=[dict(name=n,steps=256,status="queued") for n in "ABCD"]
    state=dict(experiment=True,phase="experiment",budget=512,agents=agents)
    assert dashboard.phase_progress(state,{})[:2]==(1024,2048)
    assert dashboard.member_progress(state,agents[0])=="256/512"


@pytest.mark.skipif(os.name=="posix" and not os.environ.get("DISPLAY"),reason="Requires a Tk display")
def test_experiment_dashboard_metrics(monkeypatch,tmp_path):
    from neural_snake import opponents
    monkeypatch.setattr(opponents,"config_path",lambda:tmp_path/"opponents.json")
    monkeypatch.setattr(Path,"home",lambda:tmp_path)
    root=tk.Tk()
    app=dashboard.Dashboard(root)
    try:
        app.players.set("Experimento 1x1")
        app.refresh_idle()
        root.update_idletasks()
        assert app.metric_titles["qualified"].get()=="Orçamento concluído"
        agents=[dict(name=n,method=m,status="queued",steps=256,matches=5,self_matches=0,
                     qualifying_win_rate=.2,mean_survived_turns=8.,mean_fruits=.5,
                     trend_matches=5,reward_trend=dict(net=-8.),curve=[dict(steps=256,survival=8.)])
                for n,m in zip("ABCD",("PPO","PPO vf=0.1","PPO SB3","Double DQN"))]
        app.population_data=dict(experiment=True,phase="experiment",players=2,agents=agents,
                                 budget=512,cycle=1,elapsed_seconds=10,opponent_count=2)
        app.update_population()
        app.draw_arenas()
        app.draw_chart()
        assert app.metrics["qualified"].get()=="0 / 4"
        assert app.table.item("D","values")[0]=="D · Double DQN"
        assert app.table.item("D","values")[3]=="8.00"
        assert app.percent.get()=="50%"
    finally:
        app.close()
