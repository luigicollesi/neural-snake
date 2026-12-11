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
    root=tk.Tk()
    app=dashboard.Dashboard(root)
    try:
        root.update_idletasks()
        assert len(app.table.get_children())==4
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
