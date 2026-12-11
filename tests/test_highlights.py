"""Real game transitions, bounded memory and per-member isolation."""
from neural_snake.game import Game, Snake
from neural_snake.rewards import LEGACY_REWARDS
from neural_snake.highlights import Highlights, MatchHighlights, BEFORE, AFTER
from neural_snake.telemetry import snapshot
import json


def test_fruit_and_death_same_turn(tmp_path):
    store=Highlights(tmp_path,"AB")
    record=MatchHighlights(store,"self_play",["A","B"],[(0,"A"),(1,"B")])
    game=Game(players=2,size=7,fruit_count=0,seed=1,reward_config=LEGACY_REWARDS)
    game.snakes=[Snake([(2,2),(2,3),(2,4)]),Snake([(4,2),(4,3),(4,4),(4,5)]),
                 Snake([],alive=False),Snake([],alive=False)]
    game.food={(3,2)}
    record.feed(snapshot(game))
    rewards=game.step([3,2,0,0])
    record.feed(snapshot(game))
    store.publish(force=True)
    assert rewards[:2]==[-9.9,10.1]
    assert set(store.latest["A"])=={"fruit","death"}
    assert set(store.latest["B"])=={"fruit","win"}
    assert store.latest["A"]["death"]["reward"]==-10
    assert store.latest["B"]["win"]["reward"]==10
    assert store.latest["A"]["fruit"]["reward"]==.1
    assert store.latest["A"]["death"]["frames"][-1]["snakes"][0]["alive"] is False
    assert json.loads((tmp_path/"highlights_B.json").read_text())["counts"]["win"]==1


def test_bounded_replay_and_no_cross_match_frames(tmp_path):
    store=Highlights(tmp_path,"A",interval=1e9)
    record=MatchHighlights(store,"qualification",["A","Bot"],[(0,"A")])
    def frame(turn,length):
        return dict(turn=turn,size=15,finished=False,winner=None,full_board_draw=False,food=[],
                    snakes=[dict(body=[(0,0)]*length,alive=True,health=100),
                            dict(body=[(1,1)],alive=True,health=100)])
    record.feed(frame(0,1))
    for turn in range(1,1001):
        record.feed(frame(turn,turn+1 if turn<998 else 998))
    clip=store.latest["A"]["fruit"]
    assert len(record.frames)<=BEFORE+1
    assert len(record.pending)<=4
    assert len(clip["frames"])<=BEFORE+1+AFTER
    assert clip["event_index"]<=BEFORE
    assert store.counts["A"]["fruit"]==997
    record.feed(frame(0,1))
    record.feed(frame(1,2))
    clip=store.latest["A"]["fruit"]
    assert [f["turn"] for f in clip["frames"]]==[0,1]
    assert len(store.latest["A"])==1


def test_integral_draw_is_zero_and_all_members_are_recorded(tmp_path):
    store=Highlights(tmp_path,"ABCDEFGH")
    for names in ("ABCD","EFGH"):
        rec=MatchHighlights(store,"verification",names,enumerate(names))
        game=Game(players=4,seed=2)
        rec.feed(snapshot(game))
        game.turn=1
        game.full_board_draw=True
        game.finished=True
        rec.feed(snapshot(game))
    store.publish(force=True)
    assert len(list(tmp_path.glob("highlights_*.json")))==8
    for name in "ABCDEFGH":
        clip=store.latest[name]["full_board_draw"]
        assert clip["reward"]==0
        assert clip["group"][clip["seat"]]==name
        assert clip["phase"]=="verification"
        assert store.counts[name]["full_board_draw"]==1
