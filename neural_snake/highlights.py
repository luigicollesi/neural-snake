"""Bounded, observational event clips. Never modify game rewards or timing."""
from collections import deque
from time import monotonic

from .game import DEATH, FRUIT, WIN
from .telemetry import write_json

KINDS = ("death","win","full_board_draw","fruit")
BEFORE = 6
AFTER = 3


class Highlights:
    """Latest clip of each kind per model; rate-limited, atomic disk publication."""
    def __init__(self, directory, names, interval=1.0):
        self.directory = directory
        self.latest = {name:{} for name in names}
        self.counts = {name:{kind:0 for kind in KINDS} for name in names}
        self.dirty = set()
        self.last = {name:float("-inf") for name in names}
        self.interval = interval
        self.sequence = 0

    def record(self, name, kind, phase, group, seat, frames, reward):
        self.sequence += 1
        self.counts[name][kind] += 1
        clip = dict(id=self.sequence,kind=kind,phase=phase,group=list(group),
                    seat=seat,reward=reward,event_index=len(frames)-1,frames=list(frames))
        self.latest[name][kind] = clip
        self.dirty.add(name)
        return clip

    def publish(self, force=False):
        now = monotonic()
        for name in tuple(self.dirty):
            if force or now-self.last[name]>=self.interval:
                write_json(self.directory/f"highlights_{name}.json",
                           dict(events=self.latest[name],counts=self.counts[name]))
                self.last[name]=now
                self.dirty.remove(name)


class MatchHighlights:
    """One short ring per match. Never combine frames across episode resets."""
    def __init__(self, store, phase, group, learners):
        self.store, self.phase = store, phase
        self.group = tuple(group)
        self.learners = tuple(learners)  # (seat, model name)
        self.frames = deque(maxlen=BEFORE+1)
        self.pending = {}

    def feed(self, board):
        if not self.frames or board["turn"]==0:
            self.frames.clear()
            self.pending.clear()
            self.frames.append(board)
            return
        previous = self.frames[-1]
        if board["turn"] != previous["turn"]+1:
            self.frames.clear()
            self.pending.clear()
            self.frames.append(board)
            return
        self.frames.append(board)
        for key,clip in tuple(self.pending.items()):
            name,kind=key
            if self.store.latest[name].get(kind) is not clip:
                del self.pending[key]
                continue
            clip["frames"].append(board)
            self.store.dirty.add(name)
            if len(clip["frames"])-clip["event_index"]-1>=AFTER or board["finished"]:
                del self.pending[key]
        for seat,name in self.learners:
            old,new=previous["snakes"][seat],board["snakes"][seat]
            if not old["alive"]:
                continue
            events=[]
            components=board.get('reward_components')
            values=components[seat] if components is not None else dict(fruit=FRUIT,death=DEATH,win=WIN)
            # Game.step grows even when the same move is fatal; components
            # must be displayed separately, not inferred from reward sign.
            if len(new["body"])>len(old["body"]):
                events.append(("fruit",values["fruit"]))
            if not new["alive"]:
                events.append(("death",values["death"]))
            if board["winner"]==seat:
                events.append(("win",values["win"]))
            if board["full_board_draw"]:
                events.append(("full_board_draw",0.0))
            for kind,reward in events:
                clip=self.store.record(name,kind,self.phase,self.group,seat,self.frames,reward)
                if not board["finished"] and new["alive"]:
                    self.pending[name,kind]=clip
        self.store.publish()

    def finish(self):
        self.pending.clear()
        self.frames.clear()
