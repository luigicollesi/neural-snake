"""Immutable reward profiles; no observation or action transformation."""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class RewardConfig:
    survival: float = .01
    fruit: float = .1
    reverse: float = -10.
    wall: float = -10.
    self_body: float = -9.5
    other_body: float = -9.
    head_to_head: float = -8.5
    starvation: float = -9.
    win_base: float = 10.
    win_direct_bonus: float = 2.

    def __post_init__(self):
        for key,value in asdict(self).items():
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or abs(value)>1000:
                raise ValueError(f"Invalid reward: {key} (finite, magnitude <= 1000)")
            if key in DEATH_KEYS and value>=0:
                raise ValueError(f"{key}: death penalties must be negative")
            if key not in DEATH_KEYS and value<0:
                raise ValueError(f"{key}: gains must be nonnegative")
        if self.win_base<=0:
            raise ValueError("win_base must be positive")

    def death(self, causes):
        return min(getattr(self,cause) for cause in causes)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data,dict) or set(data)!=set(cls.__dataclass_fields__):
            raise ValueError("Reward profile must contain exactly the supported fields")
        return cls(**data)

    @classmethod
    def load(cls,path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self,path):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.to_dict(),indent=2),encoding="utf-8")
        temp.replace(path)


DEATH_KEYS=("reverse","wall","self_body","other_body","head_to_head","starvation")
DEFAULT_REWARDS=RewardConfig()
LEGACY_REWARDS=RewardConfig(survival=0,self_body=-10,other_body=-10,head_to_head=-10,
                            starvation=-10,win_direct_bonus=0)
