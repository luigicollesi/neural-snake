"""Individual growth from unmodified per-match rewards, at PPO update boundaries."""
from collections import deque
import csv
import math
import random

import numpy as np
import torch

from .checkpoint import atomic_save
from .game import DEATH
from .importance import activation_importance, sample_observations
from .resize import dimensions, output_errors, resize, parameters

WINDOW = 100
MIN_STEPS = 4096
MAX_PARAMETERS = 4_000_000
MIN_NET_GAIN = .25
MIN_BONUS_GAIN = .10
MIN_LOSS_REDUCTION = .25


def parameter_count(channels, features):
    incoming, total = 13, 0
    for width in channels:
        total += width*(9*incoming+1)
        incoming = width
    return total + features*(225*incoming+1) + 5*(features+1)


class RewardTrend:
    """Three non-overlapping windows, aligned to complete opponent rotations."""
    def __init__(self, period=1, window=WINDOW, min_steps=MIN_STEPS):
        self.window = math.ceil(window/period)*period
        self.min_steps = min_steps
        self.samples = deque(maxlen=3*self.window)
        self.matches = 0
        self.checked = 0
        self.since_steps = 0
        self.blocked = False
        self.calibration = None
        self.decision = "waiting_matches"

    def remember(self, observations):
        # Retain only a small, independent copy of recent on-policy states.
        self.calibration=sample_observations(observations)

    def record(self, reward, died, *, bonus=None, loss=None):
        # The only negative component is the original death penalty. A fatal
        # fruit pickup contributes to BOTH components, not just the net sign.
        # Legacy callers can still supply fixed-reward outcomes; production
        # passes the exact accumulated components from the simulator.
        if bonus is None and loss is None:
            loss = -DEATH if died else 0.0
            bonus = max(0.0, float(reward)+loss)
        if bonus is None or loss is None or not all(math.isfinite(x) and x>=0 for x in (bonus,loss)):
            raise ValueError('Invalid reward components')
        if not math.isfinite(float(reward)):
            raise ValueError("Non-finite match reward")
        self.samples.append((bonus,loss))
        self.matches += 1

    @staticmethod
    def mean(rows):
        n=len(rows)
        if not n:
            return dict(bonus=0.0,loss=0.0,net=0.0)
        bonus=sum(x[0] for x in rows)/n
        loss=sum(x[1] for x in rows)/n
        return dict(bonus=bonus,loss=loss,net=bonus-loss)

    def summary(self):
        return self.mean(list(self.samples)[-self.window:])

    def stalled(self, steps):
        if self.blocked:
            return False
        if len(self.samples)<3*self.window:
            self.decision="waiting_matches"
            return False
        if steps-self.since_steps<self.min_steps:
            self.decision="waiting_steps"
            return False
        if self.matches-self.checked<self.window:
            return False
        self.checked=self.matches
        rows=list(self.samples)
        a,b,c=(self.mean(rows[i:i+self.window]) for i in range(0,len(rows),self.window))
        def slow(old,new):
            net=new["net"]-old["net"]
            bonus=new["bonus"]-old["bonus"]
            loss=old["loss"]-new["loss"]
            # Component improvements only count if the other component does
            # not deteriorate enough to offset them.
            improving=(net>=MIN_NET_GAIN or
                       (bonus>=MIN_BONUS_GAIN and loss>-MIN_LOSS_REDUCTION and net>=0) or
                       (loss>=MIN_LOSS_REDUCTION and bonus>-MIN_BONUS_GAIN and net>=0))
            return not improving
        stalled=slow(a,b) and slow(b,c)
        self.decision="stalled" if stalled else "improving"
        return stalled

    def reset(self, steps):
        self.samples.clear()
        self.matches=self.checked=0
        self.since_steps=steps
        self.blocked=False
        self.calibration=None
        self.decision="waiting_matches"


def next_architecture(model, expansions):
    channels,features=dimensions(model)
    if (expansions+1)%3==0:
        channels=[*channels,channels[-1]]
    else:
        channels=[max(w+1,math.ceil(w*1.25)) for w in channels]
        features=max(features+1,math.ceil(features*1.25))
    if parameter_count(channels,features)>MAX_PARAMETERS:
        return None
    return channels,features


def expand_in_place(model, channels, features, seed, observations=None):
    """Replace only policy+architecture, retaining env, callbacks, RNG and rollout state.

    Called after training an entire on-policy batch, before collecting the next.
    The optimizer must be recreated for the new tensor shapes.
    """
    py_state=random.getstate()
    np_state=np.random.get_state()
    candidate=None
    try:
        with torch.random.fork_rng(devices=[]):
            candidate=resize(model,channels,features,"grow",seed,symmetry_break=True)
            errors=output_errors(model,candidate,seed,observations)
            if not all(math.isfinite(v) and v<=1e-4 for v in errors.values()):
                raise ValueError(f"Net2Net equivalence failed: {errors}")
            # Keep the original algorithm object: callback.model and the
            # active external-game ID/rotation remain valid.
            model.policy=candidate.policy
            model.policy_kwargs=candidate.policy_kwargs
            model.rollout_buffer=None
            return errors
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        if candidate is not None and candidate.get_env() is not None:
            candidate.get_env().close()


def maybe_expand(model, trend, agent, directory, phase, seed):
    agent.update(reward_trend=trend.summary(),trend_matches=min(len(trend.samples),trend.window))
    stalled=trend.stalled(model.num_timesteps)
    diagnostic=dict(status=trend.decision,matches=len(trend.samples),required_matches=3*trend.window,
                    steps=model.num_timesteps-trend.since_steps,required_steps=trend.min_steps,
                    checked=trend.checked)
    previous=agent.get("growth_diagnostic",{})
    agent["growth_diagnostic"]=diagnostic
    if (previous.get("status"),previous.get("checked"))!=(diagnostic["status"],diagnostic["checked"]):
        print(f"[Growth] {agent['name']}: {trend.decision} | "
              f"matches {diagnostic['matches']}/{diagnostic['required_matches']} | "
              f"trained steps {diagnostic['steps']}/{diagnostic['required_steps']}",flush=True)
    if not stalled:
        return False
    target=next_architecture(model,agent.get("expansions",0))
    if target is None:
        trend.blocked=True
        trend.decision="resource_guard"
        agent["growth_status"]="resource_guard"
        agent["growth_diagnostic"]["status"]=trend.decision
        print(f"[Growth] {agent['name']}: parameter safety guard reached; learning continues",flush=True)
        return False
    old=parameters(model)
    # One bounded pre-growth backup per member, never an unbounded collection.
    atomic_save(model,directory/"pre_growth.zip")
    try:
        if trend.calibration is not None:
            _,diagnostics=activation_importance(model,trend.calibration)
            agent["growth_activity"]=diagnostics
            print(f"[Growth] {agent['name']}: sampled dormant fractions {diagnostics['dormant_fraction']}",flush=True)
        errors=expand_in_place(model,*target,seed,observations=trend.calibration)
    except ValueError as exc:
        trend.blocked=True
        trend.decision="equivalence_failed"
        agent["growth_status"]="equivalence_failed"
        agent["growth_diagnostic"]["status"]=trend.decision
        print(f"[Growth] {agent['name']}: rejected: {exc}; original policy retained",flush=True)
        return False
    channels,features=target
    agent.update(channels=channels,features=features,parameters=parameters(model),
                 expansions=agent.get("expansions",0)+1,growth_status="expanded")
    atomic_save(model,directory.parent/f"model_{agent['name']}.zip")
    agent["saved_steps"]=model.num_timesteps
    path=directory/"growth.csv"
    with path.open("a",newline="",encoding="utf-8") as stream:
        writer=csv.writer(stream)
        if stream.tell()==0:
            writer.writerow(["phase","steps","old_parameters","new_parameters","bonus","loss","net","logits_error","value_error","calibration_states","dormant_fraction"])
        stats=trend.summary()
        writer.writerow([phase,model.num_timesteps,old,agent["parameters"],stats["bonus"],stats["loss"],stats["net"],
                         errors["logits_max_abs"],errors["values_max_abs"],
                         len(trend.calibration) if trend.calibration is not None else 0,
                         agent.get("growth_activity",{}).get("dormant_fraction",[])])
    print(f"[Growth] {agent['name']}: {old} -> {agent['parameters']} parameters; bonus {stats['bonus']:.2f}, loss {stats['loss']:.2f}, net {stats['net']:+.2f}",flush=True)
    trend.reset(model.num_timesteps)
    return True
