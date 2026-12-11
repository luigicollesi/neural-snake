"""Sequential width minimization with frozen peers and a fresh population gate."""
import csv
from itertools import combinations
import math
import random
from statistics import median

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from .checkpoint import atomic_save
from .compare import paired_bound, benchmark
from .env import SnakeEnv, observe
from .importance import activation_importance
from .network import parameters
from .resize import dimensions, resize
from .self_play import play_match
from .tournament import schedule
from .rewards import DEFAULT_REWARDS, RewardConfig

AUDIT_GAMES=800
MARGIN=.005
FINE_TUNE_STEPS=2048


CALIBRATION_GAMES=4
CALIBRATION_STATES=128


def calibration(models,index,groups,rng,stop):
    """Reservoir sample from complete frozen matches, independent of audit seeds."""
    samples=[]
    seen=0
    for lineup in rng.sample(groups,min(CALIBRATION_GAMES,len(groups))):
        if stop.exists():
            return None
        group=rng.sample(lineup,len(lineup))
        seat=group.index(index)
        def frame(game):
            nonlocal seen
            if game.finished or not game.snakes[seat].alive:
                return
            seen+=1
            slot=seen-1 if seen<=CALIBRATION_STATES else rng.randrange(seen)
            if slot<CALIBRATION_STATES:
                obs=observe(game,seat)
                if slot==len(samples):
                    samples.append(obs)
                else:
                    samples[slot]=obs
        integral(models,group,rng.randrange(2**63),frame)
    if not samples:
        raise RuntimeError("No live calibration observations")
    return np.stack(samples)


def targets(model):
    """Coarse width reduction, then individual coordinates down to one unit."""
    channels, features=dimensions(model)
    widths=[*channels,features]
    coarse=[max(1,math.floor(w*.8)) for w in widths]
    if coarse!=widths:
        yield coarse[:-1],coarse[-1]
    # Exhaust all single-neuron/filter removals if a coarse proposal fails.
    for i in sorted(range(len(widths)),key=lambda j:widths[j],reverse=True):
        if widths[i]>1:
            smaller=widths.copy()
            smaller[i]-=1
            if smaller!=coarse:
                yield smaller[:-1],smaller[-1]


def detach(model):
    env=model.get_env()
    if env is not None:
        env.close()
    model.env=None
    model.rollout_buffer=None
    model._last_obs=None
    model._last_episode_starts=None


class StopCandidate(BaseCallback):
    def __init__(self,stop):
        super().__init__()
        self.stop=stop

    def _on_step(self):
        return not self.stop.exists()


class PeerRotation:
    """Visit every opponent combination before repeating a lineup."""
    def __init__(self,count,slots,seed):
        self.groups=list(combinations(range(count),slots))
        self.rng=random.Random(seed)
        self.rng.shuffle(self.groups)
        self.cursor=0

    def next(self):
        group=self.groups[self.cursor]
        self.cursor+=1
        if self.cursor==len(self.groups):
            self.cursor=0
            self.rng.shuffle(self.groups)
        return tuple(self.rng.sample(group,len(group)))


def fine_tune(candidate, peers, index, players, seed, stop, reward_config=DEFAULT_REWARDS):
    # Only the candidate learns; already-pruned peers automatically participate.
    pool=[lambda obs,m=m: m.predict(obs,deterministic=True)[0]
          for j,m in enumerate(peers) if j!=index]
    env=SnakeEnv(players=players,opponent_pool=pool,rotation=PeerRotation(len(pool),players-1,seed),reward_config=reward_config)
    previous=candidate.get_env()
    if previous is not None:
        previous.close()
    try:
        candidate.set_env(env)
        candidate.set_random_seed(seed)
        candidate.learn(total_timesteps=FINE_TUNE_STEPS,reset_num_timesteps=False,
                        callback=StopCandidate(stop))
    finally:
        detach(candidate)


def groups_for(count,index,players):
    return [(index,*group) for group in combinations(
        [j for j in range(count) if j!=index],players-1)]


@torch.inference_mode()
def integral(models,group,seed,observer=None,reward_config=DEFAULT_REWARDS):
    result,_=play_match(models,group,seed,learn=False,on_frame=observer,reward_config=reward_config)
    return int(result["full_board_draw"])


def faster(reference,candidate):
    """Alternate order to reduce warm-up/thermal bias; compare median ratios."""
    ratios=[]
    for i in range(3):
        if i%2:
            after,before=benchmark(candidate),benchmark(reference)
        else:
            before,after=benchmark(reference),benchmark(candidate)
        ratios.append(after['p50_ms']/max(before['p50_ms'],1e-12))
    return median(ratios)<1


def screen(models, candidate, index, groups, rng, stop):
    trial=list(models)
    trial[index]=candidate
    for group in groups:
        if stop.exists():
            return False
        # Every possible lineup must still achieve the actual self-play goal.
        if not integral(trial,rng.sample(group,len(group)),rng.randrange(2**63)):
            return False
    return True


def loss_audit(trial, reference, groups, rng, stop, progress, games=AUDIT_GAMES):
    """Conservative paired loss test; reference only needed on candidate failure.

    A candidate success cannot be a paired loss. Treat unobserved gains as
    zero, which gives a valid conservative lower bound on the improvement.
    """
    successes=checks=0
    for j in range(games):
        if stop.exists():
            return None
        lineup=rng.choice(groups)
        group=rng.sample(lineup,len(lineup))
        seed=rng.randrange(2**63)
        a=trial(group,seed)
        successes+=a
        if not a:
            checks+=1
            if reference(group,seed):
                progress(j+1,games)
                return dict(accepted=False,tested=j+1,reason="integral_loss",
                            reference_checks=checks,candidate_integral_rate=successes/(j+1))
        if (j+1)%10==0 or j+1==games:
            progress(j+1,games)
    # No observed losses; unknown gains are conservatively counted as ties.
    report=paired_bound(np.zeros(games),np.zeros(games),.05)
    report=dict(lower_bound=report["lower_bound"],tested=games,
                candidate_integral_rate=successes/games,reference_checks=checks)
    report["accepted"]=report["lower_bound"]>=-MARGIN
    return report


def audit(models,original,candidate,index,groups,rng,stop,progress,games=AUDIT_GAMES):
    reference=list(models)
    reference[index]=original
    trial=list(models)
    trial[index]=candidate
    return loss_audit(lambda group,seed:integral(trial,group,seed),
                      lambda group,seed:integral(reference,group,seed),
                      groups,rng,stop,progress,games)


def restore_member(models,state,output,i):
    agent=state["agents"][i]
    name=agent["name"]
    restored=PPO.load(output/f"pre_prune_{name}.zip",device="cpu")
    if hasattr(models[i],"_logger"):
        restored.set_logger(models[i].logger)
    detach(models[i])
    detach(restored)
    models[i]=restored
    channels,features=dimensions(restored)
    agent.update(channels=channels,features=features,parameters=parameters(restored),
                 steps=restored.num_timesteps,saved_steps=restored.num_timesteps,
                 prune_status="rolled_back",prune_reductions=0)


def prune_population(models,state,output,publish,stop,seed,observer_factory=None):
    # Candidate policies stay in memory; root checkpoints remain authoritative
    # until the collective tests pass. A safe stop discards unverified changes.
    passed=False
    try:
        passed=_prune_population(models,state,output,publish,stop,seed,observer_factory)
        return passed
    finally:
        if not passed:
            for i,agent in enumerate(state["agents"]):
                if agent.get("prune_reductions",0):
                    restore_member(models,state,output,i)
                    # A save failure during the final commit must not leave
                    # an accepted subset exported as the final population.
                    atomic_save(models[i],output/f"model_{agent['name']}.zip")
            if state.get("pruning"):
                state["pruning"]["stage"]="interrupted" if stop.exists() else "rejected"
                publish()


def _prune_population(models,state,output,publish,stop,seed,observer_factory=None):
    rng=random.Random(seed)
    count=len(models)
    players=state["players"]
    rewards=RewardConfig.from_dict(state['reward_config']) if 'reward_config' in state else DEFAULT_REWARDS
    state["phase"]="pruning"
    state["pruning"]=dict(done=0,total=count,stage="search",tested=0,games=0,attempt=0)
    progress=state["pruning"]
    # Keep rollback files, not a second full population in RAM.
    for i,model in enumerate(models):
        agent=state["agents"][i]
        agent.update(prune_original_parameters=parameters(model),prune_status="pending",
                     prune_reductions=0)
        atomic_save(model,output/f"pre_prune_{agent['name']}.zip")
    publish()
    for i in range(count):
        if stop.exists():
            return False
        agent=state["agents"][i]
        name=agent["name"]
        state["active_agent"]=name
        agent["prune_status"]="search"
        original=models[i]
        groups=groups_for(count,i,players)
        progress.update(stage="search",attempt=0,tested=0,games=0)
        publish()
        while not stop.exists():
            proposals=list(targets(models[i]))
            if not proposals:
                break
            progress.update(stage="calibration",tested=0,games=0)
            publish()
            samples=calibration(models,i,groups,rng,stop)
            if samples is None:
                return False
            importance,diagnostics=activation_importance(models[i],samples)
            agent["prune_calibration"]=diagnostics
            del samples
            accepted=False
            for channels,features in proposals:
                if stop.exists():
                    return False
                progress.update(stage="screen",attempt=progress["attempt"]+1,tested=0,games=0)
                publish()
                candidate=resize(models[i],channels,features,"prune",rng.randrange(2**31),importance=importance)
                try:
                    passed=screen(models,candidate,i,groups,rng,stop)
                    if not passed and not stop.exists():
                        progress["stage"]="fine_tune"
                        publish()
                        fine_tune(candidate,models,i,players,rng.randrange(2**31),stop,rewards)
                        passed=screen(models,candidate,i,groups,rng,stop)
                    if stop.exists():
                        return False
                    report=dict(accepted=False,reason="screen",tested=0)
                    old,new=parameters(models[i]),parameters(candidate)
                    if passed and (new>=old or not faster(models[i],candidate)):
                        passed=False
                        report["reason"]="latency"
                    if passed:
                        progress.update(stage="audit",tested=0,games=AUDIT_GAMES)
                        publish()
                        def on_progress(done,total):
                            progress.update(tested=done,games=total)
                            publish()
                        report=audit(models,original,candidate,i,groups,rng,stop,on_progress)
                        if report is None:
                            return False
                    with (output/name/"pruning.csv").open("a",newline="",encoding="utf-8") as stream:
                        writer=csv.writer(stream)
                        if stream.tell()==0:
                            writer.writerow(["attempt","old","new","channels","features","tested","lower_bound","accepted","reason","candidate_integral_rate","reference_checks"])
                        writer.writerow([progress["attempt"],old,new,str(channels),features,report["tested"],
                                         report.get("lower_bound",""),report["accepted"],report.get("reason","audit" if report.get("faster",True) else "latency"),
                                         report.get("candidate_integral_rate",""),report.get("reference_checks","")])
                    if report["accepted"]:
                        if hasattr(models[i],"_logger"):
                            candidate.set_logger(models[i].logger)
                        models[i]=candidate
                        agent.update(channels=channels,features=features,parameters=new,
                                     steps=candidate.num_timesteps,
                                     prune_reductions=agent["prune_reductions"]+1)
                        print(f"[Pruning] {name}: {old} -> {new} parameters",flush=True)
                        accepted=True
                        publish()
                        break
                finally:
                    detach(candidate)
                print(f"[Pruning] {name}: rejected {channels}/{features}",flush=True)
            if not accepted:
                break
        if stop.exists():
            return False
        agent["prune_status"]="finished" if agent["prune_reductions"] else "unchanged"
        progress["done"]=i+1
        publish()
        del original
    # The completed reduced cohort must still pass the original population gate.
    state["active_agent"]=None
    progress.update(stage="population_check",tested=0,games=2*state["rounds"])
    publish()
    gate_games=[(arena,group,rng.randrange(2**63))
                for pair in schedule(players,rng.randrange(2**63))
                for arena,group in enumerate(pair)]
    def gate():
        progress["tested"]=0
        for arena,group,game_seed in gate_games:
            if stop.exists():
                return False
            observer=observer_factory(arena,group) if observer_factory else None
            if not integral(models,group,game_seed,observer,rewards):
                return False
            progress["tested"]+=1
            publish()
        return True
    passed=gate()
    if passed and any(a["prune_reductions"] for a in state["agents"]):
        # Independent cohort audit against the actual original population.
        # Load original policies only for a failing group, never keep a
        # duplicate full population resident for successful games.
        progress.update(stage="population_audit",tested=0,games=AUDIT_GAMES)
        publish()
        def original_integral(group,game_seed):
            originals=list(models)
            loaded=[]
            try:
                for i in group:
                    if state["agents"][i]["prune_reductions"]:
                        m=PPO.load(output/f"pre_prune_{state['agents'][i]['name']}.zip",device="cpu")
                        loaded.append(m)
                        originals[i]=m
                return integral(originals,group,game_seed)
            finally:
                for m in loaded:
                    detach(m)
        def on_progress(done,total):
            progress.update(tested=done,games=total)
            publish()
        report=loss_audit(lambda group,game_seed:integral(models,group,game_seed),
                          original_integral,list(combinations(range(count),players)),rng,stop,on_progress)
        if report is None:
            return False
        progress["population_audit"]=report
        passed=report["accepted"]
    if passed:
        if stop.exists():
            return False
        for i,agent in enumerate(state["agents"]):
            if agent["prune_reductions"]:
                atomic_save(models[i],output/f"model_{agent['name']}.zip")
                agent["saved_steps"]=models[i].num_timesteps
        progress["stage"]="complete"
        publish()
        return True
    if stop.exists():
        return False
    print("[Pruning] Population gate failed; restoring pre-prune cohort",flush=True)
    progress["stage"]="rollback"
    for i,agent in enumerate(state["agents"]):
        if agent["prune_reductions"]:
            restore_member(models,state,output,i)
    publish()
    if gate():
        progress["stage"]="restored"
        publish()
        return True
    return False
