"""Controlled 1x1 comparison, separate from population convergence.

Each learner owns its environment and automatic opponent services.
Rotate equal transition budgets without resetting games or optimizers.
"""
import argparse
from collections import deque
from contextlib import ExitStack
from pathlib import Path
import random
from time import monotonic

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from .checkpoint import atomic_save
from .double_dqn import DoubleDQN
from .dqn_variants import PrioritizedReplay, DuelingPolicy
from .experiment_evaluation import evaluate_policy
from .env import SnakeEnv
from .highlights import Highlights, MatchHighlights
from .match_train import match_batches
from .network import SnakeCNN, policy_kwargs, parameters
from .model_integrity import verify_model
from .opponent_manager import OpponentManager, StartupCancelled
from .opponents import load_opponents, opponent_name, parse_external
from .rewards import DEFAULT_REWARDS, RewardConfig, DEATH_KEYS
from .reward_stats import mean_rewards
from .rotation import Rotation, validate_distinct_refs
from .telemetry import Telemetry, write_json, append_rows

METHODS = ("PPO", "PPO vf=0.1", "PPO SB3", "Double DQN")
DDQN_METHODS = ("Double DQN", "DDQN + PER", "Dueling DDQN", "DDQN N-step")
VARIANTS = ("baseline", "per", "dueling", "n_step")
MAX_STEPS = 1048576
BATCH = 32
SLICE = 256
DEFAULT_STEPS = 65536


def validate_experiment_refs(refs):
    if len(refs)<2 or len(set(map(str,refs)))!=len(refs):
        raise ValueError("Select at least two distinct training opponents")
    for ref in refs:
        external=parse_external(ref)
        if external and external[1]!="auto":
            raise ValueError("Experiment requires automatic opponents or frozen checkpoints (isolated games)")
    validate_distinct_refs(refs)


def create_experiment_model(index, env, channels, features, seed, horizon, suite="legacy"):
    variant = VARIANTS[index] if suite=="ddqn" else "baseline"
    if index==3 or suite=="ddqn":
        options = {}
        if variant=="per":
            options["replay_buffer_class"] = PrioritizedReplay
        elif variant=="n_step":
            options["n_steps"] = 3
        policy = DuelingPolicy if variant=="dueling" else "CnnPolicy"
        model=DoubleDQN(policy,env,device="cpu",seed=seed,
                        learning_rate=3e-4,gamma=.995,buffer_size=8192,
                        learning_starts=512,batch_size=32,train_freq=4,gradient_steps=1,
                        target_update_interval=512,exploration_fraction=.5,
                        exploration_initial_eps=1.,exploration_final_eps=.05,
                        policy_kwargs=dict(features_extractor_class=SnakeCNN,
                            features_extractor_kwargs=dict(channels=tuple(channels),features_dim=features),
                            normalize_images=False,net_arch=[]),**options)
        model.experiment_variant=variant
        model.experiment_horizon=horizon
    else:
        model=PPO("CnnPolicy",env,device="cpu",seed=seed,n_steps=BATCH,batch_size=BATCH,
                  gamma=.995,gae_lambda=.95,learning_rate=3e-4,ent_coef=.01,
                  target_kl=.02,vf_coef=.1 if index==1 else .5,
                  policy_kwargs=policy_kwargs(channels,features))
    model.experiment_algorithm="double_dqn" if isinstance(model,DoubleDQN) else "ppo"
    return model


class ExperimentTelemetry(Telemetry):
    def __init__(self,directory,state,agent,names,highlights,publish):
        super().__init__(directory,None,opponent_names=names,record_replay=False)
        self.state,self.agent,self.highlights,self.publish_population=state,agent,highlights,publish
        self.match_log_label="Experiment"
        self.match_log_model=agent["name"]
        self.started_once=False
        self.recorder=None
        self.components=deque(maxlen=100)
        self.action_deaths=deque(maxlen=100)

    def _on_training_start(self):
        if not self.started_once:
            self.started_once=True
            super()._on_training_start()

    def _on_step(self):
        info=self.locals["infos"][0]
        previous=self.board
        if "episode" in info:
            self.components.append((info["reward_bonus"],info["reward_loss"]))
            if isinstance(self.model,DoubleDQN):
                self.action_deaths.append((bool(getattr(self.model,"last_exploratory",False)),tuple(info["death_causes"])))
        result=super()._on_step()
        if self.recorder is None:
            names=[self.agent["name"],*[self.opponent_names[i] for i in info["lineup"]]]
            self.recorder=MatchHighlights(self.highlights,"experiment",names,[(0,self.agent["name"])])
            self.recorder.feed(previous)
        self.recorder.feed(info.get("terminal_board",self.board))
        if "terminal_board" in info:
            self.recorder.finish()
            self.recorder=None
        return result

    def publish(self,status="training",force=False):
        data=super().publish(status,force)
        if data is None:
            return
        self.agent.update(matches=self.episodes,steps=self.completed_steps,
                          collected_steps=self.model.num_timesteps,
                          qualifying_win_rate=data["win_rate"],wins=self.wins,deaths=self.deaths,draws=self.draws,
                          mean_survived_turns=data["mean_survived_turns"],mean_fruits=data["mean_fruits"],
                          reward_trend=mean_rewards(self.components),trend_matches=len(self.components),
                          recent_death_causes={k:data[f"recent_{k}_deaths"] for k in DEATH_KEYS},
                          optimizer_updates=int(self.model._n_updates))
        if isinstance(self.model,DoubleDQN):
            self.agent.update(exploration_rate=self.model.exploration_rate,
                              replay_size=self.model.replay_buffer.size(),
                              warmup=self.model.num_timesteps<=self.model.learning_starts,
                              td_loss=data.get("td_loss"),
                              exploratory_deaths=sum(e and bool(c) for e,c in self.action_deaths),
                              greedy_deaths=sum(not e and bool(c) for e,c in self.action_deaths),
                              exploratory_reverse=sum(e and "reverse" in c for e,c in self.action_deaths),
                              greedy_reverse=sum(not e and "reverse" in c for e,c in self.action_deaths))
        self.publish_population()


def rng_state():
    return random.getstate(),np.random.get_state(),torch.random.get_rng_state()


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.random.set_rng_state(state[2])


def run(args, pool_factory=None):
    validate_experiment_refs(args.opponent)
    suite=getattr(args,'suite','legacy')
    if suite not in ('legacy','ddqn'):
        raise ValueError('Unknown experiment suite')
    interval=getattr(args,'eval_interval',4096)
    games=getattr(args,'eval_games',120)
    if suite=='ddqn' and (interval<SLICE or interval%SLICE or games<1):
        raise ValueError('Evaluation interval must be a positive multiple of the rotation; games must be positive')
    if args.steps>MAX_STEPS or args.steps<SLICE or args.steps%SLICE or not args.channels or min(args.channels)<1 or args.features<1:
        raise ValueError("Steps must be a positive multiple of 256; architecture must be positive")
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    if (output/"population.json").exists() or any(output.glob("model_*.zip")):
        raise FileExistsError("Choose a fresh experiment directory")
    rewards=RewardConfig.load(args.reward_config) if args.reward_config else DEFAULT_REWARDS
    rewards.save(output/"rewards.json")
    torch.set_num_threads(2)
    started=monotonic()
    stop=output/"stop.request"
    agents=[dict(name=chr(65+i),method=method,status="pending",matches=0,self_matches=0,
                 steps=0,covered=0,trend_matches=0,parameters=0,saved_steps=0,curve=[])
            for i,method in enumerate(DDQN_METHODS if suite=='ddqn' else METHODS)]
    state=dict(experiment=True,suite=suite,evaluation_interval=interval if suite=="ddqn" else None,evaluation_games=games if suite=="ddqn" else None,phase="preparation",players=2,agents=agents,
               seed=args.seed,budget=args.steps,cycle=0,initialized=0,opponent_count=len(args.opponent),
               active_agent=None,setup=dict(done=0,total=(5 if suite=="ddqn" else 4)*len(args.opponent),ready=0,count=(5 if suite=="ddqn" else 4)*len(args.opponent)),
               reward_config=rewards.to_dict(),training=list(args.opponent),reason=None)
    highlights=Highlights(output,list("ABCD"))
    def publish():
        state["elapsed_seconds"]=monotonic()-started
        write_json(output/"population.json",state)
    publish()
    models=[]; monitors=[]; sessions={}; random_states=[]
    reason="manual_stop"
    try:
        with ExitStack() as stack:
            for i,agent in enumerate(agents):
                if stop.exists():
                    raise StartupCancelled("Experiment setup cancelled")
                if pool_factory is not None:
                    pool=pool_factory(i)
                    state["setup"]["done"]+=len(args.opponent)
                    state["setup"]["ready"]+=len(args.opponent)
                else:
                    manager=stack.enter_context(OpponentManager(output,2))
                    pool=[]
                    for ref in args.opponent:
                        state["setup"]["current"]=f"{agent['name']} / {opponent_name(ref)}"
                        publish()
                        pool.extend(load_opponents(manager.resolve([ref])))
                        state["setup"]["done"]+=1
                        state["setup"]["ready"]+=1
                        publish()
                env=make_vec_env(lambda pool=pool:SnakeEnv(players=2,track_board=True,opponent_pool=pool,
                                 rotation=Rotation(len(pool),1),reward_config=rewards),n_envs=1,seed=args.seed)
                stack.callback(env.close)
                model=create_experiment_model(i,env,args.channels,args.features,args.seed,args.steps, suite) if suite=="ddqn" else create_experiment_model(i,env,args.channels,args.features,args.seed,args.steps)
                models.append(model)
                agent["parameters"]=parameters(model)
                directory=output/agent["name"]
                directory.mkdir()
                monitor=ExperimentTelemetry(directory,state,agent,[opponent_name(p) for p in args.opponent],
                                            highlights,publish)
                monitors.append(monitor)
                if suite=='legacy' and i<2:
                    session=match_batches(model,monitor,None,directory,capacity=BATCH,yield_updates=True,checkpoint_interval=None)
                    stack.callback(session.close)
                    sessions[i]=session
                random_states.append(rng_state())
                atomic_save(model,output/f"model_{agent['name']}.zip",verify=verify_model)
                agent["verified_steps"]=model.num_timesteps
                state["initialized"]+=1
                publish()
            eval_pool=None
            if suite=="ddqn":
                if pool_factory is not None:
                    eval_pool=pool_factory(4)
                    state["setup"]["done"]+=len(args.opponent)
                    state["setup"]["ready"]+=len(args.opponent)
                else:
                    manager=stack.enter_context(OpponentManager(output,2))
                    eval_pool=[]
                    for ref in args.opponent:
                        if stop.exists():
                            raise StartupCancelled("Evaluation setup cancelled")
                        state["setup"]["current"]=f"Evaluation / {opponent_name(ref)}"
                        publish()
                        eval_pool.extend(load_opponents(manager.resolve([ref])))
                        state["setup"]["done"]+=1
                        state["setup"]["ready"]+=1
                def evaluation():
                    for model,agent in zip(models,agents):
                        agent["status"]="evaluating"
                        state["active_agent"]=agent["name"]
                        publish()
                        state["evaluation_progress"]=dict(model=agent["name"],done=0,total=games,steps=model.num_timesteps)
                        publish()
                        def evaluation_progress(done,total):
                            state["evaluation_progress"]["done"]=done
                            if done%10==0 or done==total:
                                publish()
                        metrics, rows=evaluate_policy(model,eval_pool,rewards,args.seed,games,on_progress=evaluation_progress)
                        point=dict(steps=model.num_timesteps,**metrics)
                        agent["evaluation"]=point
                        agent["evaluation_curve"]=(agent.get("evaluation_curve",[])+[point])[-257:]
                        append_rows(output/"evaluation.csv",[dict(model=agent["name"],method=agent["method"],**point)])
                        append_rows(output/"evaluation_matches.csv",[dict(model=agent["name"],method=agent["method"],steps=model.num_timesteps,**row) for row in rows])
                        agent["status"]="queued"
                        print(f"[Evaluation] {agent['name']} | steps {model.num_timesteps} | survival {metrics['survival']:.2f} | win {metrics['win_rate']:.2%}",flush=True)
                    state["active_agent"]=None
                    state.pop("evaluation_progress",None)
                    publish()
            state["phase"]="experiment"
            publish()
            if suite=="ddqn" and not stop.exists():
                evaluation()
            while min(m.num_timesteps for m in models)<args.steps and not stop.exists():
                state["cycle"]+=1
                for i,(model,monitor,agent) in enumerate(zip(models,monitors,agents)):
                    # Finish the whole rotation after a manual stop, keeping
                    # the transition budgets identical for all four members.
                    if model.num_timesteps>=args.steps:
                        continue
                    state["active_agent"]=agent["name"]
                    agent["status"]="training"
                    publish()
                    restore_rng(random_states[i])
                    before=model.num_timesteps
                    if suite=='legacy' and i<2:
                        for _ in range(SLICE//BATCH):
                            next(sessions[i])
                    else:
                        model.learn(total_timesteps=SLICE,reset_num_timesteps=False,callback=monitor)
                    random_states[i]=rng_state()
                    if model.num_timesteps-before!=SLICE:
                        raise RuntimeError("Unequal experiment transition budget")
                    monitor.completed_steps=model.num_timesteps
                    monitor.publish(force=True)
                    point=dict(steps=model.num_timesteps,matches=agent["matches"],win_rate=agent["qualifying_win_rate"],
                               survival=agent["mean_survived_turns"],fruits=agent["mean_fruits"],
                               reward=agent["reward_trend"]["net"],updates=agent["optimizer_updates"],
                               exploration_rate=agent.get("exploration_rate"),replay_size=agent.get("replay_size"),
                               td_loss=agent.get("td_loss"),
                               exploratory_deaths=agent.get("exploratory_deaths"),greedy_deaths=agent.get("greedy_deaths"),
                               exploratory_reverse=agent.get("exploratory_reverse"),greedy_reverse=agent.get("greedy_reverse"),
                               **{f"deaths_{k}":v for k,v in agent["recent_death_causes"].items()})
                    agent["curve"]=(agent["curve"]+[point])[-120:]
                    append_rows(output/"comparison.csv",[dict(model=agent["name"],method=agent["method"],**point)])
                    agent["status"]="queued"
                    if model.num_timesteps-agent["saved_steps"]>=8192:
                        atomic_save(model,output/f"model_{agent['name']}.zip",verify=verify_model)
                        agent["verified_steps"]=model.num_timesteps
                        agent["saved_steps"]=model.num_timesteps
                    print(f"[Experiment] {agent['name']} {agent['method']} | steps {model.num_timesteps}/{args.steps} | survival {point['survival']} | wins {point['win_rate']} | reward {point['reward']:+.3f}",flush=True)
                    state["active_agent"]=None
                    highlights.publish()
                    publish()
                if suite=="ddqn" and (models[0].num_timesteps%interval==0 or models[0].num_timesteps==args.steps):
                    evaluation()
            if all(m.num_timesteps==args.steps for m in models):
                reason="budget_completed"
            # Save weights and optimizer for every member at the last completed slice.
            for model,agent in zip(models,agents):
                atomic_save(model,output/f"model_{agent['name']}.zip",verify=verify_model)
                agent["verified_steps"]=model.num_timesteps
                agent["saved_steps"]=model.num_timesteps
                agent["status"]="completed" if model.num_timesteps>=args.steps else "manual_stop"
    except StartupCancelled:
        pass
    except Exception as exc:
        state.update(phase="stopped",reason="error",active_agent=None,error=str(exc))
        highlights.publish(force=True)
        publish()
        raise
    highlights.publish(force=True)
    state.update(phase="completed" if reason=="budget_completed" else "stopped",reason=reason,active_agent=None)
    publish()
    return state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--opponent",action="append",default=[])
    parser.add_argument("--reward-config",type=Path)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--steps",type=int,default=DEFAULT_STEPS)
    parser.add_argument("--suite",choices=("ddqn","legacy"),default="ddqn")
    parser.add_argument("--eval-interval",type=int,default=4096)
    parser.add_argument("--eval-games",type=int,default=120)
    parser.add_argument("--channels",type=int,nargs="+",default=[16,16])
    parser.add_argument("--features",type=int,default=32)
    args=parser.parse_args()
    run(args)


if __name__=="__main__":
    main()
