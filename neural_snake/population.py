"""Local population qualification, self-play and frozen verification."""
import argparse
import csv
from math import gcd
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import torch
from stable_baselines3.common.env_util import make_vec_env

from .checkpoint import atomic_save
from .env import SnakeEnv
from .match_train import match_batches, validate
from .network import create_model, ppo_metrics
from .opponents import load_opponents, opponent_name, parse_external
from .opponent_manager import OpponentManager, StartupCancelled
from .rotation import Rotation, MatchGoal, validate_pools, validation_lineups
from .self_play import play_match, update_round, RoundBatch
from .telemetry import Telemetry, snapshot, write_json
from .tournament import schedule
from .highlights import Highlights, MatchHighlights
from .adaptive import RewardTrend, maybe_expand, parameter_count
from .pruning import prune_population
from .rewards import DEFAULT_REWARDS, RewardConfig
from .batch_schedule import BatchSchedule, SIZES


def agent_name(i):
    return chr(ord("A")+i)


def run(args):
    with OpponentManager(args.output,args.players) as services, ExitStack() as environments:
        try:
            return run_population(args,services,environments)
        except StartupCancelled:
            print("Opponent startup cancelled",flush=True)
            state_path=args.output/"population.json"
            if state_path.exists():
                import json
                state=json.loads(state_path.read_text(encoding="utf-8"))
                state.update(phase="stopped",reason="manual_stop",active_agent=None)
                write_json(state_path,state)


def release_qualification(model):
    """Remove a finished member's training-only references before self-play."""
    env = model.get_env()
    try:
        if env is not None:
            env.close()
    finally:
        model.env = None
        model.rollout_buffer = None
        model._last_obs = None
        model._last_episode_starts = None


def run_population(args,services,environments):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if (output/"population.json").exists() or any(output.glob("model_*.zip")):
        raise FileExistsError("Choose a fresh population directory")
    reward_path=getattr(args,'reward_config',None)
    rewards=RewardConfig.load(reward_path) if reward_path else DEFAULT_REWARDS
    rewards.save(output/'rewards.json')
    print(f'[Rewards] {rewards.to_dict()}',flush=True)
    fixed_batch=getattr(args,'qualification_batch','adaptive')
    fixed_batch=None if fixed_batch=='adaptive' else int(fixed_batch)
    count = args.players*2
    validate_pools(args.opponent,args.validation,args.players-1)
    torch.set_num_threads(2)
    stop = output/"stop.request"
    started = monotonic()
    models = []
    highlights = Highlights(output,[agent_name(i) for i in range(count)])
    state = dict(phase="preparation", players=args.players, seed=args.seed, reward_config=rewards.to_dict(), qualification_batch=fixed_batch or 'adaptive',
                 agents=[dict(name=agent_name(i),status="pending",matches=0,covered=0,
                              wins=0,draws=0,deaths=0,full_draws=0,self_matches=0,reward=0.0,steps=0,saved_steps=0,
                              channels=list(args.channels),features=args.features,parameters=parameter_count(args.channels,args.features),
                              expansions=0,reward_trend={},trend_matches=0,rollout_target=fixed_batch or SIZES[0])
                         for i in range(count)], opponent_count=len(args.opponent),
                 cycle=0,round=0,completed_rounds=0,cycle_integrals=0,rounds=len(schedule(args.players)), arenas=[None,None],
                 setup=None,initialized=0,validation_progress={},
                 active_agent=None, verification=None, reason=None, training=list(args.opponent),
                 validation=list(args.validation))
    def publish():
        state["elapsed_seconds"] = monotonic()-started
        write_json(output/"population.json",state)
    last_save=monotonic()
    def save_models(force=True):
        nonlocal last_save
        now=monotonic()
        if not force and now-last_save<60 and not any(m.num_timesteps-state["agents"][i]["saved_steps"]>=8192 for i,m in enumerate(models)):
            return
        for i,m in enumerate(models):
            atomic_save(m,output/f"model_{agent_name(i)}.zip")
            state["agents"][i]["saved_steps"]=m.num_timesteps
        last_save=now
    def finish(reason):
        highlights.publish(force=True)
        state["active_agent"] = None
        state["reason"] = reason
        state["phase"] = "completed" if reason=="full_board_verified" else "stopped"
        publish()
    def prepare(refs,phase):
        # Count completed milestones, not estimated build time.
        def stages(ref):
            external=parse_external(ref)
            if external and external[1]=="auto":
                return ("source","build","launch","api","preflight")
            return ("preflight",) if external else ("load",)
        plans=[stages(ref) for ref in refs]
        state["phase"]=phase
        setup=dict(done=0,total=sum(map(len,plans)),ready=0,count=len(refs),current=None,stage=None)
        state["setup"]=setup
        publish()
        pool=[]
        base=0
        try:
            for ref,plan in zip(refs,plans):
                services.check_stop()
                name=opponent_name(ref)
                def stage(step):
                    setup.update(current=name,stage=step,done=base+plan.index(step))
                    publish()
                    print(f"[Setup] {name}: {step} ({setup['done']}/{setup['total']} milestones)",flush=True)
                services.on_stage=stage
                if plan[0]!="source":
                    stage(plan[0])
                resolved=services.resolve([ref])
                pool.extend(load_opponents(resolved))
                base+=len(plan)
                setup.update(done=base,ready=setup["ready"]+1,stage="ready",current=name)
                publish()
                print(f"[Setup] {name} ready ({setup['ready']}/{setup['count']})",flush=True)
        finally:
            services.on_stage=None
        return pool

    training=prepare(args.opponent,"preparation")
    state["phase"]="initialization"
    publish()
    print(f"[Population] Initializing {count} independent models",flush=True)
    # Independent initialization; qualification uses a single active game at a time.
    for i in range(count):
        env = make_vec_env(lambda: SnakeEnv(players=args.players, opponent_pool=training,
                           rotation=Rotation(len(training),args.players-1),track_board=True,reward_config=rewards),
                           n_envs=1,seed=args.seed+i)
        try:
            model = create_model(env,args.channels,args.features,args.seed+i)
        except BaseException:
            if env is not None:
                env.close()
            raise
        models.append(model)
        environments.callback(release_qualification,model)
        # Only count a model after its initial checkpoint is saved.
        atomic_save(model,output/f"model_{agent_name(i)}.zip")
        state["agents"][i]["saved_steps"]=model.num_timesteps
        state["initialized"]=i+1
        publish()
        print(f"[Population] Model {agent_name(i)} initialized and saved ({i+1}/{count})",flush=True)
    del env
    state["phase"]="qualification"
    publish()
    # Persistent per-model sessions: never call _setup_learn again on a
    # rotation. All unqualified learners get a turn in each pass.
    sessions={}
    with ExitStack() as batches:
        for i,model in enumerate(models):
            directory=output/agent_name(i)
            directory.mkdir()
            goal=MatchGoal(len(training),args.matches or None)
            agent=state["agents"][i]
            monitor=PopulationTelemetry(directory,goal,state,agent,publish,stop,
                                        [opponent_name(p) for p in args.opponent],highlights,fixed_batch=fixed_batch)
            session=match_batches(model,monitor,goal,directory,interleave=True,capacity=lambda m=monitor:m.batch_schedule.target)
            batches.callback(session.close)
            sessions[i]=session
        del monitor,session
        while sessions and not stop.exists():
            for i in list(sessions):
                if stop.exists():
                    break
                model=models[i]
                agent=state["agents"][i]
                state["active_agent"]=agent_name(i)
                agent["status"]="training"
                publish()
                print(f"[Qualification] Training model {agent_name(i)}",flush=True)
                try:
                    next(sessions[i])
                except StopIteration as end:
                    reason=end.value
                    sessions.pop(i)
                    release_qualification(model)
                    atomic_save(model,output/f"model_{agent_name(i)}.zip")
                    agent["saved_steps"]=model.num_timesteps
                    agent["status"]="qualified" if reason=="all_opponents_beaten" else reason
                    print(f"[Qualification] {agent_name(i)}: {agent['status']} after {agent['matches']} matches",flush=True)
                else:
                    agent["status"]="queued"
                highlights.publish()
                state["active_agent"]=None
                publish()
            if stop.exists():
                break
        if stop.exists():
            # Every paused member has completed its last PPO update.
            # Close callbacks before environments, then persist all members.
            batches.close()
            for i in sessions:
                release_qualification(models[i])
                state["agents"][i]["status"]="manual_stop"
            save_models()
            finish("manual_stop")
            return
    if not all(a["status"]=="qualified" for a in state["agents"]):
        finish("qualification_incomplete")
        return

    # Qualification environments are already released; also drop ExitStack
    # callbacks retaining the original model objects before structural pruning.
    environments.close()
    del model
    training.clear()
    services.close()
    state["active_agent"] = None
    state["phase"] = "self_play"
    print("[Self-Play] All models qualified; starting population learning",flush=True)
    state["arenas"] = [None,None]
    publish()
    history = output/"self_play.csv"
    match_history = output/"self_play_matches.csv"
    frame_stamp = [float("-inf"),float("-inf")]
    def match_observer(arena,group):
        names=[agent_name(i) for i in group]
        recorder=MatchHighlights(highlights,state["phase"],names,enumerate(names))
        def frame(game):
            board=snapshot(game)
            recorder.feed(board)
            now=monotonic()
            if now-frame_stamp[arena]>=0.5 or game.finished:
                state["arenas"][arena]=dict(group=names,board=board,occupancy=game.occupancy)
                frame_stamp[arena]=now
                publish()
        return frame
    def log_round(results):
        with history.open("a",newline="",encoding="utf-8") as stream:
            writer=csv.writer(stream)
            if stream.tell()==0:
                writer.writerow(["cycle","round","arena","group","winner","turns","occupancy","full_board_draw"])
            for a,r in enumerate(results):
                writer.writerow([state["cycle"],state["round"],a+1,
                                 "".join(agent_name(i) for i in r["group"]),
                                 agent_name(r["winner"]) if r["winner"] is not None else "",
                                 r["turns"],r["occupancy"],r["full_board_draw"]])
        with match_history.open("a",newline="",encoding="utf-8") as stream:
            writer=csv.writer(stream)
            if stream.tell()==0:
                writer.writerow(["cycle","round","arena","model","opponents","outcome","turns_played","survived_turns","fruits_eaten","death_causes","victory_kind","bonus","loss","reward"])
            for arena,r in enumerate(results,1):
                for i in r["group"]:
                    name=agent_name(i)
                    others=" / ".join(agent_name(j) for j in r["group"] if j!=i)
                    outcome="WIN" if r["winner"]==i else "DEATH" if i not in r["survivors"] else "DRAW"
                    played=r["turns_played"][str(i)]
                    survived=r["survived_turns"][str(i)]
                    fruits=r["fruits_eaten"][str(i)]
                    reward=r["rewards"][str(i)]
                    causes=r["death_causes"][str(i)]
                    writer.writerow([state["cycle"],state["round"],arena,name,others,outcome,played,survived,fruits,";".join(causes),r["victory_kind"][str(i)],r["reward_bonus"][str(i)],r["reward_loss"][str(i)],reward])
                    print(f"[Self-Play] {name} | cycle {state['cycle']} round {state['round']} | {outcome} | "
                          f"survived {survived}/{played} turns | fruits {fruits} | reward {reward:+.2f} | cause {'+'.join(causes) or '-'} | vs {others}",flush=True)
    # Seeds are independent from the qualification and held-out validation ranges.
    seed = args.seed+2**32
    trends=[RewardTrend(period=state["rounds"]) for _ in models]
    for trend,model in zip(trends,models):
        trend.reset(model.num_timesteps)
    last_round_log=float("-inf")
    batch=RoundBatch(count)
    def flush_batch():
        if not batch.rounds:
            return
        buffers=batch.drain()
        try:
            update_round(models,buffers)
            for i,b in buffers.items():
                if hasattr(b,"observations"):
                    trends[i].remember(b.observations)
        finally:
            buffers.clear()
        for i,m in enumerate(models):
            a=state["agents"][i]
            a["steps"]=m.num_timesteps
            a["ppo"]=ppo_metrics(m)
        state["pending_steps"]=0
    while not stop.exists():
        state["cycle"] += 1
        state["phase"] = "self_play"
        state["verification"] = None
        state["completed_rounds"]=0
        state["cycle_integrals"]=0
        for agent in state["agents"]:
            agent["cycle_integrals"]=0
        cycle_full = True
        for r,pair in enumerate(schedule(args.players, None if args.players==2 else seed),1):
            if stop.exists():
                break
            state["round"] = r
            state["arenas"] = [None,None]
            results,buffers = [],{}
            for arena,group in enumerate(pair):
                result, trajectories=play_match(models,group,seed,learn=True,reward_config=rewards,
                    on_frame=match_observer(arena,group))
                seed+=1
                results.append(result)
                buffers.update(trajectories)
            batch.add(buffers)
            buffers.clear()
            trajectories.clear()
            state["pending_steps"]=sum(batch.sizes)
            if batch.ready:
                flush_batch()
            for result in results:
                cycle_full &= result["full_board_draw"]
                state["cycle_integrals"]+=int(result["full_board_draw"])
                for i in result["group"]:
                    a=state["agents"][i]
                    a["self_matches"]+=1
                    a["wins"]+=int(result["winner"]==i)
                    a["deaths"]+=int(i not in result["survivors"])
                    a["draws"]+=int(result["winner"] is None and i in result["survivors"])
                    a["steps"]=models[i].num_timesteps
                    a["full_draws"]+=int(result["full_board_draw"])
                    a["cycle_integrals"]+=int(result["full_board_draw"])
                    a["reward"]+=result["rewards"][str(i)]
                    trends[i].record(result["rewards"][str(i)],i not in result["survivors"],
                                     bonus=result["reward_bonus"][str(i)],loss=result["reward_loss"][str(i)])
                    a.update(reward_trend=trends[i].summary(),trend_matches=min(len(trends[i].samples),trends[i].window))
            # Growth is allowed at a completed PPO batch boundary; waiting
            # for a coincident cycle boundary could starve adaptation.
            if not cycle_full and not batch.rounds and not stop.exists():
                for i,model in enumerate(models):
                    maybe_expand(model,trends[i],state["agents"][i],output/agent_name(i),
                                 "self_play",(args.seed+model.num_timesteps+i)%2**31)
            log_round(results)
            state["completed_rounds"]=r
            publish()
            now=monotonic()
            if now-last_round_log>=2:
                print(f"[Self-Play] Cycle {state['cycle']} | round {r}/{state['rounds']} | integral draws {state['cycle_integrals']}/{2*state['rounds']}",flush=True)
                last_round_log=now
        if cycle_full or stop.exists():
            flush_batch()
        save_models(force=cycle_full or stop.exists())
        highlights.publish(force=True)
        publish()
        if stop.exists():
            break
        if not cycle_full:
            continue
        # Only a fresh, fully frozen cycle can certify the stop condition.
        state["phase"]="verification"
        print("[Verification] Starting fresh frozen cycle",flush=True)
        state["verification"]=dict(passed=0,total=2*state["rounds"],complete=False)
        verified=True
        for r,pair in enumerate(schedule(args.players,seed),1):
            state["round"]=r
            state["arenas"]=[None,None]
            for arena,group in enumerate(pair):
                if stop.exists():
                    verified=False
                    break
                result,_=play_match(models,group,seed,learn=False,reward_config=rewards,
                     on_frame=match_observer(arena,group))
                seed+=1
                if result["full_board_draw"]:
                    state["verification"]["passed"]+=1
                else:
                    verified=False
                publish()
            if not verified:
                break
        state["verification"]["complete"]=verified
        highlights.publish(force=True)
        publish()
        if not verified:
            print("[Verification] Failed; resuming learning",flush=True)
            continue
        state["arenas"]=[None,None]
        if not prune_population(models,state,output,publish,stop,args.seed+2**48+state["cycle"],match_observer):
            if stop.exists():
                break
            for trend,model in zip(trends,models):
                trend.reset(model.num_timesteps)
            continue
        heldout=prepare(args.validation,"validation_setup")
        state["phase"]="validation"
        total_matches=sum(1 for _ in validation_lineups(len(heldout),args.players-1,args.validation_rounds))
        state["validation_progress"]={agent_name(i):dict(done=0,total=total_matches) for i in range(count)}
        publish()
        reports={}
        for i,model in enumerate(models):
            if stop.exists():
                break
            state["active_agent"]=agent_name(i)
            publish()
            directory=output/agent_name(i)
            # validate() observes the same session-level stop request.
            name=agent_name(i)
            def validation_observer(lineup):
                group=[name,*[opponent_name(args.validation[j]) for j in lineup]]
                recorder=MatchHighlights(highlights,"validation",group,[(0,name)])
                return lambda game:recorder.feed(snapshot(game))
            def validation_progress(done,total):
                state["validation_progress"][name]=dict(done=done,total=total)
                publish()
                print(f"[Validation] Model {name}: {done}/{total} matches",flush=True)
            report=validate(model,heldout,args.validation,args.players,args.validation_rounds,
                            args.seed+2**31,directory,stop_path=stop,observer_factory=validation_observer,
                            on_progress=validation_progress,reward_config=rewards)
            highlights.publish(force=True)
            reports[agent_name(i)]=report
            write_json(output/"validation.json",reports)
        if stop.exists():
            break
        if len(reports)!=count or not all(r["complete"] for r in reports.values()):
            finish("validation_incomplete")
            return
        finish("full_board_verified")
        return
    flush_batch()
    save_models()
    finish("manual_stop")


class PopulationTelemetry(Telemetry):
    def __init__(self,directory,goal,state,agent,publish,stop,names,highlights,fixed_batch=None):
        super().__init__(directory,None,goal=goal,opponent_names=names,record_replay=False)
        self.state,self.agent,self.publish_population,self.stop=state,agent,publish,stop
        self.highlights=highlights
        self.match_log_label="Qualification"
        self.match_log_model=agent["name"]
        self.recorder=None
        self.last_log=float("-inf")
        slots=state["players"]-1
        period=goal.count//gcd(goal.count,slots)
        self.trend=RewardTrend(period=period)
        self.batch_schedule=BatchSchedule(period=period,fixed=fixed_batch)
        self.skip_mixed_episode=False

    def after_update(self,model):
        if not self.stop.exists():
            if model.rollout_buffer is not None:
                self.trend.remember(model.rollout_buffer.observations)
            expanded=maybe_expand(model,self.trend,self.agent,self.directory,"qualification",
                         (self.state["seed"]+model.num_timesteps+ord(self.agent["name"]))%2**31)
            if expanded:
                # The next terminal reward may span the old and new policy.
                self.skip_mixed_episode=not bool(model._last_episode_starts[0])
                self.batch_schedule.reset(model.num_timesteps)
            else:
                event=self.batch_schedule.advance(model.num_timesteps,bool(model._last_episode_starts[0]))
                if event:
                    with (self.directory/'batch_schedule.csv').open('a',newline='',encoding='utf-8') as stream:
                        writer=csv.DictWriter(stream,fieldnames=list(event))
                        if stream.tell()==0:
                            writer.writeheader()
                        writer.writerow(event)
                    print(f"[Batch] {self.agent['name']}: {event['old']} -> {event['new']} transitions | net {event['net_first']:+.3f} -> {event['net_last']:+.3f}",flush=True)

    def _on_step(self):
        info=self.locals["infos"][0]
        previous=self.board
        if "episode" in info:
            if self.skip_mixed_episode:
                self.skip_mixed_episode=False
            else:
                self.trend.record(info["episode"]["r"],info["died"],bonus=info["reward_bonus"],loss=info["reward_loss"])
                self.batch_schedule.record(info["reward_bonus"],info["reward_loss"])
        # DummyVecEnv resets automatically; terminal_board is the real event frame.
        result=super()._on_step()
        if self.recorder is None:
            group=[self.agent["name"],*[self.opponent_names[j] for j in info["lineup"]]]
            self.recorder=MatchHighlights(self.highlights,"qualification",group,[(0,self.agent["name"])])
            self.recorder.feed(previous)
        self.recorder.feed(info.get("terminal_board",self.board))
        if "terminal_board" in info:
            self.recorder.finish()
            self.recorder=None
        return result

    def _on_rollout_start(self):
        if self.stop.exists():
            (self.directory/"stop.request").touch()
        super()._on_rollout_start()

    def publish(self,status="training",force=False):
        previous=self.last_publish
        super().publish(status,force)
        if self.last_publish!=previous:
            self.agent.update(matches=self.goal.matches,covered=len(self.goal.covered),
                              streak=self.goal.streak,qualifying_wins=self.wins,
                              steps=self.completed_steps,ppo=ppo_metrics(self.model),reward_trend=self.trend.summary(),
                              trend_matches=min(len(self.trend.samples),self.trend.window),
                              rollout_target=self.batch_schedule.target,
                              last_rollout=getattr(self,"last_rollout_size",0),
                              last_minibatch=getattr(self,"last_minibatch_size",0),
                              batch_diagnostic=self.batch_schedule.diagnostic(self.completed_steps),
                              qualifying_win_rate=sum(x[0] for x in self.recent)/len(self.recent) if self.recent else None,
                              mean_survived_turns=sum(x[5] for x in self.recent)/len(self.recent) if self.recent else None,
                              mean_fruits=sum(x[6] for x in self.recent)/len(self.recent) if self.recent else None,
                              recent_death_causes={cause:sum(cause in x[7] for x in self.recent) for cause in ("wall","reverse","self_body","other_body","head_to_head","starvation")})
            self.state["arenas"][0]=dict(group=[self.agent["name"]],board=self.board,
                                          occupancy=len({tuple(p) for s in self.board["snakes"] if s["alive"] for p in s["body"]})/self.board["size"]**2)
            self.publish_population()
            now=monotonic()
            if force or now-self.last_log>=2:
                print(f"[Qualification] {self.agent['name']} | matches {self.goal.matches} | coverage {len(self.goal.covered)}/{self.goal.count} | streak {self.goal.streak} | batch {self.agent['last_rollout']}/{self.agent['rollout_target']} | batch status {self.agent['batch_diagnostic']['status']} | avg survived {self.agent['mean_survived_turns']} | avg fruits {self.agent['mean_fruits']} | deaths(last {len(self.recent)}): {self.agent['recent_death_causes']}",flush=True)
                self.last_log=now


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--players",type=int,choices=(2,4),default=2)
    p.add_argument("--matches",type=int,default=0)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--channels",type=int,nargs="+",default=[16,16])
    p.add_argument("--features",type=int,default=32)
    p.add_argument("--opponent",action="append",default=[])
    p.add_argument("--validation",action="append",default=[])
    p.add_argument("--validation-rounds",type=int,default=20)
    p.add_argument("--qualification-batch",choices=("adaptive",*(str(n) for n in SIZES)),default="adaptive",
                   help="Adaptive qualification rollout size, or fixed size for controlled experiments")
    p.add_argument("--reward-config",type=Path,help="JSON reward profile (default: shaped rewards)")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.matches<0 or not 0<=args.seed<2**31-8 or min(args.channels)<1 or args.features<1 or args.validation_rounds<1:
        p.error("Invalid population configuration")
    run(args)


if __name__=="__main__":
    main()
