"""Train or evaluate a squashed-Gaussian PPO standing policy for a supplied wheel-leg MJCF."""
import argparse
from collections import deque
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from balance_env import ACTUATOR_NAMES, BalanceBatch, Dynamics, mj


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    cli.add_argument('--num-envs',type=int,default=64)
    cli.add_argument('--threads',type=int,default=min(8,os.cpu_count() or 1))
    cli.add_argument('--steps',type=int,default=512000,help='Cumulative interaction target; one batch may round up')
    cli.add_argument('--horizon',type=int,default=64)
    cli.add_argument('--lr',type=float,default=3e-4)
    cli.add_argument('--epochs',type=int,default=4)
    cli.add_argument('--minibatch',type=int,default=512)
    cli.add_argument('--seed',type=int,default=17)
    cli.add_argument('--initial-policy-std',type=float,default=.35,help='Pre-tanh Gaussian exploration std for a fresh run')
    cli.add_argument('--eval-episodes',type=int,default=16)
    cli.add_argument('--eval-every',type=int,default=10)
    cli.add_argument('--resume',type=Path)
    cli.add_argument('--eval-only',action='store_true')
    cli.add_argument('--physics',choices=('cpu',),default='cpu',help='Parallel native MuJoCo on CPU; device selects policy hardware')
    for name, value in asdict(Dynamics()).items():
        cli.add_argument('--'+name.replace('_','-'), type=float, default=value)
    return cli.parse_args()


class Policy(nn.Module):
    def __init__(self, size, policy_std=.35):
        super().__init__()
        def block(out):
            return nn.Sequential(nn.Linear(size,96),nn.Tanh(),nn.Linear(96,96),nn.Tanh(),nn.Linear(96,out))
        self.actor = block(6)
        self.critic = block(1)
        self.log_std = nn.Parameter(torch.full((6,),math.log(policy_std)))
        for net,scale in ((self.actor,.02),(self.critic,1.0)):
            for layer in (net[0],net[2],net[4]):
                nn.init.orthogonal_(layer.weight,gain=math.sqrt(2))
                nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(net[4].weight,gain=scale)

    def forward(self,obs,raw=None):
        mu = self.actor(obs)
        dist = Normal(mu,self.log_std.clamp(-3,1).exp())
        raw = dist.sample() if raw is None else raw
        # The tanh Jacobian is identical in the new and old policy density at fixed raw samples.
        return raw,dist.log_prob(raw).sum(-1),dist.entropy().sum(-1),self.critic(obs).squeeze(-1)


@torch.no_grad()
def evaluate(path,params,net,device,args):
    n=min(args.eval_episodes,8)
    env=BalanceBatch(path,n,min(n,args.threads),seed=args.seed+100003,tuning=params)
    live=np.ones(n,dtype=bool)
    durations=[]; success=[]; returns=[]; pushes=0; solver=0; guard_stops=0
    square=np.zeros(6); saturated=np.zeros(6); monitored=0
    try:
        obs=env.observe()
        while len(durations)<args.eval_episodes:
            a=net.actor(torch.as_tensor(obs,device=device)).tanh().cpu().numpy()
            obs,_,term,trunc,_,info=env.step(a)
            # Preserve simultaneous starts and every world's first response. Summarize complete cohorts,
            # including a survivor up to the time limit rather than favoring rapidly failing worlds.
            ended=term|trunc
            newly=live&ended
            active_torque=info['motor_torque'][live]
            square+=np.square(active_torque).sum(0);saturated+=(np.abs(active_torque)>=.98*env.torque_cap).sum(0);monitored+=len(active_torque)
            pos=np.flatnonzero(live[np.flatnonzero(ended)])
            durations.extend(info['duration'][pos].tolist())
            returns.extend(info['return'][pos].tolist())
            success.extend(info['timeout'][pos].tolist())
            pushes+=int((info['pushed']&live).sum());solver+=int((info['solver_error']&live).sum());guard_stops+=int((info['differential_stop']&live).sum())
            live[newly]=False
            if not live.any() and len(durations)<args.eval_episodes:
                count=min(n,args.eval_episodes-len(durations))
                env.reset(np.arange(n));obs=env.observe();live[:]=False;live[:count]=True
        return {'episodes':len(durations),'standing_seconds_mean':float(np.mean(durations)),
                'standing_seconds_min':float(np.min(durations)),'full_episode_fraction':float(np.mean(success)),
                'return_mean':float(np.mean(returns)),'episodes_reaching_push':pushes,'solver_errors':solver,'hip_differential_stops':guard_stops,
                'requested_output_rms_Nm':np.sqrt(square/max(1,monitored)).tolist(),
                'at_torque_cap_fraction':(saturated/max(1,monitored)).tolist(),
                'max_episode_seconds':env.max_steps*env.dt,'seed':args.seed+100003}
    finally: env.close()


def atomic_json(path,value):
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');os.replace(temp,path)


def write_checkpoint(path,net,opt,step,iteration,config,best):
    snap={'policy':net.state_dict(),'optimizer':opt.state_dict(),'steps':step,'iteration':iteration,
          'scene_sha256':config['scene_sha256'],'obs_dim':config['obs_dim'],'actuators':list(ACTUATOR_NAMES),
          'dynamics':config['dynamics'],'best_score':float(best),'format':1}
    temp=path.with_name(path.name+'.tmp');torch.save(snap,temp);os.replace(temp,path)


def main():
    args=arguments()
    for name in ('num_envs','threads','steps','horizon','epochs','minibatch','eval_episodes','eval_every'):
        if getattr(args,name)<1: raise ValueError(name+' must be positive')
    if not np.isfinite(args.lr) or args.lr <= 0: raise ValueError('lr must be finite and positive')
    if not 0 < args.initial_policy_std <= 2: raise ValueError('initial-policy-std outside (0,2]')
    if args.eval_only and not args.resume: raise ValueError('--eval-only requires --resume checkpoint.pt')
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'checkpoint.pt').is_file() and not args.resume and not args.eval_only:
        raise ValueError('Output already has a checkpoint; use --resume or choose a new run directory')
    if args.device=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA was requested, but PyTorch cannot see a GPU')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    torch.set_num_threads(min(2,args.threads)); torch.manual_seed(args.seed)
    params=Dynamics(**{k:getattr(args,k) for k in asdict(Dynamics())})
    env=BalanceBatch(args.model,args.num_envs,args.threads,args.seed,params)
    try:
        size=env.obs_dim
        torch_obs=lambda data:torch.as_tensor(data,device=device,dtype=torch.float32)
        net=Policy(size,args.initial_policy_std).to(device)
        opt=torch.optim.Adam(net.parameters(),lr=args.lr,eps=1e-5)
        config={'model':str(args.model),'scene_sha256':hashlib.sha256(args.model.read_bytes()).hexdigest(),
                'physics':'native multi-threaded MuJoCo on CPU','mujoco':mj.__version__,'torch':str(torch.__version__),
                'device':str(device),'device_name':torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
                'num_envs':env.n,'threads':len(env.d),'timestep':float(env.m.opt.timestep),'control_dt':env.dt,
                'dynamics':asdict(params),'hip_identification':{'mass_each_kg':.560,'supply_voltage_V':[12,30],'nominal_voltage_V':24,'max_current_A':40,'max_output_torque_Nm':32,'max_output_speed_rpm':220,'pole_pairs':21,'internal_ratio':9,'continuous_torque_Nm':None,'peak_duration_s':None},'effective_joint_torque_caps_Nm':env.torque_cap.tolist(),
                'actuator_gear_times_gain':env.gain.tolist(),'stand_hip_angles_rad':env.nom.tolist(),'stand_feedforward_Nm':env.feedforward.tolist(),
                'observation':'body up(3), body angular speed(3), world linear speed(3), height error(1), xy displacement(2), hip angle errors(4), hip speeds(4), wheel speeds(2), last actions(6)',
                'obs_dim':size,'actuator_names':list(ACTUATOR_NAMES),'seed':args.seed,'batch_horizon':args.horizon,
                'initial_policy_std':args.initial_policy_std,'learning_rate':args.lr,'epochs':args.epochs,'minibatch':args.minibatch,'target_steps':args.steps}
        step=0; iteration=0;best=-1e9
        if args.resume:
            old=torch.load(args.resume,map_location=device,weights_only=True)
            if old['scene_sha256']!=config['scene_sha256'] or old['obs_dim']!=size or old['actuators']!=list(ACTUATOR_NAMES):
                raise ValueError('Checkpoint was created for a different scene or input interface')
            net.load_state_dict(old['policy']);opt.load_state_dict(old['optimizer'])
            for group in opt.param_groups: group['lr']=args.lr
            step,iteration,best=old['steps'],old['iteration'],old['best_score']
            # Resumption starts fresh randomized episodes and retains policy/optimizer training state.
            torch.manual_seed(args.seed+int(iteration));env.rng=np.random.default_rng(args.seed+int(iteration));env.reset(np.arange(env.n))
        if args.eval_only:
            stats=evaluate(args.model,params,net,device,args);atomic_json(args.out/'evaluation.json',stats);print(json.dumps(stats),flush=True);return
        atomic_json(args.out/'run.json',config)
        print(json.dumps({'startup':config},ensure_ascii=False),flush=True)
        obs=env.observe(); history=deque(maxlen=256);t0=time.perf_counter();start_steps=step
        while step<args.steps:
            # The last batch can have a shorter horizon, bounding target overshoot to num_envs-1.
            h=min(args.horizon,math.ceil((args.steps-step)/env.n)); n=env.n
            obuf=torch.empty((h,n,size),device=device);abuf=torch.empty((h,n,6),device=device)
            oldlog=torch.empty((h,n),device=device);values=torch.empty_like(oldlog);reward=torch.empty_like(oldlog)
            done=torch.empty((h,n),device=device,dtype=torch.bool);failures=0;solver_errors=0;guard_stops=0
            with torch.no_grad():
                for t in range(h):
                    state=torch_obs(obs);raw,logp,_,v=net(state)
                    obuf[t]=state;abuf[t]=raw;oldlog[t]=logp;values[t]=v
                    obs,r,fail,trunc,terminal,info=env.step(raw.tanh().cpu().numpy())
                    reward[t]=torch_obs(r);done[t]=torch.as_tensor(fail|trunc,device=device)
                    if trunc.any():
                        mask=torch.as_tensor(trunc,device=device)
                        reward[t,mask]+=.99*net.critic(torch_obs(terminal[trunc])).flatten()
                    failures+=int(fail.sum());solver_errors+=int(info['solver_error'].sum());guard_stops+=int(info['differential_stop'].sum())
                    history.extend(zip(info['duration'].tolist(),info['return'].tolist(),info['timeout'].tolist()))
                nextv=net.critic(torch_obs(obs)).squeeze(-1);carry=torch.zeros(n,device=device);adv=torch.empty_like(oldlog)
                for t in reversed(range(h)):
                    cont=(~done[t]).float();delta=reward[t]+.99*cont*nextv-values[t]
                    carry=delta+.99*.95*cont*carry;adv[t]=carry;nextv=values[t]
                value_target=(adv+values).flatten();adv=adv.flatten();adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
            total=h*n;x=obuf.flatten(0,1);u=abuf.flatten(0,1);lp0=oldlog.flatten()
            losses=[];kls=[];clipfr=[];entropies=[]
            for _ in range(args.epochs):
                order=torch.randperm(total,device=device)
                for ix in order.split(args.minibatch):
                    _,logp,entropy,estimate=net(x[ix],u[ix]);diff=logp-lp0[ix];ratio=diff.exp()
                    pol=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
                    val=.5*(estimate-value_target[ix]).square().mean();ent=entropy.mean();loss=pol+.5*val-.003*ent
                    if not torch.isfinite(loss): raise RuntimeError('Nonfinite PPO loss; last atomic checkpoint retained')
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                    losses.append(float(loss.detach()));kls.append(float(((ratio-1)-diff).mean().detach()));clipfr.append(float(((ratio-1).abs()>.2).float().mean().detach()));entropies.append(float(ent.detach()))
                if np.mean(kls[-math.ceil(total/args.minibatch):])>.035: break
            step+=total;iteration+=1
            stats={'update':iteration,'steps':step,'loss':float(np.mean(losses)),'approx_kl':float(np.mean(kls)),
                   'clip_fraction':float(np.mean(clipfr)),'unsquashed_entropy':float(np.mean(entropies)),
                   'transitions_per_second':(step-start_steps)/max(.001,time.perf_counter()-t0),
                   'terminations_in_batch':failures,'solver_errors':solver_errors,'hip_differential_stops':guard_stops,'recent_finished_episodes':len(history)}
            if history:
                stats.update({'recent_standing_seconds':float(np.mean([e[0] for e in history])),
                              'recent_return':float(np.mean([e[1] for e in history])),
                              'recent_full_episode_fraction':float(np.mean([e[2] for e in history]))})
            if iteration==1 or iteration%args.eval_every==0 or step>=args.steps:
                summary=evaluate(args.model,params,net,device,args);stats['evaluation']=summary
                score=summary['standing_seconds_mean']+.0001*summary['return_mean']
                if score>best:
                    best=score;write_checkpoint(args.out/'best.pt',net,opt,step,iteration,config,best)
            write_checkpoint(args.out/'checkpoint.pt',net,opt,step,iteration,config,best)
            with (args.out/'metrics.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(stats)+'\n')
            print(json.dumps(stats),flush=True)
    finally: env.close()

if __name__=='__main__': main()