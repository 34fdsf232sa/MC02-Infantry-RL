"""Headless, vectorized wheel-leg standing balance in the supplied MuJoCo scene."""
from dataclasses import dataclass, asdict
from pathlib import Path
import math
import numpy as np
import mujoco as mj
from mujoco import rollout


ACTUATOR_NAMES = ("left_front_hip", "left_rear_hip", "right_front_hip",
                  "right_rear_hip", "left_wheel", "right_wheel")


@dataclass
class Dynamics:
    hip_limit: float = 8.0             # Training software cap in N m; user-supplied physical maximum is 32.
    hip_front_ratio: float = 1.0       # External driven teeth / driving teeth, front pair.
    hip_rear_ratio: float = 1.0        # External driven teeth / driving teeth, rear pair.
    hip_efficiency: float = 1.0        # External chain only; nominal equal sprockets until measured.
    hip_speed_limit: float = 8.0       # Configurable training cap, below supplied output ceiling of 220 rpm.
    hip_kp: float = 36.0               # Impedance around the motor's stand coordinate.
    hip_kd: float = 1.0
    hip_diff_min: float = -1.20       # Guard band inside CAD contact around -1.3535 rad.
    hip_diff_max: float = 1.10        # Guard band inside first positive CAD contact at 1.1826 rad.
    hip_diff_abort_margin: float = .04  # Actual trajectory hard stop remains inside material contact.
    hip_span: float = 0.28             # +/- radians around the stand keyframe.
    wheel_output_limit: float = 2.0    # Explicit wheel-side software cap, N m per wheel.
    wheel_rotor_limit: float = 0.16    # Independent, editable simulated rotor-side cap, N m.
    wheel_no_load_speed: float = 61.0  # Approximate output rad/s at 24 V with the external ratio.
    wheel_ratio: float = 15.8           # User-provided external gearbox ratio.
    wheel_efficiency: float = 0.82      # Tunable loss assumption.
    control_dt: float = 0.020          # Policy hold time, rounded to nearest substep.
    episode_seconds: float = 5.0
    tilt_noise: float = 0.035          # Radians of initial whole-body pitch/roll noise.
    push_impulse: float = 0.045        # N s/kg, one post-start horizontal impulse/episode.


def multiply_quat(a, b):
    aw, av = a[:, :1], a[:, 1:]
    bw, bv = b[:, :1], b[:, 1:]
    return np.concatenate((aw * bw - (av * bv).sum(1, keepdims=True),
                           aw * bv + bw * av + np.cross(av, bv)), axis=1)


def up_in_body(q):
    w, x, y, z = q.T
    return np.stack((2 * (x*z-w*y), 2 * (y*z+w*x), 1-2 * (x*x+y*y)), axis=1)


def motor_id(m, kind, name):
    result = mj.mj_name2id(m, kind, name)
    if result < 0:
        raise ValueError(f"The physics scene has no {kind.name} named {name!r}")
    return result


class BalanceBatch:
    def __init__(self, scene, num_envs=64, threads=4, seed=17, tuning=None):
        self.scene = Path(scene)
        self.m = m = mj.MjModel.from_xml_path(str(self.scene.resolve()))
        self.params = p = tuning or Dynamics()
        for k, v in asdict(p).items():
            if not math.isfinite(v) or (k != 'hip_diff_min' and (v <= 0 if k not in ('tilt_noise','push_impulse','hip_kd') else v < 0)):
                raise ValueError(f"Invalid dynamics parameter {k}={v}")
        if not (0 < p.wheel_efficiency <= 1 and 0 < p.hip_efficiency <= 1):
            raise ValueError('Powertrain efficiencies must be in (0, 1]')
        if num_envs <= 0 or threads <= 0:
            raise ValueError('num_envs and threads must be positive')
        if p.hip_limit > 32 or p.hip_speed_limit > 220.0*2*math.pi/60 + 1e-9:
            raise ValueError('Hip software caps must fit the supplied Iron Egg output-shaft maxima')
        self.n = int(num_envs)
        if not p.hip_diff_min < 0 < p.hip_diff_max or p.hip_diff_max+p.hip_diff_abort_margin >= 1.1825 or p.hip_diff_min-p.hip_diff_abort_margin <= -1.3535:
            raise ValueError('Hip differential guard must fit the measured CAD noninterference interval')
        self.rng = np.random.default_rng(seed)
        self.body = motor_id(m, mj.mjtObj.mjOBJ_BODY, 'base_link')
        free = np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE)
        if len(free) != 1 or int(m.jnt_bodyid[free[0]]) != self.body:
            raise ValueError('Expected one free root joint on base_link')
        self.rootq = int(m.jnt_qposadr[free[0]])
        self.rootv = int(m.jnt_dofadr[free[0]])
        self.key = motor_id(m, mj.mjtObj.mjOBJ_KEY, 'stand')
        self.act = np.array([motor_id(m, mj.mjtObj.mjOBJ_ACTUATOR, a) for a in ACTUATOR_NAMES])
        if m.nu != 6 or any(m.actuator_trntype[self.act] != mj.mjtTrn.mjTRN_JOINT):
            raise ValueError('Expected six direct joint torque actuators')
        if np.any(m.actuator_dyntype[self.act] != mj.mjtDyn.mjDYN_NONE) or np.any(m.actuator_biastype[self.act] != mj.mjtBias.mjBIAS_NONE) or np.any(m.actuator_gaintype[self.act] != mj.mjtGain.mjGAIN_FIXED):
            raise ValueError('Actuators must have direct fixed-gain force with zero bias')
        ids = m.actuator_trnid[self.act, 0]
        if len(set(ids)) != 6 or np.any(m.jnt_type[ids] != mj.mjtJoint.mjJNT_HINGE):
            raise ValueError('Every motor must drive a different hinge')
        self.hq = m.jnt_qposadr[ids].copy()
        self.hv = m.jnt_dofadr[ids].copy()
        self.gain = m.actuator_gainprm[self.act, 0] * m.actuator_gear[self.act, 0]
        if np.any(~np.isfinite(self.gain)) or np.any(np.abs(self.gain) < 1e-8):
            raise ValueError('Invalid actuator gain / gear in XML')
        self.ctrl_lo = np.where(m.actuator_ctrllimited[self.act], m.actuator_ctrlrange[self.act,0], -np.inf)
        self.ctrl_hi = np.where(m.actuator_ctrllimited[self.act], m.actuator_ctrlrange[self.act,1], np.inf)
        self.hip_low = np.where(m.jnt_limited[ids[:4]], m.jnt_range[ids[:4],0], -np.inf)
        self.hip_high = np.where(m.jnt_limited[ids[:4]], m.jnt_range[ids[:4],1], np.inf)
        self.nsub = max(1,int(round(p.control_dt / m.opt.timestep)))
        self.dt = self.nsub * m.opt.timestep
        self.max_steps = max(2, int(round(p.episode_seconds/self.dt)))
        wheel_cap = min(p.wheel_output_limit, p.wheel_rotor_limit*p.wheel_ratio*p.wheel_efficiency)
        self.chain_ratio = np.array([p.hip_front_ratio,p.hip_rear_ratio]*2)
        self.torque_cap = np.r_[p.hip_limit*self.chain_ratio*p.hip_efficiency, [wheel_cap]*2]
        self.d = [mj.MjData(m) for _ in range(min(self.n, int(threads)))]
        self.pool = rollout.Rollout(nthread=len(self.d))
        ref = self.d[0]
        mj.mj_resetDataKeyframe(m, ref, self.key)
        mj.mj_forward(m, ref)
        self.state_type = mj.mjtState.mjSTATE_FULLPHYSICS
        ctrl_ref = np.array(m.key_ctrl[self.key,self.act],copy=True)
        self.feedforward = ctrl_ref * self.gain
        if np.any(~np.isfinite(self.feedforward)) or np.any(np.abs(self.feedforward) > self.torque_cap + 1e-5):
            raise ValueError('Stand keyframe asks for torque above the active simulation software cap')
        self.initial = np.empty(mj.mj_stateSize(m, self.state_type))
        mj.mj_getState(m, ref, self.initial, self.state_type)
        self.nom = ref.qpos[self.hq[:4]].copy()
        if np.any(self.nom[0::2]-self.nom[1::2] < p.hip_diff_min) or np.any(self.nom[0::2]-self.nom[1::2] > p.hip_diff_max):
            raise ValueError('Stand reference exceeds measured CAD hip differential guard')
        self.z0 = float(ref.qpos[self.rootq+2])
        self.xy0 = ref.qpos[self.rootq:self.rootq+2].copy()
        self.up0 = up_in_body(ref.qpos[None,self.rootq+3:self.rootq+7])[0]
        if not self.z0 > 0 or self.up0[2] < 0.85:
            raise ValueError(f'Expected a standing Z-up keyframe, got height {self.z0} and up vector {self.up0}')
        self.mass = float(m.body_mass.sum())
        self.state = np.tile(self.initial, (self.n,1))
        self.age = np.zeros(self.n, np.int32)
        self.ret = np.zeros(self.n)
        self.last = np.zeros((self.n,6))
        self.push_at = np.zeros(self.n, int)
        self.push_force = np.zeros((self.n,2))
        self.control_spec = int(mj.mjtState.mjSTATE_CTRL) | int(mj.mjtState.mjSTATE_XFRC_APPLIED)
        self.controls = np.zeros((self.n,self.nsub, m.nu+6*m.nbody))
        self.reset(np.arange(self.n))
        self.obs_dim = self.observe().shape[1]

    @property
    def q(self): return self.state[:,1:1+self.m.nq]

    @property
    def v(self): return self.state[:,1+self.m.nq:1+self.m.nq+self.m.nv]

    def reset(self, ids):
        n = len(ids)
        if not n: return
        self.state[ids] = self.initial
        self.age[ids] = 0
        self.ret[ids] = 0
        self.last[ids] = 0
        # Rotate the complete mechanism through its free root while retaining loop closure.
        pitch,roll = self.rng.uniform(-self.params.tilt_noise,self.params.tilt_noise,(2,n))
        cp,sp,cr,sr = np.cos(pitch/2),np.sin(pitch/2),np.cos(roll/2),np.sin(roll/2)
        dq = np.stack((cp*cr,cp*sr,sp*cr,-sp*sr),axis=1)
        rq = self.rootq
        self.q[ids,rq+3:rq+7] = multiply_quat(dq,self.q[ids,rq+3:rq+7])
        self.v[ids,self.rootv:self.rootv+2] += self.rng.uniform(-.025,.025,(n,2))
        self.v[ids,self.rootv+3:self.rootv+5] += self.rng.uniform(-.04,.04,(n,2))
        self.push_at[ids] = self.rng.integers(max(1,self.max_steps//5), max(2,3*self.max_steps//5),n)
        angle = self.rng.uniform(0,2*np.pi,n)
        # Impulse magnitude is mass-scaled and applied through a force at the base COM.
        force = self.params.push_impulse*self.mass/self.dt
        self.push_force[ids] = np.stack((np.cos(angle)*force,np.sin(angle)*force),axis=1)

    def observe(self):
        rq,rv=self.rootq,self.rootv
        up = up_in_body(self.q[:,rq+3:rq+7])
        obs = np.concatenate((up, self.v[:,rv+3:rv+6]*.25, self.v[:,rv:rv+3],
                              (self.q[:,rq+2:rq+3]-self.z0)*4,
                              self.q[:,rq:rq+2]-self.xy0, self.q[:,self.hq[:4]]-self.nom,
                              self.v[:,self.hv[:4]]*.12, self.v[:,self.hv[4:]]*.05, self.last),axis=1)
        return np.clip(np.nan_to_num(obs),-20,20).astype(np.float32)

    def step(self, action):
        a = np.clip(np.asarray(action,np.float64),-1,1)
        if a.shape != (self.n,6) or not np.isfinite(a).all(): raise ValueError('Expected finite (num_envs,6) actions')
        target = np.clip(self.nom + self.params.hip_span*a[:,:4],self.hip_low,self.hip_high)
        # Closest symmetric projection onto the allowable front-minus-rear half-spaces;
        # redistribute whenever an individual joint bound leaves one side less room.
        fronts, rears=target[:,::2],target[:,1::2]
        differential=fronts-rears
        excess=np.maximum(differential-self.params.hip_diff_max,0)
        f_down=np.minimum(excess*.5,fronts-self.hip_low[::2]);r_up=np.minimum(excess-f_down,self.hip_high[1::2]-rears)
        fronts-=np.minimum(excess-r_up,fronts-self.hip_low[::2]);rears+=r_up
        excess=np.maximum(self.params.hip_diff_min-(fronts-rears),0)
        f_up=np.minimum(excess*.5,self.hip_high[::2]-fronts);r_down=np.minimum(excess-f_up,rears-self.hip_low[1::2])
        fronts+=np.minimum(excess-r_down,self.hip_high[::2]-fronts);rears-=r_down
        tau = np.empty_like(a)
        tau[:,:4] = self.feedforward[:4] + self.params.hip_kp*(target-self.q[:,self.hq[:4]]) - self.params.hip_kd*self.v[:,self.hv[:4]]
        hip_directed_speed = np.maximum(0, np.sign(tau[:,:4])*self.v[:,self.hv[:4]]*self.chain_ratio)
        hip_cap = self.torque_cap[:4] * np.clip((1-hip_directed_speed/self.params.hip_speed_limit)/.15,0,1)
        tau[:,:4] = np.clip(tau[:,:4],-hip_cap,hip_cap)
        forward_speed = np.maximum(0, np.sign(a[:,4:])*self.v[:,self.hv[4:]])
        motoring_scale = np.clip((1-forward_speed/self.params.wheel_no_load_speed)/.15, 0, 1)
        tau[:,4:] = self.feedforward[4:] + self.torque_cap[4:]*motoring_scale*a[:,4:]
        tau = np.clip(tau,-self.torque_cap,self.torque_cap)
        # The external 15.8 gearbox is applied exactly once in the output-torque limit.
        ctrl = np.clip(tau/self.gain, self.ctrl_lo, self.ctrl_hi)
        self.controls.fill(0)
        self.controls[:,:,:self.m.nu][:,:,self.act] = ctrl[:,None,:]
        push = self.age == self.push_at
        off = self.m.nu + 6*self.body
        self.controls[push,:,off:off+2] = self.push_force[push,None,:]
        old_time = self.state[:,0].copy()
        states,_ = self.pool.rollout(self.m,self.d,self.state,self.controls,control_spec=self.control_spec)
        self.state = np.ascontiguousarray(states[:,-1])
        actual_diff=states[:,:,1+self.hq[:4:2]]-states[:,:,1+self.hq[1:4:2]]
        guard_excursion=np.maximum(actual_diff-self.params.hip_diff_max, self.params.hip_diff_min-actual_diff)
        max_excursion=np.maximum(guard_excursion.max(axis=(1,2)),0.)
        crossed_guard=max_excursion >= self.params.hip_diff_abort_margin
        self.age += 1
        rq,rv=self.rootq,self.rootv
        upright=np.clip((up_in_body(self.q[:,rq+3:rq+7])*self.up0).sum(1),-1,1)
        z=self.q[:,rq+2]
        speed2=(self.v[:,rv:rv+2]**2).sum(1)
        drift2=((self.q[:,rq:rq+2]-self.xy0)**2).sum(1)
        rate2=(self.v[:,rv+3:rv+6]**2).sum(1)
        legerr=((self.q[:,self.hq[:4]]-self.nom)**2).mean(1)
        rew=(.40*np.exp(-9*(1-upright)) + .22*np.exp(-85*(z-self.z0)**2) + .13*np.exp(-3*speed2)
             + .10*np.exp(-10*drift2) + .08*np.exp(-.12*rate2) + .07*np.exp(-3*legerr)
             - .015*((tau/self.torque_cap)**2).mean(1) - .01*((a-self.last)**2).mean(1))
        # A stopped or diverged solver must terminate even if it happened to leave upright state data.
        evolved = np.isclose(self.state[:,0]-old_time,self.dt,atol=1e-7,rtol=1e-6)
        rew -= .15*np.minimum(1.,max_excursion/self.params.hip_diff_abort_margin)
        fail=crossed_guard | (upright<math.cos(.67)) | (z<.60*self.z0) | (z>1.6*self.z0+.03) | (drift2>1.0) | ~evolved | ~np.isfinite(self.state).all(1)
        trunc = (self.age >= self.max_steps) & ~fail
        rew=np.where(fail,-2.,rew).astype(np.float32)
        self.last[:]=a
        self.ret += rew
        done=fail|trunc
        info={'return':self.ret[done].copy(),'duration':self.age[done].copy()*self.dt,
              'timeout':trunc[done].copy(),'up':upright.copy(),'drift':np.sqrt(drift2),
              'pushed':push.copy(),'differential_stop':crossed_guard.copy(),'max_hip_diff':np.max(actual_diff,axis=(1,2)), 'motor_torque':(ctrl*self.gain).copy(),'solver_error':(~evolved|~np.isfinite(self.state).all(1)).copy()}
        terminal_obs=self.observe()
        self.reset(np.flatnonzero(done))
        next_obs=self.observe() if done.any() else terminal_obs
        return next_obs,rew,fail,trunc,terminal_obs,info

    def close(self):
        self.pool.close()