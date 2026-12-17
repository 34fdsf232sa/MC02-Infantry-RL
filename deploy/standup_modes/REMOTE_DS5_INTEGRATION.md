# Remote DS5 stand-up selector

Use one setting, `standup_mode`, in place of the legacy 30° tilt startup. Parse the JSON once while disabled. The package defaults to the tested LQR stand-up route. The portable parts are the Python source and numeric tables in this directory. No Remote DS5 source was edited.

| Value | Enum | STANDUP | RL_LOCOMOTION |
| --- | --- | --- | --- |
| `rl_unified` | `RL_UNIFIED` | v6 with the crouch wrapper below | Keep the same actor and history |
| `lqr_to_rl_walk` | `LQR_TO_RL_WALK` | LQR and virtual model control (VMC) | Blend into v5 over 0.20 s |

The paths under `modes` are relative to the RL repository. The v5 file was present locally. The v6 path is an expected export location. Check the v6 training manifest, wrapper revision and model before enabling it. The stand-up regression runs without inference. The separately supplied crossover report covers v5 under a different auxiliary-axis configuration.

## Transition and failure handling

1. **IDLE / DISABLED** — Accept a mode change only here. Reject unknown modes, absent actors, invalid tensor shapes, stale sensors or bad encoder calibration. Empty queues and reset timers, histories and the wheel integrator on every disable.
2. **STANDUP** — On the enable edge, latch the mode and calibrated hip angles once. Use +X forward, +Y left, +Z up, SI units, positive pitch nose down. Use the controller's IMU and encoder inputs only. Keep motion commands zero during the Route 2 gate and blend. Route 1 follows its own command hold. Disable the legacy tilt and any parallel hip or balance command writer.
3. **RL_LOCOMOTION** — Enter on an actor tick. For Route 1 wait until grace expires and the platform is upright, preserving the running v6 history. For Route 2 require the gate below, a full ring and a finite v5 output. Start the blend at zero weight and release commands smoothly after it. Continue checking telemetry throughout.
4. **Fault or operator disable** — Return control to the existing DS5 safe-stop handler and require a fresh enable. Proposed startup aborts include tilt magnitude above 30° on either axis, invalid samples, motor faults, measured hip differential outside the inner guard, missed inference deadlines or no handoff by 2.5 s. These are integration recommendations. Validate abort behavior separately on a supported platform.

## Joint, actuator and actor contract

Map by name. MJCF `qpos` order differs from actuator order. Chassis order is `left_front_hip, left_rear_hip, right_front_hip, right_rear_hip, left_wheel, right_wheel`. The next two model channels are `gimbal_yaw, gimbal_pitch`. The stand controller returns zero on both auxiliary channels. The simulation leaves those axes passive. The actor frame uses their measured angles and yaw rate.

Run the actor every 20 ms. Flatten five float32 frames from oldest to newest into `obs[1,145]`. Clip each element to ±20 after checking finiteness. The training export wrapper embeds normalization and tanh. Avoid applying either twice. Read `action[1,6]` in chassis order and clamp to ±1.

| Inclusive index | Contents |
| --- | --- |
| 0–2 | 0.25 × body gyro |
| 3–5 | world up expressed in body axes |
| 6–8 | vx, 0.5 × wz, 10 × height command in metres |
| 9–12 | calibrated hip angles minus `ACTOR_NOM` |
| 13–16 | 0.12 × hip rates |
| 17–18 | 0.05 × wheel rates |
| 19–22 | sin(yaw), cos(yaw), 2 × pitch, 0.2 × yaw rate of the auxiliary axes |
| 23–28 | preceding normalized action in chassis order |

There are two distinct hip references. Subtract encoder offsets once.

| Python / JSON / C++ | Source and use |
| --- | --- |
| `NOM` / `nom_hips` / `nom` | XML stand key for LQR trajectory, FK and readiness |
| `ACTOR_NOM` / `actor_nom_hips` / `actorNom` | Training `springless_equilibrium` for actor observations, hip targets and inverse action reconstruction |

Subtract the fixed actor reference even while standing up. Only the motor wrapper uses a moving target. The C++17 example assumes unit gear and calibrated angles. Pass `unified=true` only for the v6 crouch episode. The constants match the local `full_vehicle_env.py` defaults and v5 `run.json` with nominal motor factors. Check the final v6 run for overrides.

## Route 1 and the shared actor torque conversion

```cpp
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
using H = std::array<double,4>;
using T = std::array<double,6>;
using W = std::array<double,2>;
inline constexpr H nom{.425,-.225,.425,-.225}, ff{8.2129,-9.0951,8.3367,-9.2452};
constexpr H actorNom{.4099213654084976,-.24506667006953584,
                     .4099375725125332,-.24396352376926714};
double unit(double x) { return std::clamp(x,0.,1.); }
double smooth(double u) { u=unit(u); return u*u*(3-2*u); }
double hc(double v) { return 26*.96*unit(1-std::abs(v)/23.0383); }
double wc(double v) { return std::min(4.2,.31*15.8*.85)*unit(1-std::abs(v)/61.35); }
T actorTorque(bool unified, double t, H start, H q, H dq, W dw,
              double upX, double gyroY, double dh, T action) {
    const double u = unified ? unit(t/.90) : 1.;
    const double s = smooth(u);
    const double fade = unified ? unit((1.40-t)/.20) : 0.;
    if (unified && t<1.20) dh=0.; // zero vx and wz in observations too
    H target{};
    T tau{};
    for (int i=0;i<4;++i) {
        double ref = (1-s)*start[i]+s*actorNom[i];
        target[i]=ref+.35*std::clamp(action[i],-1.,1.);
    }
    for (int i : {0,2}) {
        double mid=(target[i]+target[i+1])/2;
        double diff=std::clamp(target[i]-target[i+1],-1.20,1.10);
        target[i]=mid+diff/2; target[i+1]=mid-diff/2;
    }
    for (int i=0;i<4;++i) {
        double cap=hc(dq[i]);
        double lift=5+14*unit(u/.18);
        cap-=(1-unit(10*s-9))*std::max(0.,cap-lift);
        double bias=ff[i]*std::clamp(1-2.4*dh,.70,1.30)*(.35+.65*s);
        double kd=2.6*(.24+.76*s*s*s);
        tau[i]=std::clamp(bias+80*(target[i]-q[i])-kd*dq[i],-cap,cap);
    }
    double assist=18*(-upX-.06*(1-s))+.55*gyroY+.03*(dw[0]+dw[1]);
    for (int i=0;i<2;++i) {
        double cap=wc(dw[i]);
        tau[4+i]=std::clamp(4.2*std::clamp(action[4+i],-1.,1.)+fade*assist,-cap,cap);
    }
    return tau;
}
```

Start at tick zero. For v6 initialize history with the first frame repeated and zero prior action. Supply zero commands until 1.20 s. The smoothstep reaches nominal at 0.90 s, then wheel assist fades during 1.20–1.40 s. Store the preceding raw normalized actor action on subsequent ticks. For v5 use `unified=false` with zero command through the blend.

## Route 2 control law

Use `LQRStandupController(ramp_s=1.15, delay=0.0)` for synchronous sensors and actuators. Call `step(up, gyro, q, dq, dw, dt)` once per control tick at 50 or 200 Hz. Set `delay=.020` only for a measured 20 ms delay **each way**. Do not add artificial queues to hardware that already has latency. The controller keeps a prediction history internally.

The reference and velocity are `start + (nom-start)*smooth(t/1.15)` and `(nom-start)*6*u*(1-u)/1.15`, with u clamped to [0,1]. Compute pitch as `atan2(-upX,hypot(upY,upZ))` and roll as `atan2(upY,upZ)`. Initialize pose estimates to the first measurements. At later ticks use previous filtered position plus trapezoid-integrated measured rate, weighted 0.82 for joints and 0.88 for attitude, with the remaining weight on the new measurement.

Let F = [−1,1,−1,1], S = [1,1,−1,−1] and E = S ⊙ F. Project q−nom onto 1, F, S, E by dot product divided by four to obtain a, f, b, y. Use the same projections of dq for da, df, db, dy. Clamp initial f to [−0.08,0.90]. Increasing f folds the legs. For transport delay, apply the predictor below before evaluating the final geometry.

The JSON `lqr.fk_ascending` has five degree-six rows in f. They give relative shin angle, axle-to-base x and z, and axle-to-total-COM cx and cz. These are fits to 42 closed-chain solves. The effective pendulum length removes the wheel masses. The JSON `lqr.K_ascending` has four cubic rows in this length. Evaluate in double precision using Horner's rule.

```cpp
template<std::size_t N>
double poly(const std::array<double,N>& c,double x) {
    double p=0;
    for(std::size_t i=N;i>0;--i) p=p*x+c[i-1];
    return p;
}
template<std::size_t N>
double deriv(const std::array<double,N>& c,double x) {
    double p=0;
    for(std::size_t i=N-1;i>0;--i) p=p*x+i*c[i];
    return p;
}
using FK = std::array<std::array<double,7>,5>;
using Gains = std::array<H,4>;
W balance(const FK& fk,const Gains& coeff,double a,double f,double b,
          double da,double df,double db,double pitch,double gy,double gz,
          double wheelMean,double dt,double& xw,double& L0,double& vEst) {
    const double x=poly(fk[1],f), z=poly(fk[2],f);
    const double cx=poly(fk[3],f), cz=poly(fk[4],f);
    const double ds=deriv(fk[0],f), dx=deriv(fk[1],f), dz=deriv(fk[2],f);
    const double dcx=deriv(fk[3],f), dcz=deriv(fk[4],f);
    L0=((cz+.0173)*std::cos(a)-(cx+.0114)*std::sin(a)-.0173)*15.988963/15.437763;
    double L=std::clamp(L0,.16,.45);
    double A=a+pitch, vw=.075*(wheelMean+gy+da+(1+ds)*df);
    vEst=vw+(gy+da)*(z*std::cos(A)-x*std::sin(A))
            +df*(dx*std::cos(A)+dz*std::sin(A));
    xw+=dt*(vw-1.8*xw);
    double soft=unit((f-.45)/.35);
    double theta=pitch+(cx+(cz+.0173)*a)/cz;
    double omega=gy+(1-.25*soft)*da*(1+.0173/cz)+df*(dcx*cz-cx*dcz)/(cz*cz);
    H state{xw,vw,theta,omega};
    double drive=0.;
    for(int i=0;i<4;++i) drive-=(.44-.08*soft)*poly(coeff[i],L)*state[i];
    return {drive,.16*gz+2.5*b+.08*db}; // common drive, differential turn
}
```

The continuous model uses total wheel torque and a rigid pendulum with upright pitch inertia 0.34307521 kg m². The mass matrix has rows [M + 2J/R², mL] and [mL, Ip + mL²]. Multiply its inverse by [τ/R, mgLθ − τ] to get wheel acceleration and pitch acceleration. M = 15.988963 kg, m = 15.437763 kg, J = 0.005329653 kg m² and R = 0.075 m. The offline solver uses 60 lengths from 0.16 to 0.45 m, Q = diag(1,8,70,4) and R cost = 1. Deep crouches use the lower endpoint. In operation the leaky wheel displacement starts at zero and the per-wheel gain multiplier softens the response at deep fold.

### Transport predictor and hip torque

For zero delay skip the predictor. Otherwise retain the last round(2 × delay / dt) six-channel submitted commands, initially zero. Ignore the first max(0, round((delay−t)/dt)) entries at startup. Starting from the filtered measurements and mean wheel encoder rate, replay the remaining entries oldest first. The following pseudocode uses elementwise vector arithmetic, `proj(v,d) = dot(v,d)/4`, and a simultaneous update per replay step. It mirrors the empirical velocity response model in the Python source.

```text
f = clamp(f, -.08, .93)
evaluate FK and its derivative at f
tc = mean(hip) + 39.21*(.0114 + cx + (cz+.0173)*(pitch+a))
tp = 39.21*(cx + (cz+.0173)*a + cz*pitch)
tf = proj(hip,F) - 39.21*dcz
tb = proj(hip,S) + 39.21*z*b
ty = proj(hip,E)
tw = (left+right)/2
tr = (left-right)/2
h = dt/.02
j = .48+.48*f²
coupling = .35+.33*f
n = .082-.11*f+.27*f³
deltaGy = h*(.37*(tp-tc)+.03*tf-.015*tw)
deltaDa = h*(j*tc-.37*tp-.02*tf-coupling*tw)
deltaDf = h*(n*tf-.03*tc+.03*tp+.04*tw)
deltaDb = h*((j-.30)*tb-coupling*tr)
deltaDy = h*n*.46*ty
wheelMean += h*((.6+.65*f)*(tp-tc)+2*tw)
for each pair (pitch,gy), (a,da), (f,df), (b,db), (y,dy)
    position += dt*(rate + .5*deltaRate)
    rate += deltaRate
```

Re-evaluate FK at the resulting f. Call `balance` and compute the VMC law using predicted positions and rates. The gravity term is one quarter of the derivative of total potential energy projected onto fold. The deep-tuck starting hip torques at f = 0.85 are [+6.466, −6.051] Nm per side. The v5 nominal feedforward belongs in the actor wrapper.

```text
e  = ref  - (nom + a + f*F + b*S + y*E)
de = dref - (da + df*F + db*S + dy*E)
common = -39.21*(cx+.0114+(cz+.0173)*(pitch+a))
hip = common + 39.21*dcz*F + 20*e + .85*de
    + F*(25*proj(e,F)+2*proj(de,F))
    + E*(3*roll+.3*gyroX) - S*(24*b+.5*db)
if initial f > .78 and abs(initial pitch) > .09
    hip *= .27+.73*unit(t/.09)
    drive *= .1+.9*unit(t/.09)
wheels = [drive+turn, drive-turn]
```

Limit each stand hip to ±min(23.8, hc(dq)) Nm, each wheel to ±wc(dw) Nm. Keep the motor-side speed envelope active between control ticks. Append the limited command to the predictor and discard the oldest. Enforce calibrated joint ranges ±0.8 rad and monitor front minus rear on each side. Actor targets are clamped to [−1.20,1.10] rad by preserving the pair midpoint. The measured inner guard is (−1.16,1.06) rad.

## Route 2 handoff

After the 1.15 s ramp, require **0.30 continuous seconds** with both filtered angles below 5° magnitude, both measured x/y rates below 0.40 rad/s magnitude, |vEst| < 0.25 m/s and every raw and filtered hip within 0.08 rad of nominal. Reset dwell on any violation. At the switch also require estimated stagger |2(z b + dx y)| < 0.009 m. Use measured attitude and gyro for dwell, preserving the prediction only for the control calculation.

Keep the five most recent genuine actor samples, 20 ms apart. At 200 Hz append every fourth stand tick. The C++ ring below exposes a contiguous oldest-first array when full. `frame` is the 29-element layout above. During stand and blend, infer the preceding action from applied torque and corresponding encoder samples. This inversion approximates the action when a motor has clipped.

```cpp
struct History {
    std::array<float,145> obs{};
    T last{};
    int count=0;
    bool push(std::array<float,29> frame) {
        for (int i=0;i<6;++i) frame[23+i]=float(last[i]);
        std::move(obs.begin()+29,obs.end(),obs.begin());
        for(int i=0;i<29;++i) obs[116+i]=std::clamp(frame[i],-20.f,20.f);
        count=std::min(5,count+1);
        return count==5;
    }
    void applied(T tau,H q,H dq) {
        for(int i=0;i<4;++i)
            last[i]=std::clamp(((tau[i]-ff[i]+2.6*dq[i])/80+q[i]-actorNom[i])/.35,-1.,1.);
        for(int i=4;i<6;++i) last[i]=std::clamp(tau[i]/4.2,-1.,1.);
    }
};
```

At each 50 Hz tick push before recording that tick's command. Start v5 at the first eligible full frame. After blending, store the previous raw normalized actor output for the next observation, matching `self.last = a_raw` in training.

### Route 2 transport and local feedback

Keep LQR and RL transport separate. An LQR message carries **six torques in Nm**. An RL message carries **six normalized action targets**. A 20 ms delay is one RL tick, or four stand ticks at 200 Hz. Use the existing transport latency once per path. Keep both paths running through the blend. Do not queue the blended torque again.

The local DM4310 MIT PD loop uses current joint angles and rates every servo tick. Hold the latest received target between policy updates. The Python equivalent is `actor_torque(received_action, q_now, dq_now, dw_now, dh)`. A computed torque already includes the PD terms. If the motor implements PD internally, send its target and gains once and avoid adding a second PD correction.

The C++ example assumes the transport has already delivered each input. Keep stand authority until the first valid action arrives. Start the 0.20 s blend clock on that servo tick. A missing initial packet must never be treated as a valid zero action.

```cpp
T localBlend(T receivedStandNm, T receivedAction, double elapsed,
             H qNow, H dqNow, W dwNow) {
    const double s = smooth(elapsed/.20);
    const T walk = actorTorque(false,0.,actorNom,qNow,dqNow,dwNow,
                               0.,0.,0.,receivedAction);
    T result{};
    for(int i=0;i<6;++i) {
        double cap = i<4 ? std::min(23.8,hc(dqNow[i])) : wc(dwNow[i-4]);
        double tau = (1-s)*receivedStandNm[i]+s*walk[i];
        result[i] = std::clamp(tau,-cap,cap);
    }
    return result;
}
```

The first sample preserves the current limited stand command. At the end of the blend use the live v5 endpoint and gradually release motion commands. The smoothstep has zero derivative at both ends. Measured torque changes can still arise from motion, limits and new policy targets.

### Active gimbal hold PD during standup, handoff, and RL walk

Leaving the gimbal axes passive (`0 Nm`) lets upper-body pitch sag onto its `+0.482 rad` mechanical stop, outside the `v5` training range `[-0.15, +0.20] rad` and causing immediate post-handoff failure. Run chassis-frame hold PD continuously across standup, blend, and RL walking (`Output.tau_gimbal` when passing `gimbal=(q_yaw, q_pitch, dq_yaw, dq_pitch)` to `step()`):

```cpp
std::array<double, 2> gimbalHoldPd(double qYaw, double qPitch, double dqYaw, double dqPitch, double wz) {
    return {
        std::clamp(-8.0 * qYaw - 0.52 * (dqYaw + 0.7 * wz), -6.65, 6.65),
        std::clamp(-9.0 * qPitch - 0.46 * dqPitch, -3.91, 3.91),
    };
}
```

## Reproduction and scope

From the RL repository root in PowerShell run

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B deploy/standup_modes/_verify_lqr_standup.py
```

MuJoCo 4.0.0 ran **44/44 passing** six-second scenarios on `recovery/urdf_reexport/recovery_0N_springless_v3.xml` at 500 Hz. At 200 Hz the scheduler alternates three and two physics steps per control interval. The delayed trials inject independent Gaussian noise and separate 20 ms observation and action delays. Mass trials adjust base mass at the original inertial centre. Friction trials change both floor and contacting bodies. Full inputs, seeds, calibration and results are in `lqr_standup_verification.json`.

| Worst observed result | Value |
| --- | ---: |
| Falls / solver warnings / inner guard violations | 0 / 0 / 0 |
| Peak chassis origin height | 0.443445 m |
| Final height range | 0.431047–0.440020 m |
| Peak hip / wheel command | 13.864885 / 3.780729 Nm |
| Differential extremes | −1.150000 to +0.713131 rad |
| Latest eligible actor tick | 2.22 s |
| Maximum absolute pitch / roll at handoff | 2.557585° / 0.329334° |
| Maximum absolute wheel stagger at handoff | 12.012 mm |

Closed-chain, floor-contact starts for f = 0.50, 0.70, 0.85 and 0.90 were 0.29179, 0.23833, 0.20538 and 0.19601 m. The symmetric differential is 0.65−2f, so f must stay below 0.905 for the inner guard. A level 0.187 m start was outside this tested range. The regression uses true height and velocity only for setup and evaluation. It checks the ring and first blend endpoint and keeps LQR active through 6 s. It does not establish general recovery from arbitrary postures, ONNX locomotion stability or hardware readiness.

The verifier also checks the four reference angles against the training equilibrium solve, the five actor frames, the inverse action map and the local PD response to changing encoder readings under one held action. Separately, `lqr_onnx_crossover_verification.json` verifies 6/6 full 12 s MuJoCo + `onnxruntime` crossovers using `lqr_standup_controller.py`'s `actor_torque` and `gimbal_hold_pd` (including delayed/noisy `+4°` roll handing off at `2.40 s` and walking at `0.5172 m/s` with `0.195 cm` wheel stagger). The six-second offline suite focuses on standup, ring history, and blend continuity rather than hardware deployment readiness.

## Headless chassis-only mode (`rl_unified_headless` / `lqr_headless`)

For testing the bare 0 N chassis without the `1.92 kg` upper gimbal assembly (`balance_full_vehicle_description/simulation/chassis_only_0N_v6.xml`, total mass `14.0695 kg`, `Ip = 0.231218 kg·m²`):

- **Observation & actuator channels**: Keep the 145-dim actor input schema, fix channels `19..22` (`sin(yaw), cos(yaw), 2*pitch, 0.2*dyaw`) to `[0.0f, 1.0f, 0.0f, 0.0f]`, and command `0.0` on gimbal actuators.
- **Route 1 RL (`modes.rl_unified_headless`)**: Load `recovery/results/stand_flat_0N_v6_headless/actor_best.onnx` with `headless_chassis_only.actor_nom_hips` and `headless_chassis_only.chassis_ff` (`com_offset_rand = ±0.038 m`, `payload_mass_rand = ±1.6 kg`).
- **Route 2 LQR (`modes.lqr_headless`)**: Pass `headless=True` to `LQRStandupController(delay=..., headless=True)` and `WalkHistory(headless=True)` (or use `headless_chassis_only.lqr` tables in C++, substituting `mg4 = 34.5055`, `cx_off = 0.014113`, `cz_off = 0.04120`, `K_HEADLESS`, `FK_HEADLESS`).
- **C++17 headless constants**:

```cpp
inline constexpr H actorNomHeadless{0.4264485633551278, -0.23181598381602894,
                                    0.4264647705100985, -0.23071283760827294};
inline constexpr H ffHeadless{6.907373484692932, -7.860543311407806,
                              7.06245333153565, -8.057183939105686};
```
