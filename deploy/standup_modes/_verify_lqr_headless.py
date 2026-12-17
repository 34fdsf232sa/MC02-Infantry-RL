"""MuJoCo stand-up verification for headless chassis-only mode (chassis_only_0N_v6.xml).

Suite A: Exact 44 scenarios matching _verify_lqr_standup.py on chassis_only_0N_v6.xml
         (verifies zero falls, zero guards, zero warnings, safe actuator/height bounds, and handoff).
Suite B: Standalone COM-offset robustness sweep (dx=-35..+35 mm, dy=-15..+15 mm at 50 Hz, 20 ms delay + noise).
"""

from collections import deque
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import lqr_standup_controller as ctrl
import _verify_lqr_standup as vs

ROOT = Path(__file__).resolve().parents[2]
XML = ROOT / "balance_full_vehicle_description/simulation/chassis_only_0N_v6.xml"
m = mj.MjModel.from_xml_path(str(XML))
d = mj.MjData(m)
q = m.jnt_qposadr[m.actuator_trnid[:, 0]]
v = m.jnt_dofadr[m.actuator_trnid[:, 0]]
base = m.body("base_link").id
w = [m.body(s + "_wheel").id for s in ("left", "right")]
mass0 = m.body_mass[base]
ipos0 = m.body_ipos[base].copy()


def pose(df, offset=0.0, pitch=0.0, roll=0.0):
    mj.mj_resetDataKeyframe(m, d, 0)
    d.qpos[q[:4]] = ctrl.NOM + ctrl.FOLD * df
    d.qpos[q[0]] += offset
    for k in (0, 7):
        i = np.array([8, 10, 11, 13]) + k

        def residual(ps):
            d.qpos[i] = ps
            mj.mj_forward(m, d)
            return d.efc_pos[6:12].copy() if k else d.efc_pos[:6].copy()

        r = least_squares(residual, np.array([1, 1, -1, -1]) * (0.54 - 1.55 * df), gtol=1e-13)
        assert np.linalg.norm(residual(r.x)) < 1e-7
    d.qpos[3:7] = np.roll(Rotation.from_euler("xyz", [roll, pitch, 0], degrees=True).as_quat(), 1)
    mj.mj_forward(m, d)
    d.qpos[2] += 0.075 - min(d.xpos[w, 2])
    mj.mj_forward(m, d)
    if d.ncon:
        d.qpos[2] -= min(0.0, min(d.contact.dist))
    mj.mj_forward(m, d)


def run(df=0.85, hz=50, pitch=0, roll=0, mass=0, com_dx=0.0, com_dy=0.0, mu=0.85, offset=0.0, yaw=0.0, delay=0.0, noise=False, seed=101, require_handoff=True):
    params = dict(df=df, hz=hz, pitch=pitch, roll=roll, mass=mass, com_dx=com_dx, com_dy=com_dy, mu=mu, offset=offset, yaw=yaw, delay=delay, noise=noise, seed=seed)
    m.body_mass[base] = mass0 + mass
    m.body_ipos[base] = ipos0 + np.array([com_dx, com_dy, 0.0])
    mj.mj_setConst(m, d)
    m.geom_friction[:, 0] = mu
    pose(df, offset, pitch, roll)
    d.qvel[5] = yaw
    rng = np.random.default_rng(seed)
    c = ctrl.LQRStandupController(delay=delay, headless=True)
    history = ctrl.WalkHistory(headless=True)
    obs, actions = deque(), deque()
    lag = round(delay * hz)
    t0 = d.qpos[2]
    top, bottom, peak = t0, t0, np.zeros(6)
    hand = None
    min_up = 1.0
    tail = []
    low = min(d.qpos[q[:4:2]] - d.qpos[q[1:4:2]])
    high = max(d.qpos[q[:4:2]] - d.qpos[q[1:4:2]])
    violations = 0
    max_speed = np.zeros(6)
    top_vz = 0.0
    controller_ticks = 0
    tau = np.zeros(6)
    for i in range(3000):
        if (i * hz) // 500 != ((i - 1) * hz) // 500:
            mj.mj_kinematics(m, d)
            up = d.xmat[base, 6:].copy()
            inp = [up, d.qvel[3:6].copy(), d.qpos[q[:4]], d.qvel[v[:4]], d.qvel[v[4:6]]]
            if noise:
                for val, std in zip(inp, [0.02, 0.05, 0.02, 0.15, 0.15]):
                    val += rng.normal(0, std, val.shape)
            obs.append(inp)
            sample = obs.popleft() if len(obs) > lag else obs[0]
            out = c.step(*sample, 1 / hz)
            assert np.allclose(out.tau_gimbal, 0.0)
            controller_ticks += 1
            if i % 10 == 0:
                stack = history.push(*sample)
            actions.append(out.tau_chassis)
            if len(actions) > lag:
                tau = actions.popleft()
            if hand is None and out.ready_for_rl_walk and i % 10 == 0:
                assert stack.shape == (145,) and np.isfinite(stack).all()
                np.testing.assert_allclose(stack[-29:][9:13], sample[2] - ctrl.ACTOR_NOM_HEADLESS, atol=1e-7)
                np.testing.assert_allclose(stack[-29:][19:23], [0.0, 1.0, 0.0, 0.0], atol=1e-7)
                np.testing.assert_allclose(ctrl.blend_walk(out.tau_chassis, -out.tau_chassis, 0, *sample[3:]), out.tau_chassis)
                hand = dict(
                    time_s=i / 500,
                    z_m=float(d.qpos[2]),
                    pitch_deg=float(np.degrees(np.arcsin(-d.xmat[base, 6]))),
                    roll_deg=float(np.degrees(np.arctan2(*d.xmat[base, 7:9]))),
                    stagger_m=float((d.xpos[w[0]] - d.xpos[w[1]]) @ d.xmat[base, ::3]),
                    v_est_m_s=float(out.v_est),
                    L0_est_m=float(out.L0_est),
                )
        d.ctrl[:6] = ctrl.limits(tau, d.qvel[v[:4]], d.qvel[v[4:6]])
        d.ctrl[6:] = 0.0
        if i % 10 == 0:
            history.record_applied(d.ctrl[:6], inp[2], inp[3])
        mj.mj_step(m, d)
        max_speed = np.maximum(max_speed, abs(d.qvel[v[:6]]))
        top_vz = max(top_vz, d.qvel[2])
        min_up = min(min_up, d.xmat[base, 8])
        if i >= 2500:
            tail.append(d.qpos[2])
        diff = d.qpos[q[:4:2]] - d.qpos[q[1:4:2]]
        low, high = min(low, *diff), max(high, *diff)
        top, bottom = max(top, d.qpos[2]), min(bottom, d.qpos[2])
        peak = np.maximum(peak, abs(tau))
        violations += int(np.any((diff <= -1.16) | (diff >= 1.06)))
    warn = int(sum(d.warning.number))
    checks = dict(
        full_duration=abs(d.time - 6) < 1e-8 and controller_ticks == hz * 6,
        solver=warn == 0 and np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all(),
        no_fall=min_up > np.cos(np.pi / 4) and bottom > 0.15,
        guard=violations == 0 and low > -1.16 and high < 1.06,
        no_catapult=top < 0.475,
        motors=max(peak[:4]) < 24 and max(peak[4:]) <= 4.2 and max(max_speed[:4]) < 23.0383 and max(max_speed[4:]) < 61.35,
        final_height=min(tail) >= 0.415 and max(tail) <= 0.457,
    )
    if require_handoff:
        checks["handoff"] = hand is not None and abs(hand["pitch_deg"]) < 5 and abs(hand["roll_deg"]) < 5 and abs(hand["stagger_m"]) < 0.015 and 0.417 <= hand["z_m"] <= 0.457
    return dict(
        inputs=params,
        passed=all(checks.values()),
        failures=[k for k, v_ in checks.items() if not v_],
        control_ticks=controller_ticks,
        start_z_m=float(t0),
        min_z_m=float(bottom),
        max_z_m=float(top),
        final_z_m=float(d.qpos[2]),
        last_second_z_range_m=[float(min(tail)), float(max(tail))],
        min_up_z=float(min_up),
        hip_diff_range_rad=[float(low), float(high)],
        guard_violations=violations,
        warnings=warn,
        peak_hip_nm=float(max(peak[:4])),
        peak_whl_nm=float(max(peak[4:])),
        handoff=hand,
    )


if __name__ == "__main__":
    assert abs(m.body_mass.sum() - ctrl.HEADLESS_MASS) < 1e-6

    suite_a = [run(**spec, require_handoff=True) for spec in vs.scenarios()]
    suite_b_specs = [dict(df=0.85, hz=50, com_dx=dx_mm / 1000.0, delay=0.020, noise=True) for dx_mm in (-35, -25, -15, 0, 15, 25, 35)] + [
        dict(df=0.85, hz=50, com_dy=dy_mm / 1000.0, delay=0.020, noise=True) for dy_mm in (-15, -10, 10, 15)
    ]
    suite_b = [run(**spec, require_handoff=False) for spec in suite_b_specs]

    def summarize(res):
        handoffs = [r["handoff"] for r in res if r["handoff"]]
        return dict(
            cases=len(res),
            passed=sum(r["passed"] for r in res),
            handoff_count=len(handoffs),
            handoff_le_2_5s=sum(1 for h in handoffs if h["time_s"] <= 2.5),
            max_z_m=max(r["max_z_m"] for r in res),
            final_z_range_m=[min(r["final_z_m"] for r in res), max(r["final_z_m"] for r in res)],
            min_up_z=min(r["min_up_z"] for r in res),
            peak_hip_nm=max(r["peak_hip_nm"] for r in res),
            peak_whl_nm=max(r["peak_whl_nm"] for r in res),
            warnings=sum(r["warnings"] for r in res),
            guard_violations=sum(r["guard_violations"] for r in res),
            falls=sum("no_fall" in r["failures"] for r in res),
            max_abs_time_s=max((abs(h["time_s"]) for h in handoffs), default=None),
            max_abs_pitch_deg=max((abs(h["pitch_deg"]) for h in handoffs), default=None),
            max_abs_roll_deg=max((abs(h["roll_deg"]) for h in handoffs), default=None),
            max_abs_stagger_m=max((abs(h["stagger_m"]) for h in handoffs), default=None),
        )

    summary = dict(suite_a=summarize(suite_a), suite_b=summarize(suite_b))
    report = dict(
        summary=summary,
        model=str(XML.relative_to(ROOT).as_posix()),
        sha256=sha256(XML.read_bytes()).hexdigest(),
        mujoco=mj.__version__,
        headless_mass_kg=ctrl.HEADLESS_MASS,
        headless_pend_mass_kg=ctrl.HEADLESS_PEND_MASS,
        headless_Ip_kg_m2=ctrl.HEADLESS_IP,
        actor_nom_headless=ctrl.ACTOR_NOM_HEADLESS.tolist(),
        ff_headless=ctrl.FF_HEADLESS.tolist(),
        suite_a_results=suite_a,
        suite_b_com_sweep=suite_b,
    )
    Path(__file__).with_name("lqr_headless_verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    assert summary["suite_a"]["passed"] == summary["suite_a"]["cases"], f"Suite A failed: {summary['suite_a']}"
    assert summary["suite_b"]["passed"] == summary["suite_b"]["cases"], f"Suite B failed: {summary['suite_b']}"
