"""MuJoCo stand-up regression. Only the sensor tuple crosses into step()."""

import json
import os
import sys
from pathlib import Path
from collections import deque

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import lqr_standup_controller as ctrl

ROOT = Path(__file__).resolve().parents[2]
XML = ROOT / "recovery/urdf_reexport/recovery_0N_springless_v3.xml"
m = mj.MjModel.from_xml_path(str(XML))
d = mj.MjData(m)
q = m.jnt_qposadr[m.actuator_trnid[:, 0]]
v = m.jnt_dofadr[m.actuator_trnid[:, 0]]
base = m.body("base_link").id
w = [m.body(s + "_wheel").id for s in ("left", "right")]
mass0 = m.body_mass[base]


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

        r = least_squares(
            residual, np.array([1, 1, -1, -1]) * (0.54 - 1.55 * df), gtol=1e-13
        )
        assert np.linalg.norm(residual(r.x)) < 1e-7
    d.qpos[3:7] = np.roll(
        Rotation.from_euler("xyz", [roll, pitch, 0], degrees=True).as_quat(), 1
    )
    mj.mj_forward(m, d)
    d.qpos[2] += 0.075 - min(d.xpos[w, 2])
    mj.mj_forward(m, d)
    if d.ncon:
        d.qpos[2] -= min(0.0, min(d.contact.dist))
    mj.mj_forward(m, d)


def run(
    df=0.85,
    hz=50,
    pitch=0,
    roll=0,
    mass=0,
    mu=0.85,
    offset=0.0,
    yaw=0.0,
    delay=0.0,
    noise=False,
    seed=101,
):
    params = locals().copy()
    m.body_mass[base] = mass0 + mass
    mj.mj_setConst(m, d)
    m.geom_friction[:, 0] = mu
    pose(df, offset, pitch, roll)
    d.qvel[5] = yaw
    rng = np.random.default_rng(seed)
    c = ctrl.LQRStandupController(delay=delay)
    history = ctrl.WalkHistory()
    gimbals = deque()
    obs, actions = deque(), deque()
    lag = round(delay * hz)
    t0 = d.qpos[2]
    top, bottom, peak = t0, t0, np.zeros(6)
    hand = None
    min_up = 1.0
    tail = []
    low, high = (
        min(d.qpos[q[:4:2]] - d.qpos[q[1:4:2]]),
        max(d.qpos[q[:4:2]] - d.qpos[q[1:4:2]]),
    )
    violations = 0
    max_speed = np.zeros(6)
    peak_applied = np.zeros(6)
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
            gimbals.append((*d.qpos[q[6:]], d.qvel[v[6]]))
            gimbal = gimbals.popleft() if len(gimbals) > lag else gimbals[0]
            sample = obs.popleft() if len(obs) > lag else obs[0]
            out = c.step(*sample, 1 / hz)
            controller_ticks += 1
            if i % 10 == 0:
                stack = history.push(*sample, gimbal)
            actions.append(out.tau_chassis)
            if len(actions) > lag:
                tau = actions.popleft()
            if hand is None and out.ready_for_rl_walk and i % 10 == 0:
                assert stack.shape == (145,) and np.isfinite(stack).all()
                np.testing.assert_allclose(
                    stack[-29:][9:13], sample[2] - ctrl.ACTOR_NOM, atol=1e-7
                )
                assert out.elapsed_s >= c.ramp_s + 0.30 - 1e-9
                # The live walk endpoint is unknown. Even an opposite
                # endpoint must have zero weight at the instant of switch.
                np.testing.assert_allclose(
                    ctrl.blend_walk(out.tau_chassis, -out.tau_chassis, 0, *sample[3:]),
                    out.tau_chassis,
                )
                hand = dict(
                    time_s=i / 500,
                    z_m=float(d.qpos[2]),
                    pitch_deg=float(np.degrees(np.arcsin(-d.xmat[base, 6]))),
                    roll_deg=float(np.degrees(np.arctan2(*d.xmat[base, 7:9]))),
                    stagger_m=float((d.xpos[w[0]] - d.xpos[w[1]]) @ d.xmat[base, ::3]),
                    v_est_m_s=float(out.v_est),
                    L0_est_m=float(out.L0_est),
                )
        # Physical motor speed derating also applies between updates.
        d.ctrl[:6] = ctrl.limits(tau, d.qvel[v[:4]], d.qvel[v[4:6]])
        if i % 10 == 0:
            # Invert the applied command with its local encoder sample.
            # The policy observation can be one or more packets older.
            history.record_applied(d.ctrl[:6], inp[2], inp[3])
        peak_applied = np.maximum(peak_applied, abs(d.ctrl[:6]))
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
        motors=max(peak[:4]) < 24
        and max(peak[4:]) <= 4.2
        and max(max_speed[:4]) < 23.0383
        and max(max_speed[4:]) < 61.35,
        final_height=min(tail) >= 0.417 and max(tail) <= 0.457,
        ready=hand is not None and hand["time_s"] <= 2.5,
        handoff=hand is not None
        and abs(hand["pitch_deg"]) < 5
        and abs(hand["roll_deg"]) < 5
        and abs(hand["stagger_m"]) < 0.015
        and 0.417 <= hand["z_m"] <= 0.457,
    )
    return dict(
        inputs=params,
        passed=all(checks.values()),
        failures=[key for key, val in checks.items() if not val],
        control_ticks=controller_ticks,
        start_z_m=t0,
        min_z_m=bottom,
        max_z_m=top,
        final_z_m=d.qpos[2],
        last_second_z_range_m=[min(tail), max(tail)],
        max_upward_m_s=top_vz,
        min_up_z=min_up,
        hip_diff_range_rad=[low, high],
        guard_violations=violations,
        warnings=warn,
        peak_hip_nm=max(peak[:4]),
        peak_whl_nm=max(peak[4:]),
        peak_applied_nm=peak_applied.tolist(),
        peak_speed_rad_s=max_speed.tolist(),
        handoff=hand,
    )


def check_actor_contract():
    """Cross-check the actual training reference and a synthetic held action."""
    sys.path.insert(0, str(ROOT / "balance_full_vehicle_description/training"))
    try:
        from full_vehicle_env import springless_equilibrium
    finally:
        sys.path.pop(0)
    ref, ff, _ = springless_equilibrium(m)
    np.testing.assert_allclose(ctrl.ACTOR_NOM, ref.qpos[q[:4]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ctrl.FF, ff, rtol=0, atol=5e-5)
    hist = ctrl.WalkHistory()
    action = np.array([0.02, -0.06, 0.07, -0.03, 0.2, -0.1])
    hips = ctrl.ACTOR_NOM.copy()
    rates = np.zeros(4)
    wheels = np.zeros(2)
    tau = ctrl.actor_torque(action, hips, rates, wheels)
    np.testing.assert_allclose(tau, np.r_[ctrl.FF + 28 * action[:4], 4.2 * action[4:]])
    # Action transport can hold one target while the local encoders change.
    live = ctrl.actor_torque(action, hips + 0.01, rates + 0.1, wheels)
    np.testing.assert_allclose(live[:4] - tau[:4], -1.06)
    hist.record_applied(live, hips + 0.01, rates + 0.1)
    np.testing.assert_allclose(hist.last, action)
    for i in range(5):
        obs = hist.push([0, 0, 1], [0, 0, 0], hips + i * 0.01, rates, wheels, (0, 0, 0))
    frames = obs.reshape(5, 29)
    np.testing.assert_allclose(
        frames[:, 9:13], np.repeat(np.arange(5)[:, None] * 0.01, 4, axis=1)
    )
    np.testing.assert_allclose(frames[:, 23:], np.tile(action, (5, 1)))


def calibrate():
    config = json.loads(
        Path(__file__)
        .with_name("standup_mode_config.json")
        .read_text(encoding="utf-8-sig")
    )
    assert tuple(config["joint_and_actuator_order"]) == ctrl.NAMES
    for key, constants in (("K_ascending", ctrl.K), ("fk_ascending", ctrl.FK)):
        np.testing.assert_array_equal(config["lqr"][key], constants)
    np.testing.assert_array_equal(config["chassis_ff"], ctrl.FF)
    np.testing.assert_array_equal(config["nom_hips"], ctrl.NOM)
    np.testing.assert_array_equal(config["actor_nom_hips"], ctrl.ACTOR_NOM)
    check_actor_contract()
    assert m.opt.timestep == 0.002
    assert tuple(m.actuator(i).name for i in range(m.nu)) == ctrl.NAMES
    assert tuple(m.joint(j).name for j in m.actuator_trnid[:, 0]) == ctrl.NAMES
    np.testing.assert_allclose(m.key_qpos[0, q[:4]], ctrl.NOM)
    np.testing.assert_allclose(
        m.jnt_axis[m.actuator_trnid[:6, 0]], np.tile([0, 1, 0], (6, 1))
    )
    np.testing.assert_allclose(m.actuator_gear[:, 0], 1)
    np.testing.assert_allclose(m.dof_armature[v[4:6]], 0.0045)
    assert m.ntendon == 0 and abs(m.body_mass.sum() - 15.988963) < 1e-6
    np.testing.assert_allclose(ctrl.K, ctrl.synthesize(), atol=1e-8)
    run_data = json.loads(
        (ROOT / "recovery/results/stand_flat_0N_v5/run.json").read_text(
            encoding="utf-8-sig"
        )
    )
    np.testing.assert_allclose(ctrl.FF, run_data["chassis_ff"])
    assert run_data["obs_dim"] == 145
    pose(0.0)
    masses = m.body_mass.copy()
    masses[w] = 0
    com = np.average(d.xipos, axis=0, weights=masses)
    inertia = (
        masses * ((d.xipos[:, [0, 2]] - com[[0, 2]]) ** 2).sum(axis=1)
    ).sum() + sum(
        np.dot(m.body_inertia[i], d.ximat[i, 3:6] ** 2)
        for i in range(1, m.nbody)
        if i not in w
    )
    np.testing.assert_allclose(inertia, 0.34307521, atol=1e-8)
    fs = np.linspace(-0.08, 0.9, 42)
    rows = []
    for fold in fs:
        pose(fold)
        wh = d.xpos[w].mean(axis=0)
        rows.append(
            [d.qpos[8], *(d.qpos[:3] - wh)[[0, 2]], *(d.subtree_com[1] - wh)[[0, 2]]]
        )
    coeff = np.polynomial.polynomial.polyfit(fs, rows, 6).T
    np.testing.assert_allclose(ctrl.FK, coeff, atol=5.1e-6)
    fit = np.polynomial.polynomial.polyval(fs, ctrl.FK.T).T
    error = np.max(abs(fit - rows), axis=0)
    assert np.all(np.diff(fit[:, 2]) < 0) and max(error) < 0.0002
    samples = []
    for fold in [0.0, 0.5, 0.7, 0.85, 0.9]:
        pose(fold)
        out = ctrl.LQRStandupController().step(
            [0, 0, 1], [0, 0, 0], d.qpos[q[:4]], np.zeros(4), np.zeros(2), 0.02
        )
        samples.append(
            dict(
                fold_rad=fold,
                ground_z_m=d.qpos[2],
                L0_est_m=out.L0_est,
                initial_hip_nm=out.tau_chassis[:4].tolist(),
            )
        )
    return dict(
        mass_kg=m.body_mass.sum(),
        Ip_kg_m2=inertia,
        stand_key_z_m=m.key_qpos[0, 2],
        actor_nom_hips=ctrl.ACTOR_NOM.tolist(),
        max_abs_fk_error_by_row=error.tolist(),
        samples=samples,
        K_ascending=ctrl.K.tolist(),
    )


def scenarios():
    for hz in (50, 200):
        for df in (0.5, 0.7, 0.85, 0.9):
            yield dict(df=df, hz=hz)
        for df in (0.7, 0.85):
            for sign in (-1, 1):
                yield dict(df=df, hz=hz, pitch=8 * sign)
                yield dict(df=df, hz=hz, roll=4 * sign)
        yield dict(hz=hz, offset=0.05, yaw=0.45)
        for sign in (-1, 1):
            yield dict(hz=hz, mass=1.2 * sign)
        for mu in (0.50, 1.10):
            yield dict(hz=hz, mu=mu, noise=True, delay=0.020)
    for seed in range(10):
        yield dict(
            df=0.70, noise=True, delay=0.020, seed=seed, mu=0.50 if seed % 2 else 1.10
        )


if __name__ == "__main__":
    from hashlib import sha256

    cal = calibrate()
    results = []
    for spec in scenarios():
        r = run(**spec)
        results.append(r)
        if not r["passed"]:
            print("FAIL", spec, r["failures"], r["handoff"], flush=True)
    handoffs = [r["handoff"] for r in results if r["handoff"]]
    summary = dict(
        cases=len(results),
        passed=sum(r["passed"] for r in results),
        max_z_m=max(r["max_z_m"] for r in results),
        final_z_range_m=[
            min(r["final_z_m"] for r in results),
            max(r["final_z_m"] for r in results),
        ],
        peak_hip_nm=max(r["peak_hip_nm"] for r in results),
        peak_whl_nm=max(r["peak_whl_nm"] for r in results),
        hip_diff_range_rad=[
            min(r["hip_diff_range_rad"][0] for r in results),
            max(r["hip_diff_range_rad"][1] for r in results),
        ],
        warnings=sum(r["warnings"] for r in results),
        guard_violations=sum(r["guard_violations"] for r in results),
        falls=sum("no_fall" in r["failures"] for r in results),
        **{
            "max_abs_" + key: max((abs(h[key]) for h in handoffs), default=None)
            for key in ("time_s", "pitch_deg", "roll_deg", "stagger_m")
        },
    )
    report = dict(
        summary=summary,
        model=str(XML.relative_to(ROOT).as_posix()),
        sha256=sha256(XML.read_bytes()).hexdigest(),
        mujoco=mj.__version__,
        physics_hz=500,
        seconds=6,
        noise_std=dict(gyro=0.05, up=0.02, joint=0.02, velocity=0.15),
        delay_definition="seconds per direction, independent FIFO observation and torque queues",
        handoff_test="Readiness, actor reference and stack, synthetic held action with live PD, and first blend endpoint. LQR continues for six seconds. Passive auxiliary axes. No actor inference.",
        calibration=cal,
        results=results,
    )
    Path(__file__).with_name("lqr_standup_verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    assert len(results) >= 44 and all(r["passed"] for r in results)
