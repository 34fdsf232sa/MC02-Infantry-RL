"""Small CPU regression checks for flat tracking and per-episode wheel dynamics."""
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from full_vehicle_env import (
    ACT_SYM_IDX, ACT_SYM_SIGN, OBS_SYM_IDX, OBS_SYM_SIGN,
    PRIV_EXTRA_SYM_IDX, PRIV_EXTRA_SYM_SIGN, FullVehicleBalanceBatch,
)

XML = Path(__file__).resolve().parents[2] / "recovery/urdf_reexport/recovery_0N_springless_v3.xml"
IDS = np.arange(4)


def batch():
    return closing(FullVehicleBalanceBatch(XML, num_envs=4, threads=1, seed=93))


def check_symmetry(e):
    assert (e.frame_dim, e.obs_dim, e.priv_dim, e.act_dim) == (29, 145, 156, 6)
    obs, priv = e.observe(), e.observe_privileged()
    assert obs.shape == (4, 145) and priv.shape == (4, 156)
    act = np.random.default_rng(17).uniform(-1., 1., (4, 6))
    priv_idx = OBS_SYM_IDX + tuple(145 + i for i in PRIV_EXTRA_SYM_IDX)
    worst = 0.
    for x, idx, sign in ((obs, OBS_SYM_IDX, OBS_SYM_SIGN),
                         (priv, priv_idx, OBS_SYM_SIGN + PRIV_EXTRA_SYM_SIGN),
                         (act, ACT_SYM_IDX, ACT_SYM_SIGN)):
        mirrored = x[:, idx] * sign
        worst = max(worst, np.abs(mirrored[:, idx] * sign - x).max())
    assert worst < 1e-5

    # Independent mirrored states, with noise suppressed and hips measured
    # relative to their respective CAD neutrals as in the observation.
    e.state[:] = e.initial
    e.q[0, 3:7] = np.array([.9, .1, .2, .3]) / np.sqrt(.95)
    e.q[1, 3:7] = e.q[0, 3:7] * [1, -1, 1, -1]
    e.v[0, :6] = [.3, .2, .1, .7, .5, .9]
    e.v[1, :6] = e.v[0, :6] * [1, -1, 1, -1, 1, -1]
    e.cmd[:2] = [[.3, .4, .02], [.3, -.4, .02]]
    e.gimbal_target[:2] = [[.4, .2], [-.4, .2]]
    e.q[:2, e.gq] = [[.1, .2], [-.1, .2]]
    e.v[:2, e.gv] = [[.7, .3], [-.7, .3]]
    e.last[:2] = [act[0], act[0, [2, 3, 0, 1, 5, 4]]]
    e.q[:2, e.hq[:4]] += e.last[:2, :4] * .1
    e.v[:2, e.hv] = e.last[:2] * 2.
    with patch.object(e, "rng") as rng:
        rng.normal.return_value = 0.
        e.obs_hist[:] = e._compute_raw_frame()[:, None]
    priv = e.observe_privileged()
    err = np.abs(priv[0, priv_idx] * (OBS_SYM_SIGN + PRIV_EXTRA_SYM_SIGN) - priv[1]).max()
    assert err < 1e-5
    print(f"Shapes OK, mirror max error {max(err, worst):.3g}")


def check_rewards(e):
    # Start with a real rollout. Rotating both hips of each leg together
    # preserves the closed linkage and gives opposite fore-aft displacements.
    e.state[:] = e.initial
    e.act_delay[:] = e.cmd[:] = e.payload_fz[:] = e.gimbal_target[:] = 0.
    e.motor_scale[:] = e.kp_scale[:] = e.kd_scale[:] = 1.
    angle = np.arcsin(.075 / (e.z0 - .075))
    offsets = angle * np.array([0., 1., 0., -1.])[:, None] * [-1, -1, 1, 1]
    e.q[:, e.hq[:4]] += offsets
    e.v[2, 5] = .1
    goal = np.array([0., .15, 0., -.15])
    e.q[:, 3:7] = [np.cos(.6), 0., 0., np.sin(.6)]
    np.testing.assert_allclose(e._wheel_stagger(IDS), goal, atol=1e-8)
    e.q[:, 3:7] = [1., 0., 0., 0.]
    action = np.zeros((4, 6))
    action[:, :4] = offsets / e.params.hip_span
    action[2, 4:] = [.8, -.8] / e.torque_cap[4:]
    _, _, r, fail, trunc, _, _, info = e.step(action)
    assert not (fail | trunc).any()
    assert r[0] - max(r[1], r[3]) > .05 and r[0] - r[2] > .02
    np.testing.assert_allclose(info["motor_torque"][2, 4:], [.8, -.8])
    print(f"MuJoCo step reward drops, stagger {r[0]-r[1]:.6f}, yaw and torque {r[0]-r[2]:.6f}")

    # Freeze rollout endpoints to isolate the reward in step() from transient
    # accelerations. Use real wheel kinematics at a nonzero chassis heading.
    e.reset(IDS)
    e.state[:] = e.initial
    e.cmd[:] = 0.
    e.act_delay[:] = 0
    e.motor_scale[:] = 1.
    e.q[:, 3:7] = [np.cos(.6), 0., 0., np.sin(.6)]
    e.q[:, e.hq[2:4]] = e.q[:, e.hq[:2]]
    # The two CAD shins have slightly different zero offsets. Center the
    # reference and solve for exactly 15 cm stagger in both directions.
    shin = e.m.joint("right_shin_joint").qposadr[0]
    e.q[:, e.hq[:4]] += (goal / .15)[:, None] * [-.2, -.2, .2, .2]
    for _ in range(6):
        dx = e._wheel_stagger(IDS)
        e.q[:, shin] += 1e-6
        slope = (e._wheel_stagger(IDS) - dx) / 1e-6
        e.q[:, shin] += (goal - dx) / slope - 1e-6
    np.testing.assert_allclose(e._wheel_stagger(IDS), goal, atol=1e-10)
    hip = e.q[:, e.hq[:2]] - e.q[:, e.hq[2:4]]
    assert (hip[0] == 0).all() and (abs(hip[1]) > .35).all()
    e.v[2, 5] = .10
    endpoints = np.repeat(e.state[:, None], e.nsub, axis=1)
    endpoints[:, :, 0] += e.dt
    e.state[:] = e.initial
    action[:, :4] = 0.
    with patch.object(e.pool, "rollout", return_value=(endpoints, None)):
        _, _, r, fail, trunc, _, _, info = e.step(action)
    assert not (fail | trunc).any()
    np.testing.assert_allclose(info["motor_torque"][2, 4:], [.8, -.8])
    np.testing.assert_allclose(info["wz_err"], [0, 0, .1, 0])
    scissor, drift = r[0] - r[1], r[0] - r[2]
    assert scissor > .05 and drift > .02
    np.testing.assert_allclose(scissor, .20 * .4**2 + 1.5 * .15**2, atol=1e-6)
    np.testing.assert_allclose(r[1], r[3], atol=1e-6)
    print(f"Controlled reward drops, stagger {scissor:.6f}, yaw and torque {drift:.6f}")

    e.state[:] = e.state[1]
    zeros = np.zeros(4, dtype=bool)
    tau = np.zeros((4, 2))
    e.zone_idx[:] = [4, 2, 1, 0]
    penalty = e._straight_penalty(IDS == 0, IDS == 2, zeros, tau)
    np.testing.assert_allclose(penalty, [0, 0, 0, scissor], atol=1e-6)
    e.zone_idx[:] = 0
    e.cmd[:, 1] = [0., .15, .25, -.25]
    penalty = e._straight_penalty(zeros, zeros, zeros, tau)
    np.testing.assert_allclose(penalty, [scissor, scissor / 2, 0., 0.], atol=1e-6)
    e.state[:] = e.initial
    e.cmd[:, 0] = .5
    e.cmd[:, 1] = [0., -.049, .05, -.05]
    tau[:] = [.8, -.8]
    penalty = e._straight_penalty(zeros, zeros, np.full(4, .1), tau)
    np.testing.assert_allclose(penalty, [.0178, .0178, 0., 0.], atol=1e-6)


def parameters(e):
    wheel = e.hv[4:]
    return np.array([np.r_[m.geom_friction[e._friction_geoms, 0], m.dof_damping[wheel],
                           m.dof_frictionloss[wheel], m.dof_armature[wheel]] for m in e._models])


def check_dynamics():
    with batch() as e, batch() as other:
        nominal = parameters(e)
        np.testing.assert_array_equal(nominal[0], [.85] * 3 + [.005] * 2 + [.1] * 2 + [.0045] * 2)
        action = np.random.default_rng(7).uniform(-.1, .1, (4, 6))
        for _ in range(3):
            for env in (e, other):
                env.set_dr_scale(0.)
                env.reset(IDS)
                np.testing.assert_array_equal(parameters(env), nominal)
            for _ in range(4):
                a, b = e.step(action), other.step(action)
                for x, y in zip(a[:-1], b[:-1]):
                    np.testing.assert_array_equal(x, y)
                for name in a[-1]:
                    np.testing.assert_array_equal(a[-1][name], b[-1][name])

        e.set_dr_scale(1.)
        other.set_dr_scale(.5)
        samples = []
        for _ in range(16):
            e.reset(IDS)
            other.reset(IDS)
            samples.append(parameters(e))
            np.testing.assert_allclose(parameters(other), .5 * (nominal + samples[-1]))
        values = np.vstack(samples)
        assert (np.ptp(values, axis=0) > 0).all()
        p = e.params
        floor, left, right = values[:, :3].T
        assert values[:, :3].min() >= p.sliding_friction_min
        assert values[:, :3].max() <= p.sliding_friction_max
        np.testing.assert_allclose((left + right) / 2, floor)
        diff = (left - right) / (2 * floor)
        assert diff.min() < 0 < diff.max() and abs(diff).max() <= p.wheel_friction_imbalance
        ratios = (values[:, 3:] / nominal[0, 3:]).reshape(-1, 3, 2)
        lo, hi = np.array(p.wheel_dof_ranges()).T
        assert (ratios >= lo[:, None]).all() and (ratios <= hi[:, None]).all()
        assert (ratios[:, :, 0] != ratios[:, :, 1]).any(axis=0).all()

        # Confirm both coefficients reach actual contacts, including the low side.
        for m in e._models:
            d = mj.MjData(m)
            d.qpos[:] = e.initial[1:1 + m.nq]
            d.qpos[2] -= .001
            mj.mj_forward(m, d)
            for geoms in e._wheel_geoms:
                g = geoms[0]
                contacts = [c.friction[0] for c in d.contact if g in c.geom]
                assert contacts and np.allclose(contacts, m.geom_friction[g, 0])
        e.set_dr_scale(0.)
        e.reset(IDS[:2])
        np.testing.assert_array_equal(parameters(e), np.vstack((nominal[:2], samples[-1][2:])))
        e.state[:] = e.initial
        e.act_delay[:] = e.cmd[:] = e.payload_fz[:] = e.com_torque[:] = e.gimbal_target[:] = 0.
        e.motor_scale[:] = e.kp_scale[:] = e.kd_scale[:] = 1.
        e.hip_zero_off[:] = 0.
        e.step(np.tile([0., 0., 0., 0., .2, .2], (4, 1)))
        np.testing.assert_array_equal(e.state[0], e.state[1])
        assert not np.allclose(e.state[2], e.state[3])
        e.reset(IDS)
        np.testing.assert_array_equal(parameters(e), nominal)
        print("Seed replay, DR bounds, interpolation, tire contacts and partial resets OK")


if __name__ == "__main__":
    with batch() as env:
        check_symmetry(env)
        env.reset(IDS)
        check_rewards(env)
    check_dynamics()
