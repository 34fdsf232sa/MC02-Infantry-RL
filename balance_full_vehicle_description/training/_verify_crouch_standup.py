"""CPU checks for springless flat crouch starts. Run from any directory."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"

from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import py_compile
from unittest.mock import patch

import mujoco as mj
import numpy as np

from full_vehicle_env import (
    ACT_SYM_IDX, ACT_SYM_SIGN, OBS_SYM_IDX, OBS_SYM_SIGN,
    PRIV_EXTRA_SYM_IDX, PRIV_EXTRA_SYM_SIGN, FullVehicleBalanceBatch,
    FullVehicleDynamics, up_in_body,
)

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "launch_stand_flat_v6.json").read_text())
XML = HERE.parents[1] / CONFIG["model"]


def batch(prob, **changes):
    params = {k: CONFIG[k] for k in asdict(FullVehicleDynamics())}
    params.update(changes, crouch_start_prob=prob)
    return closing(FullVehicleBalanceBatch(XML, num_envs=8, threads=1, seed=0,
                                           tuning=FullVehicleDynamics(**params)))


def check_symmetry(e):
    assert (e.obs_dim, e.frame_dim, e.params.frame_stack, e.priv_dim, e.act_dim) == (145, 29, 5, 156, 6)
    assert e.observe().shape == (8, 145) and e.observe_privileged().shape == (8, 156)
    act = np.random.default_rng(13).uniform(-1., 1., (8, 6))
    np.testing.assert_array_equal(act[:, ACT_SYM_IDX] * ACT_SYM_SIGN, act[:, [2, 3, 0, 1, 5, 4]])
    idx = OBS_SYM_IDX + tuple(145 + i for i in PRIV_EXTRA_SYM_IDX)
    sign = OBS_SYM_SIGN + PRIV_EXTRA_SYM_SIGN
    priv = e.observe_privileged()
    np.testing.assert_array_equal((priv[:, idx] * sign)[:, idx] * sign, priv)

    # Reflect the actual reset pose and encoder offsets about the CAD neutrals.
    e.q[1] = e.q[0]
    e.q[1, 3:7] *= [1, -1, 1, -1]
    offset = e.q[0, e.hq[:4]] - e.nom_hips
    e.q[1, e.hq[:4]] = e.nom_hips + offset[[2, 3, 0, 1]]
    e.q[1, e.gq[0]] *= -1
    e.v[1] = e.v[0]
    e.v[1, :6] *= [1, -1, 1, -1, 1, -1]
    e.v[0, e.hv] = act[0]
    e.v[1, e.hv] = act[0, [2, 3, 0, 1, 5, 4]]
    e.last[:2] = e.v[:2, e.hv]
    e.cmd[1] = e.cmd[0] * [1, -1, 1]
    e.gimbal_target[1] = e.gimbal_target[0] * [-1, 1]
    with patch.object(e, "rng") as rng:
        rng.normal.return_value = 0.
        e.obs_hist[:] = e._compute_raw_frame()[:, None]
    priv = e.observe_privileged()
    err = np.abs(priv[0, idx] * sign - priv[1]).max()
    assert err == 0, err
    print(f"prob={e.params.crouch_start_prob:g} dimensions 145/29x5/156/6, mirror error {err:g}")


def check_bank(e):
    d = mj.MjData(e.m)
    assert e.crouch_bank.shape == (15, e.m.nq)
    assert e.is_crouch_ep.all() and not e.v.any()
    z = e.crouch_bank[:, 2]
    tilt = np.degrees(np.arccos(up_in_body(e.crouch_bank[:, 3:7]) @ e.up0))
    assert np.all((.16 <= z) & (z <= .28)) and tilt.max() < 25
    contacts = []
    for q in e.crouch_bank:
        d.qpos[:] = q
        mj.mj_forward(e.m, d)
        contacts.append(d.ncon)
        assert d.ncon and np.isfinite(q).all() and np.isfinite(d.qacc).all()
        diff = q[e.hq[:4:2]] - q[e.hq[1:4:2]]
        assert np.all((e.params.hip_diff_min <= diff) & (diff <= e.params.hip_diff_max))
    assert (np.diff(z.reshape(5, 3), axis=0) < 0).all()
    for q in e.q:
        d.qpos[:] = q
        mj.mj_forward(e.m, d)
        assert all(c.dist >= -1e-8 for c in d.contact if 0 in e.m.geom_bodyid[c.geom])
    print(f"15 poses, z={z.min():.6f}..{z.max():.6f}, max tilt={tilt.max():.4f} deg, min contacts={min(contacts)}")


def check_mixed(e):
    mask = e.is_crouch_ep.copy()
    assert mask.any() and not mask.all()
    assert not e.cmd[mask].any()
    assert np.all(e.crouch_hip_start[~mask] == e.nom_hips)
    assert np.all(e.crouch_z_start[~mask] == e.z0)
    tau = e._chassis_motor_torques(np.ones((e.n, 6)))
    assert abs(tau[mask, :4]).max() <= 5.000001
    unchanged = [x[mask].copy() for x in (e.state, e.cmd, e.crouch_saved_cmd, e.crouch_hip_start)]
    e.reset(np.flatnonzero(~mask))
    for old, new in zip(unchanged, (e.state, e.cmd, e.crouch_saved_cmd, e.crouch_hip_start)):
        np.testing.assert_array_equal(old, new[mask])
    print("Mixed starts, partial reset and first-frame residual torque bound OK")


def check_ramp(e):
    zero = np.zeros((e.n, 6))
    saved = e.crouch_saved_cmd.copy()
    assert saved.any() and not e.cmd.any()
    heights = [e.q[:, 2].copy()]
    peak = stops = errors = 0
    for i in range(75):
        _, _, _, fail, trunc, _, _, info = e.step(zero)
        stops += int(info["differential_stop"].sum())
        errors += int(info["solver_error"].sum())
        assert not (fail | trunc).any(), (i, fail, stops, errors)
        heights.append(e.q[:, 2].copy())
        peak = max(peak, np.abs(info["motor_torque"][:, :4]).max())
        if i == 0:
            initial = peak
            assert initial < 3.3
        if i < 59:
            assert not e.cmd.any()
        elif i == 59:
            np.testing.assert_array_equal(e.cmd, saved)
            assert not e.crouch_saved_cmd.any()
            e.cmd[:] = 0.  # A subsequent command must survive the one-shot release.
        else:
            assert not e.cmd.any()
    z = np.array(heights)
    dz = np.abs(np.diff(z, axis=0)).max()
    print(f"8 x 75 steps, start={z[0].mean():.6f}, min={z.min():.6f}, end={z[-1].mean():.6f}, "
          f"max={z.max():.6f}, max |dz|={dz:.6f}, initial={initial:.6f}, peak={peak:.6f} Nm, "
          f"guard={stops}, solver={errors}")
    assert z.max() < .47 and peak < 20 and stops == errors == 0
    assert np.all(abs(z[-1] - e.z0) < .015) and dz < .02


def check_grace(e):
    # Inject independent rollout endpoints to isolate each termination path.
    e.reset(np.arange(e.n))
    e.age[1] = 69
    e.age[7] = e.max_steps - 1
    e.is_crouch_ep[4] = False
    endpoints = np.repeat(e.state[:, None], e.nsub, axis=1)
    endpoints[:, :, 0] += e.dt
    endpoints[:, :, 3] = .19
    endpoints[2, :, 4:8] = [np.cos(.4), 0, np.sin(.4), 0]
    endpoints[3, 0, 1 + e.hq[0]] -= 2.
    endpoints[5, :, 3] = 1.1
    endpoints[6, :, 0] = e.state[6, 0]
    endpoints[7, :, 3] = e.z0
    with patch.object(e.pool, "rollout", return_value=(endpoints, None)):
        _, _, _, fail, trunc, _, _, info = e.step(np.zeros((e.n, 6)))
    np.testing.assert_array_equal(fail, [False, True, True, True, True, True, True, False])
    assert info["differential_stop"][3] and info["solver_error"][6]
    assert trunc[7] and info["crouch_success"][7] and info["crouch_done"][7]
    assert not info["crouch_ep_mask"][4] and not info["crouch_done"][4]
    print("Grace boundary, tilt, guard, ordinary low, high, solver, timeout telemetry OK")


if __name__ == "__main__":
    for name in ("full_vehicle_env.py", "train_full_vehicle.py", "_verify_crouch_standup.py"):
        py_compile.compile(str(HERE / name), doraise=True)
    with batch(0.) as env:
        assert not hasattr(env, "crouch_bank")
        check_symmetry(env)
    with batch(1.) as env:
        check_bank(env)
        check_symmetry(env)
        check_grace(env)
    with batch(.35) as env:
        check_mixed(env)
    with batch(1., crouch_fold_min=.85) as env:
        check_ramp(env)
    print("PASS")
