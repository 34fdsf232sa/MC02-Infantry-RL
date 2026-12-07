"""Planar wheel-leg linkage from CAD shaft locations, angles in radians, points in m.

Coordinates are (CAD Y, CAD Z). Positive angles rotate about +CAD X = +ROS Y.
Serial positions are [hip=thigh relative to frame, knee=shin relative to thigh].
Independent driver positions are [front=secondary crank, rear=thigh crank].
The stand pose is the zero of all angles. Ratios are signed sprocket output / motor
rotation for each of [front, rear]. These floating point arrays support leading
batch dimensions. Set direction signs separately when a hardware calibration exists.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np


def _rot(v, angle):
    x, y = np.moveaxis(np.asarray(v), -1, 0)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((c*x-s*y, s*x+c*y), axis=-1)


def _perp(v):
    return np.stack((-v[..., 1], v[..., 0]), axis=-1)


def _cross(v, w):
    return v[...,0]*w[...,1]-v[...,1]*w[...,0]


def _dot(v, w):
    return np.sum(v*w, axis=-1)


def _between(reference, current):
    return np.arctan2(_cross(reference,current), _dot(reference,current))


def _intersect(p1, r1, p2, r2, branch):
    d=p2-p1
    distance=np.linalg.norm(d,axis=-1)
    if np.any(distance<1e-9):
        raise ValueError('Coincident driver pins. The closed chain is singular.')
    direction=d/distance[...,None]
    a=(r1*r1-r2*r2+distance*distance)/(2*distance)
    h2=r1*r1-a*a
    if np.any(h2 < -1e-11):
        raise ValueError('Leg pose does not close in the two crank/rod circles.')
    h=np.sqrt(np.maximum(h2,0))
    return p1+a[...,None]*direction+branch*h[...,None]*_perp(direction)


@dataclass
class Leg:
    O: np.ndarray  # Coaxial hip
    A: np.ndarray  # Front crank / two-hole coupler pin
    C: np.ndarray  # Coupler / three-hole rocker pin
    E: np.ndarray  # Thigh / three-hole rocker pin
    K: np.ndarray  # Thigh / shin bearing
    F: np.ndarray  # Three-hole rocker / short tie rod pin
    Q: np.ndarray  # Tie rod / shin pin
    W: np.ndarray  # Wheel
    ratios: np.ndarray  # [front, rear], output crank angle per motor rotation

    @classmethod
    def load(cls, path, side):
        cfg=json.loads(Path(path).read_text(encoding='utf-8'))
        side_data=cfg['side'][side]
        return cls(**{k:np.array(side_data['points_yz_m'][k],float) for k in 'OACEKFQW'},
                   ratios=np.array(side_data['sprocket_output_per_input'],float))

    def pose(self, motor):
        """Map [front,rear] motor increments to shaft points and serial joint angles."""
        crank=np.asarray(motor)*self.ratios
        beta, h=crank[...,0], crank[...,1]
        A=self.O+_rot(self.A-self.O,beta)
        E=self.O+_rot(self.E-self.O,h)
        r1=np.linalg.norm(self.C-self.E); r2=np.linalg.norm(self.C-self.A)
        branch=np.sign(_cross(self.A-self.E,self.C-self.E))
        C=_intersect(E,r1,A,r2,branch)
        g=_between(self.C-self.E,C-E)
        K=self.O+_rot(self.K-self.O,h)
        F=E+_rot(self.F-self.E,g)
        Q=K+_rot(self.Q-self.K,g)
        W=K+_rot(self.W-self.K,g)
        points={'O':self.O,'A':A,'C':C,'E':E,'K':K,'F':F,'Q':Q,'W':W}
        return points, np.stack((h, np.arctan2(np.sin(g-h),np.cos(g-h))),axis=-1)

    def all_tree_angles(self, motor, wheel=0.):
        """URDF tree increments. Sending these joint states closes both open cuts.

        wheel is relative to the shin. All angles are about +ROS Y. Scalar
        or broadcastable front/rear and wheel inputs are supported.
        """
        crank=np.asarray(motor)*self.ratios
        P,q=self.pose(motor)
        h,k=q[...,0],q[...,1];b=crank[...,0]
        t=_between(self.C-self.A,P['C']-P['A'])
        return {'thigh':h,'shin':k,'wheel':np.broadcast_to(wheel,h.shape),
                'front_crank':b,'two_hole_coupler':t-b,
                'three_hole_rocker':k,'upper_tie':-k}
    def inverse(self,joint):
        """Map [hip,knee] back to [front,rear] on the assembly's stand branch."""
        h,k=np.moveaxis(np.asarray(joint),-1,0);g=h+k
        E=self.O+_rot(self.E-self.O,h)
        C=E+_rot(self.C-self.E,g)
        branch=np.sign(_cross(self.C-self.O,self.A-self.O))
        A=_intersect(self.O,np.linalg.norm(self.A-self.O),C,np.linalg.norm(self.A-self.C),branch)
        b=_between(self.A-self.O,A-self.O)
        return np.stack((b,h),axis=-1)/self.ratios

    def jacobian(self,motor):
        """dq/dm. Rates: qdot=J*mdot. Virtual work: tau_m=J^T*tau_q."""
        P,_=self.pose(motor)
        oa,oe=P['A']-self.O,P['E']-self.O
        u,v=P['C']-P['A'],P['C']-P['E']
        divisor=_dot(u,_perp(v))
        if np.any(np.abs(divisor)<1e-10):
            raise ValueError('Rocker linkage has reached a kinematic singularity.')
        d_beta=_dot(u,_perp(oa))/divisor
        d_h=-_dot(u,_perp(oe))/divisor
        stack=lambda a,b:np.stack((a,b),axis=-1)
        J=np.stack((stack(np.zeros_like(d_beta),np.ones_like(d_beta)),stack(d_beta,d_h-1.)),axis=-2)
        return J*self.ratios

    def motor_torques_to_joints(self,motor,torques):
        """Map actual actuator shaft torques to serial generalized forces (N m)."""
        J=self.jacobian(motor)
        return np.linalg.solve(J.swapaxes(-1,-2),np.asarray(torques)[...,None])[...,0]

    def motor_rates_from_joints(self,motor,qdot):
        return np.linalg.solve(self.jacobian(motor),np.asarray(qdot)[...,None])[...,0]