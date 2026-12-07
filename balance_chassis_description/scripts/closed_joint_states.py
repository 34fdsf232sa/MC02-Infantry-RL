#!/usr/bin/env python3
"""Expand the six drive angles into all fourteen joints of this chassis URDF.

In ROS, subscribe to `drive_joint_states` and publish `joint_states`.
As a CLI, --angles LF LR RF RR LW RW prints a fully closed JSON joint state.
"""
import argparse
import json
import math
from pathlib import Path

from leg_drive import Leg

PACKAGE = 'balance_chassis_description'
SIDES = ('left', 'right')
DRIVES = ('left_front_hip', 'left_rear_hip', 'right_front_hip', 'right_rear_hip', 'left_wheel', 'right_wheel')
JOINT_SUFFIX = {'thigh': 'rear_hip', 'shin': 'shin_joint', 'wheel': 'wheel', 'front_crank': 'front_hip',
                'two_hole_coupler': 'two_hole_coupler_joint', 'three_hole_rocker': 'three_hole_rocker_joint',
                'upper_tie': 'upper_tie_joint'}


def load_legs(parameter_file=None):
    if not parameter_file:
        parameter_file = Path(__file__).resolve().parent.parent / 'config' / 'leg_drive.json'
    if not Path(parameter_file).is_file():
        from ament_index_python.packages import get_package_share_directory
        parameter_file = Path(get_package_share_directory(PACKAGE)) / 'config' / 'leg_drive.json'
    return {s: Leg.load(parameter_file, s) for s in SIDES}


def expand(legs, drive):
    if any(not math.isfinite(drive[n]) for n in DRIVES):
        raise ValueError('The six drive angles must be finite radians.')
    result = {}
    for side in SIDES:
        motor = [drive[f'{side}_front_hip'], drive[f'{side}_rear_hip']]
        angles = legs[side].all_tree_angles(motor, drive[f'{side}_wheel'])
        for role, suffix in JOINT_SUFFIX.items():
            result[f'{side}_{suffix}'] = float(angles[role])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--angles', type=float, nargs=6, metavar=('LF', 'LR', 'RF', 'RR', 'LW', 'RW'))
    parser.add_argument('--parameters', type=Path, help='override the installed leg_drive.json path')
    args, ros_args = parser.parse_known_args()
    legs = load_legs(args.parameters)
    if args.angles is not None:
        if ros_args:
            parser.error('Unexpected options for --angles')
        result = expand(legs, dict(zip(DRIVES, args.angles)))
        print(json.dumps({'name': list(result), 'position': list(result.values())}))
        return

    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    rclpy.init(args=ros_args)
    node = Node('closed_joint_states')
    publisher = node.create_publisher(JointState, 'joint_states', 10)
    state = {n: 0.0 for n in DRIVES}

    def receive(msg):
        if len(msg.name) != len(msg.position):
            node.get_logger().warning('Drive JointState has different name and position counts.', throttle_duration_sec=2.0)
            return
        candidate = state.copy()
        supplied = False
        for name, value in zip(msg.name, msg.position):
            if name in candidate:
                candidate[name] = value
                supplied = True
        if not supplied:
            return
        try:
            result = expand(legs, candidate)
        except ValueError as exc:
            node.get_logger().warning(str(exc), throttle_duration_sec=2.0)
            return
        out = JointState()
        out.header.stamp = msg.header.stamp
        if not out.header.stamp.sec and not out.header.stamp.nanosec:
            out.header.stamp = node.get_clock().now().to_msg()
        out.name = list(result)
        out.position = list(result.values())
        publisher.publish(out)
        state.update(candidate)

    node.create_subscription(JointState, 'drive_joint_states', receive, 10)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()