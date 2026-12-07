from launch import LaunchDescription
from launch.substitutions import FileContent, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare('balance_chassis_description')
    urdf = PathJoinSubstitution([share, 'urdf', 'balance_chassis.urdf'])
    sliders = PathJoinSubstitution([share, 'config', 'drive_sliders.urdf'])
    rviz = PathJoinSubstitution([share, 'rviz', 'display.rviz'])
    return LaunchDescription([
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': ParameterValue(FileContent(urdf), value_type=str)}]),
        Node(package='joint_state_publisher_gui', executable='joint_state_publisher_gui',
             arguments=[sliders], parameters=[{'rate': 30}],
             remappings=[('joint_states', 'drive_joint_states'), ('robot_description', 'drive_description')]),
        Node(package='balance_chassis_description', executable='closed_joint_states'),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz]),
    ])