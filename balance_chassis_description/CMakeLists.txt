cmake_minimum_required(VERSION 3.8)

project(balance_chassis_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  launch
  config
  meshes
  rviz
  simulation
  training
  urdf
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS scripts/closed_joint_states.py DESTINATION lib/${PROJECT_NAME} RENAME closed_joint_states)
install(FILES scripts/leg_drive.py DESTINATION lib/${PROJECT_NAME})

ament_package()
