cmake_minimum_required(VERSION 3.8)
project(balance_full_vehicle_description)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config meshes meshes_visual scripts simulation training urdf
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
