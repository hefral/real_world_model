cmake_minimum_required(VERSION 3.10)
project(dofbot_rt_deploy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -Wall -Wextra")

add_library(dofbot_rt_core STATIC
  src/kinematics.cpp
  src/mlp_policy.cpp
  src/obs_builder.cpp
  src/safety_guard.cpp
  src/i2c_driver.cpp
  src/trajectory_logger.cpp
)

target_include_directories(dofbot_rt_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

find_package(Threads REQUIRED)
target_link_libraries(dofbot_rt_core PUBLIC Threads::Threads)

add_executable(verify_replay src/main_verify_replay.cpp)
target_link_libraries(verify_replay PRIVATE dofbot_rt_core)

add_executable(bench_loop src/main_bench_loop.cpp)
target_link_libraries(bench_loop PRIVATE dofbot_rt_core)

add_executable(rl_runner src/main_rl_runner.cpp)
target_link_libraries(rl_runner PRIVATE dofbot_rt_core)

add_executable(diag_s5 src/main_diag_s5.cpp)
target_link_libraries(diag_s5 PRIVATE dofbot_rt_core)
