cmake_minimum_required(VERSION 3.22)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)
project(RL_car LANGUAGES C ASM)
set(RL_AHRS_LIBRARY "${CMAKE_CURRENT_SOURCE_DIR}/User/Algorithm/AHRS.lib"
  CACHE FILEPATH "Path to the compatible Cortex-M7 hard-float AHRS library")
if(NOT EXISTS "${RL_AHRS_LIBRARY}")
  message(FATAL_ERROR "AHRS library missing. Set -DRL_AHRS_LIBRARY=/absolute/path/to/AHRS.lib")
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS TRUE)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_executable(RL_car)
set_property(TARGET RL_car APPEND PROPERTY LINK_DEPENDS "${CMAKE_SOURCE_DIR}/STM32H723VGTx_FLASH.ld")
add_subdirectory(cmake/stm32cubemx)
target_sources(RL_car PRIVATE
  User/RL/rl_controller.c User/RL/rl_motion_dense.c User/RL/rl_fast_math.c User/RL/board_selftest.c
  User/RL/rl_protocol.c User/RL/rl_car.c User/RL/rl_board.c
  User/RL/rl_can_startup.c User/RL/rl_imu.c User/RL/rl_remote.c User/Hardware/Remote/DT7.c
  User/Hardware/Motor/motor.c User/Hardware/IMU/IMU_updata.c
  User/BSP/Stm32_time.c User/BSP/UART_data_txrx.c
  User/Hardware/LED.c Drivers/Chip/ws2812/ws2812.c
  Drivers/Chip/bmi088/BMI088driver.c
  Drivers/Chip/bmi088/BMI088Middleware.c
  User/Algorithm/AHRS_middleware.c
  User/Algorithm/pid.c
)
target_include_directories(RL_car PRIVATE
  User/RL User/RL/generated User/System User/Algorithm Drivers/Chip/bmi088
  User/Hardware/Motor User/Hardware/IMU User/BSP
  User/Hardware User/Hardware/Remote Drivers/Chip/ws2812
)
target_compile_definitions(RL_car PRIVATE RL_BALANCE_BUILD=1)
set(RL_FIRMWARE_PROFILE "shadow" CACHE STRING "shadow, trial or remote")
if(RL_FIRMWARE_PROFILE STREQUAL "shadow")
  target_compile_definitions(RL_car PRIVATE RL_OUTPUT_ENABLED=0 RL_REMOTE_ENABLED=0)
elseif(RL_FIRMWARE_PROFILE STREQUAL "trial")
  target_compile_definitions(RL_car PRIVATE RL_OUTPUT_ENABLED=1 RL_REMOTE_ENABLED=0)
elseif(RL_FIRMWARE_PROFILE STREQUAL "remote")
  target_compile_definitions(RL_car PRIVATE RL_OUTPUT_ENABLED=1 RL_REMOTE_ENABLED=1)
else()
  message(FATAL_ERROR "Unknown RL_FIRMWARE_PROFILE; use shadow, trial or remote")
endif()

target_compile_options(RL_car PRIVATE -Wall -Wextra -fstack-usage
  $<$<COMPILE_LANGUAGE:C>:-Werror=implicit-function-declaration>)
# Preserve finite-input protection in the policy and board wrapper.
set_source_files_properties(User/RL/rl_controller.c User/RL/rl_motion_dense.c User/RL/rl_fast_math.c User/RL/board_selftest.c
  PROPERTIES COMPILE_OPTIONS "-O2;-fno-fast-math")
target_link_libraries(RL_car stm32cubemx "${RL_AHRS_LIBRARY}" m)
add_custom_command(TARGET RL_car POST_BUILD
  COMMAND ${CMAKE_OBJCOPY} -O ihex $<TARGET_FILE:RL_car> ${CMAKE_BINARY_DIR}/RL_car.hex
  COMMAND ${CMAKE_OBJCOPY} -O binary -S $<TARGET_FILE:RL_car> ${CMAKE_BINARY_DIR}/RL_car.bin)
