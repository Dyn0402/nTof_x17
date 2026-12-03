cmake_minimum_required(VERSION 3.16 FATAL_ERROR)
project(HallG4 CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Geant4 11.4.3 (configure with -DGeant4_DIR=~/Software/geant4-11.4.3/lib/cmake/Geant4)
find_package(Geant4 REQUIRED)
include(${Geant4_USE_FILE})

add_executable(hall_g4 hall_g4.cc)
target_link_libraries(hall_g4 ${Geant4_LIBRARIES})
