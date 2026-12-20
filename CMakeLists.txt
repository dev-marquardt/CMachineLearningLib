cmake_minimum_required(VERSION 3.21)
project(CMachineLearningLib C)

set(CMAKE_C_STANDARD 11)

add_library(CMachineLearningLib STATIC
        mathFunctions.c
        mathFunctions.h
        Model.c
        Model.h
        Model_IO.c
        Model_IO.h
        RawDataInput.c
        RawDataInput.h
        VisionLayers.h
        VisionLayers.c
)

# Allows any project linking this library to use #include "Model.h" directly
target_include_directories(CMachineLearningLib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Links the math library automatically on Linux
if(UNIX AND NOT APPLE)
    target_link_libraries(CMachineLearningLib PUBLIC m)
endif()