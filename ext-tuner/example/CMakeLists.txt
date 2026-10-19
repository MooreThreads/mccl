# Include utility functions
include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/utils.cmake)

# Setup test environment
setup_test_environment()

# Create device and host object libraries
create_device_host_libraries("_tuner")

# Find all C source files in current directory
set(SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/plugin.c
)

foreach(file ${SRC_FILES})
  set_source_files_properties(${file} PROPERTIES LANGUAGE CXX)
  target_sources(device_only_tuner PRIVATE ${file})
  target_sources(host_only_tuner PRIVATE ${file})
endforeach()

# Set include directories
target_include_directories(device_only_tuner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/mccl
)

# Set include directories
target_include_directories(host_only_tuner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/mccl
)

# make temp directory
set(TEMP_DIR "${CMAKE_BINARY_DIR}/temp_tuner/${MCCL_ARCH_KEY}")
if(NOT EXISTS ${TEMP_DIR})
    file(MAKE_DIRECTORY ${TEMP_DIR})
endif()

# merge all device fatbins
set(ALL_DEVICE_FATBIN_TUNER "${TEMP_DIR}/all_in_one_tuner.fatbin")
file(WRITE ${TEMP_DIR}/gen_all_in_one_device.cmake 
"
execute_process(
  COMMAND ${MTCC_LLD} -flavor gnu --no-undefined
  -plugin ${MUSA_LLVMGOLD}
  -plugin-opt=mcpu=${MUSA_PRIMARY_ARCH}
  -plugin-opt=O3
  -error-limit=0
  \${OBJECTS}
  -o ${ALL_DEVICE_FATBIN_TUNER}
)
"
)

message("start all in one")
add_custom_command(
  OUTPUT ${ALL_DEVICE_FATBIN_TUNER}
  COMMAND ${CMAKE_COMMAND} -DOBJECTS="$<TARGET_OBJECTS:device_only_tuner>" 
                           -P ${TEMP_DIR}/gen_all_in_one_device.cmake
  DEPENDS device_only_tuner ${SRC_FILES}
  COMMENT "Linking device objects into one fatbin"
)
message("finish all in one")

# create empty source file and embed device code
set(EMPTY_HOST "${TEMP_DIR}/empty_tuner.cu")
add_custom_command(
  OUTPUT ${EMPTY_HOST}
  COMMAND ${CMAKE_COMMAND} -E touch ${EMPTY_HOST}
  DEPENDS ${ALL_DEVICE_FATBIN_TUNER}
  COMMENT "Creating empty cu source file"
)

add_library(musa_fatbin_tuner OBJECT ${EMPTY_HOST})
set_source_files_properties(${EMPTY_HOST} PROPERTIES LANGUAGE CXX)

set(FATBIN_CLANG_OPTION_TUNER
    "SHELL:-Xclang;-fcuda-include-gpubinary;-Xclang;${ALL_DEVICE_FATBIN_TUNER}"
)
target_compile_options(musa_fatbin_tuner PRIVATE ${KERNEL_FATBIN_FLAGS} ${FATBIN_CLANG_OPTION_TUNER})

add_library(
  mccl-tuner-example SHARED $<TARGET_OBJECTS:host_only_tuner> $<TARGET_OBJECTS:musa_fatbin_tuner>
)

set_target_properties(mccl-tuner-example PROPERTIES
  LINKER_LANGUAGE C
)

# Set output name to match Makefile
set_target_properties(mccl-tuner-example PROPERTIES
    OUTPUT_NAME "mccl-tuner-example"
    PREFIX "lib"
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/test/unit/plugins
)

# Add custom target for clean (equivalent to Makefile clean target)
add_custom_target(clean-tuner-lib
    COMMAND ${CMAKE_COMMAND} -E remove -f ${CMAKE_CURRENT_BINARY_DIR}/libmccl-tuner-example.so
    COMMENT "Cleaning libmccl-tuner-example.so"
)
