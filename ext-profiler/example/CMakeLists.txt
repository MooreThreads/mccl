# Include utility functions
include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/utils.cmake)

# Setup test environment
setup_test_environment()

# Create device and host object libraries
create_device_host_libraries("_profiler")

# Find all C source files in current directory
set(SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/plugin.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/print_event.cc
)

foreach(file ${SRC_FILES})
  set_source_files_properties(${file} PROPERTIES LANGUAGE CXX)
  target_sources(device_only_profiler PRIVATE ${file})
  target_sources(host_only_profiler PRIVATE ${file})
endforeach()

# Set include directories
target_include_directories(device_only_profiler PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/mccl
    ${MUSAToolkit_INCLUDE_DIRS}
)

# Set include directories
target_include_directories(host_only_profiler PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/mccl
    ${MUSAToolkit_INCLUDE_DIRS}
)

# make temp directory
set(TEMP_DIR "${CMAKE_BINARY_DIR}/temp_profiler/${MCCL_ARCH_KEY}")
if(NOT EXISTS ${TEMP_DIR})
    file(MAKE_DIRECTORY ${TEMP_DIR})
endif()

# merge all device fatbins
set(ALL_DEVICE_FATBIN_PROFILER "${TEMP_DIR}/all_in_one_profiler.fatbin")
file(WRITE ${TEMP_DIR}/gen_all_in_one_device.cmake 
"
execute_process(
  COMMAND ${MTCC_LLD} -flavor gnu --no-undefined
  -plugin ${MUSA_LLVMGOLD}
  -plugin-opt=mcpu=${MUSA_PRIMARY_ARCH}
  -plugin-opt=O3
  -error-limit=0
  \${OBJECTS}
  -o ${ALL_DEVICE_FATBIN_PROFILER}
)
"
)

message("start all in one")
add_custom_command(
  OUTPUT ${ALL_DEVICE_FATBIN_PROFILER}
  COMMAND ${CMAKE_COMMAND} -DOBJECTS="$<TARGET_OBJECTS:device_only_profiler>" 
                           -P ${TEMP_DIR}/gen_all_in_one_device.cmake
  DEPENDS device_only_profiler ${SRC_FILES}
  COMMENT "Linking device objects into one fatbin"
)
message("finish all in one")

# create empty source file and embed device code
set(EMPTY_HOST "${TEMP_DIR}/empty_profiler.cu")
add_custom_command(
  OUTPUT ${EMPTY_HOST}
  COMMAND ${CMAKE_COMMAND} -E touch ${EMPTY_HOST}
  DEPENDS ${ALL_DEVICE_FATBIN_PROFILER}
  COMMENT "Creating empty cu source file"
)

add_library(musa_fatbin_profiler OBJECT ${EMPTY_HOST})
set_source_files_properties(${EMPTY_HOST} PROPERTIES LANGUAGE CXX)

set(FATBIN_CLANG_OPTION_PROFILER
    "SHELL:-Xclang;-fcuda-include-gpubinary;-Xclang;${ALL_DEVICE_FATBIN_PROFILER}"
)
target_compile_options(musa_fatbin_profiler PRIVATE ${KERNEL_FATBIN_FLAGS} ${FATBIN_CLANG_OPTION_PROFILER})

add_library(
  mccl-profiler-example SHARED $<TARGET_OBJECTS:host_only_profiler> $<TARGET_OBJECTS:musa_fatbin_profiler>
)

set_target_properties(mccl-profiler-example PROPERTIES
  LINKER_LANGUAGE C
)

# Set output name to match Makefile
set_target_properties(mccl-profiler-example PROPERTIES
    OUTPUT_NAME "mccl-profiler-example"
    PREFIX "lib"
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)

add_custom_command(TARGET mccl-profiler-example POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/test/unit/plugins
    COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_BINARY_DIR}/lib/libmccl-profiler-example.so ${CMAKE_BINARY_DIR}/test/unit/plugins
)

# Add custom target for clean (equivalent to Makefile clean target)
add_custom_target(clean-profiler-lib
    COMMAND ${CMAKE_COMMAND} -E remove -f ${CMAKE_BINARY_DIR}/lib/libmccl-profiler-example.so
    COMMAND ${CMAKE_COMMAND} -E remove -f ${CMAKE_BINARY_DIR}/test/unit/plugins/libmccl-profiler-example.so
    COMMENT "Cleaning libmccl-profiler-example.so"
)
