# Include utility functions
include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/utils.cmake)

# Setup test environment
setup_test_environment()

# Create device and host object libraries
create_device_host_libraries("_net")

set(SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/plugin.c
)

foreach(file ${SRC_FILES})
  set_source_files_properties(${file} PROPERTIES LANGUAGE CXX)
  target_sources(device_only_net PRIVATE ${file})
  target_sources(host_only_net PRIVATE ${file})
endforeach()

# Set include directories
target_include_directories(device_only_net PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/mccl
)

# Set include directories
target_include_directories(host_only_net PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/mccl
)

# make temp directory
set(TEMP_DIR "${CMAKE_BINARY_DIR}/temp_net/${MCCL_ARCH_KEY}")
if(NOT EXISTS ${TEMP_DIR})
    file(MAKE_DIRECTORY ${TEMP_DIR})
endif()

# merge all device fatbins
set(ALL_DEVICE_FATBIN_NET "${TEMP_DIR}/all_in_one_net.fatbin")
file(WRITE ${TEMP_DIR}/gen_all_in_one_device.cmake 
"
execute_process(
  COMMAND ${MTCC_LLD} -flavor gnu --no-undefined
  -plugin ${MUSA_LLVMGOLD}
  -plugin-opt=mcpu=${MUSA_PRIMARY_ARCH}
  -plugin-opt=O3
  -error-limit=0
  \${OBJECTS}
  -o ${ALL_DEVICE_FATBIN_NET}
)
"
)

message("start all in one")
add_custom_command(
  OUTPUT ${ALL_DEVICE_FATBIN_NET}
  COMMAND ${CMAKE_COMMAND} -DOBJECTS="$<TARGET_OBJECTS:device_only_net>" 
                           -P ${TEMP_DIR}/gen_all_in_one_device.cmake
  DEPENDS device_only_net ${SRC_FILES}
  COMMENT "Linking device objects into one fatbin"
)
message("finish all in one")

# create empty source file and embed device code
set(EMPTY_HOST "${TEMP_DIR}/empty_net.cu")
add_custom_command(
  OUTPUT ${EMPTY_HOST}
  COMMAND ${CMAKE_COMMAND} -E touch ${EMPTY_HOST}
  DEPENDS ${ALL_DEVICE_FATBIN_NET}
  COMMENT "Creating empty cu source file"
)

add_library(musa_fatbin_net OBJECT ${EMPTY_HOST})
set_source_files_properties(${EMPTY_HOST} PROPERTIES LANGUAGE CXX)

set(FATBIN_CLANG_OPTION_NET
    "SHELL:-Xclang;-fcuda-include-gpubinary;-Xclang;${ALL_DEVICE_FATBIN_NET}"
)
target_compile_options(musa_fatbin_net PRIVATE ${KERNEL_FATBIN_FLAGS} ${FATBIN_CLANG_OPTION_NET})

add_library(
  mccl-net-example SHARED $<TARGET_OBJECTS:host_only_net> $<TARGET_OBJECTS:musa_fatbin_net>
)

set_target_properties(mccl-net-example PROPERTIES
  LINKER_LANGUAGE C
)

# Set output name to match Makefile
set_target_properties(mccl-net-example PROPERTIES
    OUTPUT_NAME "mccl-net-example"
    PREFIX "lib"
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/test/unit/plugins
)
