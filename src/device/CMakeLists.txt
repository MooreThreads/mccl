# Include utility functions
include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/utils.cmake)

# Setup test environment
setup_test_environment()

# Create device and host object libraries
create_device_host_libraries("")

execute_process(
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/generate.py ${CMAKE_CURRENT_BINARY_DIR}/gensrc "${ONLY_FUNCS}"
    OUTPUT_VARIABLE files
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
message(STATUS "Generated device files: ${files}")
string(STRIP "${files}" files)
list(TRANSFORM files PREPEND ${CMAKE_CURRENT_BINARY_DIR}/gensrc/)

execute_process(
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/symmetric/generate.py ${CMAKE_CURRENT_BINARY_DIR}/gensrc/symmetric "${ONLY_FUNCS}"
    OUTPUT_VARIABLE symmetric_files
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
message(STATUS "Generated symmetric device files: ${symmetric_files}")
string(STRIP "${symmetric_files}" symmetric_files)
list(FILTER symmetric_files EXCLUDE REGEX "(^|/)rules\\.mk$")
list(TRANSFORM symmetric_files PREPEND ${CMAKE_CURRENT_BINARY_DIR}/gensrc/symmetric/)

# Create custom commands to generate source files with proper dependencies
add_custom_command(
    OUTPUT  ${files}
    BYPRODUCTS ${files}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/generate.py ${CMAKE_CURRENT_BINARY_DIR}/gensrc "${ONLY_FUNCS}"
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate.py
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Generating device source files"
)

add_custom_command(
    OUTPUT  ${symmetric_files}
    BYPRODUCTS ${symmetric_files}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/symmetric/generate.py ${CMAKE_CURRENT_BINARY_DIR}/gensrc/symmetric "${ONLY_FUNCS}"
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/symmetric/generate.py
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Generating symmetric device source files"
)

set(KERNEL_SOURCE
    ${files}
    ${symmetric_files}
    ${CMAKE_CURRENT_SOURCE_DIR}/common.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/onerank.cu
)

foreach(file ${KERNEL_SOURCE})
  set_source_files_properties(${file} PROPERTIES LANGUAGE CXX)
  target_sources(device_only PRIVATE ${file})
  target_sources(host_only PRIVATE ${file})
endforeach()

target_include_directories(device_only PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_BINARY_DIR}/../src/device
    ${CMAKE_BINARY_DIR}/../src/include
    ${CMAKE_BINARY_DIR}/../src/include/plugin
    ${MUSAToolkit_INCLUDE_DIRS}
    ${DOCA_HOME}/include
    ${MUSAToolkit_INCLUDE_DIRS}/cccl
)

target_include_directories(host_only PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_BINARY_DIR}/../src/device
    ${CMAKE_BINARY_DIR}/../src/include
    ${CMAKE_BINARY_DIR}/../src/include/plugin
    ${MUSAToolkit_INCLUDE_DIRS}
    ${DOCA_HOME}/include
    ${MUSAToolkit_INCLUDE_DIRS}/cccl
)

# make temp directory
set(TEMP_DIR "${CMAKE_BINARY_DIR}/temp")
if(NOT EXISTS ${TEMP_DIR})
    file(MAKE_DIRECTORY ${TEMP_DIR})
endif()

# merge all device fatbins
set(ALL_DEVICE_FATBIN "${TEMP_DIR}/all_in_one.fatbin")
file(WRITE ${TEMP_DIR}/gen_all_in_one_device.cmake 
"
execute_process(
  COMMAND ${MTCC_LLD} -flavor gnu --no-undefined
  -plugin /usr/local/musa/lib/LLVMgold.so 
  -plugin-opt=mcpu=${MUSA_ARCHS} 
  -plugin-opt=O3
  -error-limit=0
  \${OBJECTS}
  -o ${ALL_DEVICE_FATBIN}
)
"
)

message("start all in one")
add_custom_command(
  OUTPUT ${ALL_DEVICE_FATBIN}
  COMMAND ${CMAKE_COMMAND} -DOBJECTS="$<TARGET_OBJECTS:device_only>" 
                           -P ${TEMP_DIR}/gen_all_in_one_device.cmake
  DEPENDS device_only ${KERNEL_SOURCE}
  COMMENT "Linking device objects into one fatbin"
)
message("finish all in one")

# create empty source file and embed device code
set(EMPTY_HOST "${TEMP_DIR}/empty.cu")
add_custom_command(
  OUTPUT ${EMPTY_HOST}
  COMMAND ${CMAKE_COMMAND} -E touch ${EMPTY_HOST}
  DEPENDS ${ALL_DEVICE_FATBIN}
  COMMENT "Creating empty cu source file"
)

add_library(musa_fatbin OBJECT ${EMPTY_HOST})
set_source_files_properties(${EMPTY_HOST} PROPERTIES LANGUAGE CXX)

set(FATBIN_CLANG_OPTION
    "SHELL:-Xclang;-fcuda-include-gpubinary;-Xclang;${ALL_DEVICE_FATBIN}"
)
target_compile_options(musa_fatbin PRIVATE ${KERNEL_FATBIN_FLAGS} ${FATBIN_CLANG_OPTION})

add_library(
  mccl_device STATIC $<TARGET_OBJECTS:host_only> $<TARGET_OBJECTS:musa_fatbin>
)

set_target_properties(mccl_device PROPERTIES
            POSITION_INDEPENDENT_CODE ON
    )

add_dependencies(mccl_device mccl_header)
