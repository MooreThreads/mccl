# Include utility functions
include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/utils.cmake)

# Setup test environment
setup_test_environment()

# Create one device object library per target architecture. MUSA emits
# multiple output files when more than one --offload-arch is passed to a
# device-only compile, so each architecture needs its own object set and
# device link step.
set(DEVICE_TARGETS)
foreach(ARCH IN LISTS MUSA_ARCHS)
  string(REPLACE "." "_" ARCH_TARGET "${ARCH}")
  set(DEVICE_TARGET "device_only_${ARCH_TARGET}")
  add_library(${DEVICE_TARGET} OBJECT)
  set_target_properties(${DEVICE_TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_options(${DEVICE_TARGET} PRIVATE ${KERNEL_DEVICE_FLAGS} --offload-arch=${ARCH})
  list(APPEND DEVICE_TARGETS ${DEVICE_TARGET})
endforeach()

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
  foreach(DEVICE_TARGET IN LISTS DEVICE_TARGETS)
    target_sources(${DEVICE_TARGET} PRIVATE ${file})
  endforeach()
endforeach()

set(DEVICE_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_SOURCE_DIR}/src/device
    ${CMAKE_SOURCE_DIR}/src/include
    ${CMAKE_SOURCE_DIR}/src/include/plugin
    ${MUSAToolkit_INCLUDE_DIRS}
    ${DOCA_HOME}/include
    ${MUSAToolkit_INCLUDE_DIRS}/cccl
)
foreach(DEVICE_TARGET IN LISTS DEVICE_TARGETS)
  target_include_directories(${DEVICE_TARGET} PUBLIC ${DEVICE_INCLUDE_DIRS})
endforeach()

# make temp directory
set(TEMP_DIR "${CMAKE_BINARY_DIR}/temp/${MCCL_ARCH_KEY}")
if(NOT EXISTS ${TEMP_DIR})
    file(MAKE_DIRECTORY ${TEMP_DIR})
endif()

# Link each architecture independently, then bundle the linked device images
# into one object. The host entry is /dev/null because the final host glue is
# compiled below with the combined device bundle embedded in it.
set(ALL_DEVICE_FATBIN "${TEMP_DIR}/all_in_one.fatbin")
set(DEVICE_GLUES)
foreach(ARCH IN LISTS MUSA_ARCHS)
  string(REPLACE "." "_" ARCH_TARGET "${ARCH}")
  set(DEVICE_TARGET "device_only_${ARCH_TARGET}")
  set(ARCH_GLUE "${TEMP_DIR}/device_glue_${ARCH_TARGET}.o")
  set(ARCH_LINK_SCRIPT "${TEMP_DIR}/link_${ARCH_TARGET}.cmake")
  set(ARCH_OBJECTS_FILE "${TEMP_DIR}/objects_${ARCH_TARGET}.txt")
  file(GENERATE OUTPUT ${ARCH_OBJECTS_FILE}
       CONTENT "$<JOIN:$<TARGET_OBJECTS:${DEVICE_TARGET}>,\n>")
  file(WRITE ${ARCH_LINK_SCRIPT}
"file(STRINGS \"${ARCH_OBJECTS_FILE}\" OBJECTS)
execute_process(
  COMMAND ${MTCC_LLD} -flavor gnu --no-undefined
          -plugin ${MUSA_LLVMGOLD}
          -plugin-opt=mcpu=${ARCH}
          -plugin-opt=O3
          -error-limit=0
          \${OBJECTS}
  -o ${ARCH_GLUE}
  COMMAND_ERROR_IS_FATAL ANY
)
")
  add_custom_command(
    OUTPUT ${ARCH_GLUE}
    COMMAND ${CMAKE_COMMAND} -P ${ARCH_LINK_SCRIPT}
    DEPENDS ${DEVICE_TARGET} ${KERNEL_SOURCE}
    COMMENT "Linking ${ARCH} device image"
  )
  list(APPEND DEVICE_GLUES ${ARCH_GLUE})
endforeach()

set(BUNDLER_TARGETS host-x86_64-unknown-linux)
set(BUNDLER_INPUTS /dev/null)
foreach(ARCH IN LISTS MUSA_ARCHS)
  list(APPEND BUNDLER_TARGETS musa-mtgpu-mt-musa--${ARCH})
endforeach()
list(APPEND BUNDLER_INPUTS ${DEVICE_GLUES})
string(JOIN "," BUNDLER_TARGETS_ARG ${BUNDLER_TARGETS})
string(JOIN "," BUNDLER_INPUTS_ARG ${BUNDLER_INPUTS})
add_custom_command(
  OUTPUT ${ALL_DEVICE_FATBIN}
  COMMAND ${MUSA_PATH}/bin/clang-offload-bundler
          -type=o -bundle-align=4096
          -targets=${BUNDLER_TARGETS_ARG}
          -inputs=${BUNDLER_INPUTS_ARG}
          -outputs=${ALL_DEVICE_FATBIN}
  DEPENDS ${DEVICE_GLUES}
  COMMENT "Bundling MCCL device images (${MUSA_ARCHS})"
)

# create empty source file and embed device code
set(EMPTY_HOST "${TEMP_DIR}/empty.cu")
add_custom_command(
  OUTPUT ${EMPTY_HOST}
  COMMAND ${CMAKE_COMMAND} -E touch ${EMPTY_HOST}
  DEPENDS ${ALL_DEVICE_FATBIN}
  COMMENT "Creating empty cu source file"
)

set_source_files_properties(${EMPTY_HOST} PROPERTIES LANGUAGE CXX)

set(FATBIN_CLANG_OPTION
    -Xclang
    -fcuda-include-gpubinary
    -Xclang
    ${ALL_DEVICE_FATBIN}
)
set_source_files_properties(${EMPTY_HOST} PROPERTIES
  COMPILE_OPTIONS "${KERNEL_FATBIN_FLAGS};${FATBIN_CLANG_OPTION}"
)

# Compile the host-side device sources directly into the static library. This
# avoids generator-specific object-library path handling while retaining the
# per-architecture device object targets above and the embedded fatbin.
add_library(mccl_device STATIC ${KERNEL_SOURCE} ${EMPTY_HOST})
target_compile_options(mccl_device PRIVATE ${KERNEL_HOST_FLAGS})
target_include_directories(mccl_device PUBLIC ${DEVICE_INCLUDE_DIRS})

add_custom_command(TARGET mccl_device POST_BUILD
  COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/write_build_archs.cmake"
  COMMENT "Recording MCCL build architectures (${MUSA_ARCHS})"
)

set_target_properties(mccl_device PROPERTIES
            POSITION_INDEPENDENT_CODE ON
    )

add_dependencies(mccl_device mccl_header)
