# Source files
set(LIBSRCFILES
    bootstrap.cc
    channel.cc
    ce_coll.cc
    collectives.cc
    debug.cc
    enqueue.cc
    group.cc
    init.cc
    init_mttx.cc
    proxy.cc
    transport.cc
    mnmtl.cc
    allocator.cc
    mem_manager.cc
    sym_kernels.cc
    dev_runtime.cc
)

# Add compatibility shim if using static musart
if(MUSARTLIB STREQUAL "musart_static")
    list(APPEND LIBSRCFILES enhcompat.cc)
endif()

# Configure pkg-config file
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/mccl.pc.in
    ${CMAKE_BINARY_DIR}/lib/pkgconfig/mccl.pc
    @ONLY
)

# Add files from subdirectories
add_subdirectory(transport)
add_subdirectory(misc)
add_subdirectory(register)
add_subdirectory(graph)
add_subdirectory(plugin)
add_subdirectory(device)
add_subdirectory(mccl_device)
add_subdirectory(ras)
add_subdirectory(scheduler)
add_subdirectory(gin)

# add_compile_options(-fmacro-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=)

# Add all source files
list(APPEND LIBSRCFILES
    ${TRANSPORT_SOURCES}
    ${MISC_SOURCES}
    ${REGISTER_SOURCES}
    ${GRAPH_SOURCES}
    ${PLUGIN_SOURCES}
    ${RAS_SOURCES}
    ${SYM_SOURCES}
    ${SCHEDULER_SOURCES}
    ${GIN_SOURCES}
    ${DOCA_SOURCES}
)

###################### Create a shared MCCL library ############################
add_library(mccl SHARED)

target_sources(mccl PRIVATE ${LIBSRCFILES})

# Include directories
target_include_directories(mccl PUBLIC
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_SOURCE_DIR}/src/device
    ${CMAKE_SOURCE_DIR}/src/include
    ${CMAKE_SOURCE_DIR}/src/include/plugin
    ${MUSAToolkit_INCLUDE_DIRS}
    ${DOCA_HOME}/include
    ${MUSAToolkit_INCLUDE_DIRS}/cccl
)

# Apply CXXBINFLAGS_BASE equivalent to the target
set_source_files_properties(${LIBSRCFILES} PROPERTIES COMPILE_FLAGS ${CXXBINFLAGS_BASE})

add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/include/mccl.h
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/include
    COMMAND sed -e "s/\\\$$\\{mccl:Major\\}/${MCCL_MAJOR}/g"
                -e "s/\\\$$\\{mccl:Minor\\}/${MCCL_MINOR}/g"
                -e "s/\\\$$\\{mccl:Patch\\}/${MCCL_PATCH}/g"
                -e "s/\\\$$\\{mccl:Suffix\\}/${MCCL_SUFFIX}/g"
                -e "s/\\\$$\\{mccl:Version\\}/${MCCL_VERSION_CODE}/g"
                ${CMAKE_CURRENT_SOURCE_DIR}/mccl.h.in > ${CMAKE_BINARY_DIR}/include/mccl.h
    BYPRODUCTS ${CMAKE_BINARY_DIR}/include/mccl.h
)

file(GLOB_RECURSE SRC_DEVICE_HEADERS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include/mccl_device/*.h)
file(GLOB_RECURSE SRC_PLUGIN_HEADERS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include/plugin/*.h)

# Copy all device header files to the destination
foreach(HEADER_FILE ${SRC_DEVICE_HEADERS})
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${HEADER_FILE} ${CMAKE_BINARY_DIR}/${HEADER_FILE} COPYONLY)
    list(APPEND DEVICE_HEADERS ${CMAKE_BINARY_DIR}/${HEADER_FILE})
endforeach()

# Copy all plugin public header files to the destination
foreach(HEADER_FILE ${SRC_PLUGIN_HEADERS})
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${HEADER_FILE} ${CMAKE_BINARY_DIR}/${HEADER_FILE} COPYONLY)
    list(APPEND PLUGIN_HEADERS ${CMAKE_BINARY_DIR}/${HEADER_FILE})
endforeach()

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/include/mccl_common.h ${CMAKE_BINARY_DIR}/include/mccl_common.h COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/include/mccl_device.h ${CMAKE_BINARY_DIR}/include/mccl_device.h COPYONLY)

add_custom_target(mccl_header DEPENDS
    ${CMAKE_BINARY_DIR}/include/mccl.h
    ${CMAKE_BINARY_DIR}/include/mccl_common.h
    ${CMAKE_BINARY_DIR}/include/mccl_device.h
    ${DEVICE_HEADERS}
    ${PLUGIN_HEADERS}
    ${DEVICE_DOCA_HEADERS}
)

add_dependencies(mccl mccl_header)
add_dependencies(mccl_device mccl_header)

set_target_properties(mccl PROPERTIES
    DEFINE_SYMBOL ""
)

# Set version and output name
set_target_properties(mccl PROPERTIES
    VERSION ${MCCL_MAJOR}.${MCCL_MINOR}.${MCCL_PATCH}
    SOVERSION ${MCCL_MAJOR}
    OUTPUT_NAME "mccl"
    PREFIX "lib"
)

# Set MUSA specific flags
set_target_properties(mccl PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Link libraries
target_link_libraries(mccl
    PRIVATE
    mccl_device
    pthread
    rt
    dl
    atomic
    musart
    ${MUSAToolkit_LIBRARIES}
    ${EXTRA_LIBS}
)

# Add version script for symbol visibility control
target_link_options(mccl PRIVATE
    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/libmccl.map"
)

# Set output directories for mccl shared library
set_target_properties(mccl PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

###################### Create a ras binary executable ############################
set(RAS_BINSRCFILES ras/client.cc)

add_executable(mcclras ${RAS_BINSRCFILES})

target_include_directories(mcclras PUBLIC
    ${CMAKE_BINARY_DIR}/include
    ${MUSAToolkit_INCLUDE_DIRS}
)

# Apply CXXBINFLAGS equivalent to executable (basic flags without MUSA-specific ones)
set(FILTERED_CXX_FLAGS "${CXXBINFLAGS_BASE}")
string(REGEX REPLACE "-x[ ]*musa" "" FILTERED_CXX_FLAGS "${FILTERED_CXX_FLAGS}")
string(REGEX REPLACE "-mtgpu" "" FILTERED_CXX_FLAGS "${FILTERED_CXX_FLAGS}")
string(STRIP "${FILTERED_CXX_FLAGS}" FILTERED_CXX_FLAGS)

set_source_files_properties(${RAS_BINSRCFILES} PROPERTIES COMPILE_FLAGS ${FILTERED_CXX_FLAGS})

add_dependencies(mcclras mccl_header)

target_link_libraries(mcclras
    PRIVATE
    pthread
    rt
    dl
    atomic
    musart
)

# Set output directory for mcclras executable
set_target_properties(mcclras PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

###################### Create a static MCCL library ############################
set(CMAKE_CXX_FLAGS "${MUSA_CMAKE_FLAGS}")
add_library(mccl_static STATIC ${LIBSRCFILES})

# Include directories
target_include_directories(mccl_static PUBLIC
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_SOURCE_DIR}/src/device
    ${CMAKE_SOURCE_DIR}/src/include
    ${CMAKE_SOURCE_DIR}/src/include/plugin
    ${MUSAToolkit_INCLUDE_DIRS}
    ${DOCA_HOME}/include
    ${MUSAToolkit_INCLUDE_DIRS}/cccl
)

# Add dependency on mccl_header
add_dependencies(mccl_static mccl_header)

# Link libraries
target_link_libraries(mccl_static
    PRIVATE
    mccl_device
    pthread
    rt
    dl
    atomic
    musart
    ${MUSAToolkit_LIBRARIES}
    ${EXTRA_LIBS}
)

set_target_properties(mccl PROPERTIES
    DEFINE_SYMBOL ""
)

# Set MUSA specific flags
set_target_properties(mccl_static PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Set output directory for mccl_static library
set_target_properties(mccl_static PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
