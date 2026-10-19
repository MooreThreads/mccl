find_program(UV_EXECUTABLE uv DOC "Path to uv executable" REQUIRED)

set(
  UV_ENV
  UV_PYTHON_PREFERENCE=only-managed
  UV_PYTHON=3.13
)

set(MCCL4PY_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(MCCL4PY_DIST_DIR "${CMAKE_BINARY_DIR}/dist")

add_custom_target(
  mccl4py
  COMMAND
    ${CMAKE_COMMAND} -E env ${UV_ENV}
    "${UV_EXECUTABLE}" run python --version
  COMMAND
    ${CMAKE_COMMAND} -E env ${UV_ENV}
    "${UV_EXECUTABLE}" build --out-dir "${MCCL4PY_DIST_DIR}" "${MCCL4PY_DIR}"
  WORKING_DIRECTORY "${MCCL4PY_DIR}"
  COMMENT "Building mccl4py wheel into ${MCCL4PY_DIST_DIR}"
)
