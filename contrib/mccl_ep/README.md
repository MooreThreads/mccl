# MCCL EP (Expert Parallelism) API

## Standalone package model

MCCL EP is released as a separate package. It consumes one complete MCCL
package root and never mixes headers or libraries from different MCCL roots.
The selected root must contain matching `include/` and `lib/` directories.

Dependency selection order when `MCCL_ROOT` is not supplied:

1. `MCCL_INSTALL_PREFIX` (default `/usr/local/musa`)
2. `MCCL_PACKAGE_ROOT` (default `../../package/mccl`)
3. the MCCL source build directory (`../../build`)

An explicitly supplied `MCCL_ROOT` always wins. Example Make build:

```bash
TOOLKIT=/path/to/musa_toolkits_5.3.0
MCCL_ROOT=/path/to/extracted-or-installed/mccl

make -C contrib/mccl_ep clean
make -C contrib/mccl_ep package \
  MCCL_ROOT="$MCCL_ROOT" \
  MUSA_HOME="$TOOLKIT" \
  MCC="$TOOLKIT/bin/mcc --musa-path=$TOOLKIT" \
  CXX="$TOOLKIT/bin/mcc --musa-path=$TOOLKIT" \
  -j8
```

The device compatibility layer selects `<musa/mtx>` and `musa::mtx` when
available, falling back to `<musa/ptx>` and `musa::ptx` for older toolkits.
Both use the internal `mccl_ep::mtx` interface, including the EP compatibility
wrappers. Use the compiler and headers from the same toolkit: the MUSA version
number alone does not distinguish the PTX- and MTX-named header layouts.

The archive is generated under `build/pkg/mccl_ep/`. Install it with:

```bash
tar -xJf mccl-ep-0.1.0.tar.xz
./mccl-ep-0.1.0/install.sh --install --prefix /usr/local/musa
```

Standalone CMake build (the MUSA CMake module requires Ninja):

```bash
cmake -G Ninja -S contrib/mccl_ep -B build-mccl-ep \
  -DMCCL_EP_MUSA_ROOT="$TOOLKIT" \
  -DMCCL_ROOT="$MCCL_ROOT" \
  -DMCCL_EP_GPU_ARCH=mp_31 \
  -DCMAKE_INSTALL_PREFIX=/path/to/mccl-ep-install
cmake --build build-mccl-ep -j8
cmake --install build-mccl-ep
cpack --config build-mccl-ep/CPackConfig.cmake -G TXZ
```

MCCL EP is a high-performance MCCL API extension for efficient Mixture-of-Experts (MoE) communication.
It provides optimized dispatch and combine primitives for Expert Parallelism (EP) across distributed GPU systems
implemented on top of MCCL Device API: Load-Store Accessible (LSA) and GPU-Initiated Networking (GIN) operations.


# Table of Contents

- [Overview](#overview)
- [Usage](#usage)
- [Core Concepts](#core-concepts)
- [API Reference](#api-reference)
- [Execution Modes](#execution-modes)
- [Usage Examples](#usage-examples)

# Overview

The MCCL EP API extends MCCL with native support for efficient MoE communication patterns. It provides optimized implementations for token "dispatch" and expert output "combine" operations, which are an important components of modern large language models employing sparse MoE architectures.

MCCL EP brings the performance benefits of modern device-initiated MoE libraries into the MCCL ecosystem with a unified API. MCCL EP provides unified `mcclEpDispatch` and `mcclEpCombine` primitives that allow selecting the appropriate algorithm based on workload characteristics.

Currently, two distinct communication algorithms tailored for different workload characteristics are supported:

* **Low-Latency (LL)** - optimized for small batch sizes and latency-sensitive workloads (i.e., LLM inference). To minimize latency, it uses direct point-to-point all-to-all communication with experts.

* **High-Throughput (HT)** - optimized for training and inference prefilling with large batch sizes. HT mode implements hierarchical communication patterns, relying on NVLink for intra-node aggregation, and on RDMA for inter-node communication. The implementation leverages Hopper architecture features, including warp-specialized pipelines, and TMA (Tensor Memory Accelerator) operations.

MCCL EP relies on MCCL Device API, using GIN `put`/`signal` operations for RDMA and LSA load/store operations for NVLink communication, eliminating CPU involvement in the critical path while inheriting MCCL topology detection and plugin architecture.

## Key Features

- **Staged Execution** (LL mode only): Enable computation-communication overlap through a `send-only` flag.
- **Automatic Tuning**: Let the API auto-tune buffer sizes, queue pairs, and channels.
- **Type Conversion**: Automatic scaling support for different input and output data types (for a restricted set of combinations).

## Quick Start

### C API

```c
// Group management
mcclEpCreateGroup(&ep_group, comm, &config, stream, alloc_fn, free_fn);
mcclEpGroupDestroy(ep_group, stream);

// Handle management
mcclEpCreateHandle(&handle, ep_group, topk_idx, local_tensors, num_local, config, stream);
mcclEpHandleDestroy(handle);

// Communication operations
mcclEpDispatch(handle, inputs, num_in, outputs, num_out, local, num_local, send_only, config, stream);
mcclEpCombine(handle, inputs, num_in, outputs, num_out, local, num_local, send_only, config, stream);
mcclEpComplete(handle, config, stream);  // LL mode only
```

### Python API

Install Python bindings

```bash
$ pip install -e contrib/mccl_ep/python
```

Import and use MCCL EP in a python application
```python
from mccl_ep import MCCLLibrary, MCCL_EP_ALGO_LOW_LATENCY

mccl_lib = MCCLLibrary()
# Use mccl_lib.mcclEpDispatch, mcclEpCombine, etc.
```

### Reference performance numbers

For microbenchmarking, MCCL EP provides the performance evaluation tool [`ep_bench`](ep_bench.cu).

Below, the reference performance numbers collected
on NVIDIA H100 platform for Low-Latency mode
using **BF16 dispatch and combine** (same data type) are presented.
Note, the data was obtained for MCCL v2.29u1 release.

#### Test Configuration
- Hidden: 7168
- Top-k: 8
- Experts: 256
- Tokens: 128 per rank
- 8 GPUs per node
- Up to 8 nodes

#### Performance

| Number Of GPUs | Node Count | Dispatch BW (GB/s) | Combine BW (GB/s)  |
|:--------------:|:----------:|:------------------:|:------------------:|
| 8              | 1          | 224.3              | 185.2              |
| 16             | 2          | 76.7               | 73.0               |
| 32             | 4          | 53.6               | 50.0               |
| 64             | 8          | 48.8               | 43.8               |

### Common scenarios

This section provides a high-level overview of the input, output, and local tensors expected by the API for common expected scenarios.

#### Used notation

**Dimensions:**
* B = batch size
* H = hidden dimension
* S = scales dimension
* L = number of local experts
* K = top K
* R = number of ranks (nRanks)
* N(r) = number of tokens targeting rank r

**Tags:**
* TOKENS = MCCL_EP_TENSOR_TAG_TOKENS
* WEIGHT = MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS
* INDEX = MCCL_EP_TENSOR_TAG_TOPK_IDX
* SCALES = MCCL_EP_TENSOR_TAG_SCALES
* CNTR_D = MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_DEVICE
* CNTR_H = MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_HOST


#### LL mode (same data type)

| Operation | Tensor | Tag     | Dims             |
|:---------:|:------:|:-------:|:----------------:|
| Dispatch  | Input  | TOKENS  | [B x H]          |
|           | Output | TOKENS  | [L x R x B x H]  |
|           | Local  | CNTR_D  | [L]              |
| Combine   | Input  | TOKENS  | [L x R x B x H]  |
|           | Output | TOKENS  | [B x H]          |
|           | Local  | WEIGHTS | [B x K]          |


#### HT mode (same data type)

**Handle creation**

| Operation | Local tags    | Local dims |
|-----------|:-------------:|:----------:|
| Create    | CNTR_D/CNTR_H | [L]        |


**Forward pass**

| Operation | Tensor | Tag     | Dims         |
|:---------:|:------:|:-------:|:------------:|
| Dispatch  | Input  | TOKENS  | [B x H]      |
|           | Input  | WEIGHTS | [B x K]      |
|           | Input  | INDEX   | [B x K]      |
|           | Output | TOKENS  | [N(r) x H]   |
|           | Output | WEIGHTS | [N(r) x K]   |
|           | Output | INDEX   | [N(r) x K]   |
| Combine   | Input  | TOKENS  | [N(r) x H]   |
|           | Output | TOKENS  | [B x H]      |

**Backward pass**

Compared to the Forward pass, the Backward pass requires `WEIGHTS` tensors to be passed as input and output for Combine operation

| Operation | Tensor | Tag         | Dims         |
|:---------:|:------:|:-----------:|:------------:|
| Dispatch  | Input  | TOKEN       | [B x H]      |
|           | Input  | WEIGHTS     | [B x K]      |
|           | Input  | INDEX       | [B x K]      |
|           | Output | TOKEN       | [N(r) x H]   |
|           | Output | WEIGHTS     | [N(r) x K]   |
|           | Output | INDEX       | [N(r) x K]   |
| Combine   | Input  | TOKENS      | [N(r) x H]   |
|           | Input  | **WEIGHTS** | [N(r) x K]   |
|           | Output | TOKENS      | [B x H]      |
|           | Output | **WEIGHTS** | [B x K]      |

#### LL mode (FP16 -> FP8 conversion - NOT SUPPORTED)

In the token data type conversion scenario,
in LL mode, the Dispatch operation will perform precision reduction and
return lower-precision tokens via `TOKENS` tensor.
In addition, the `SCALES` output tensor must be provided to return the scaling information.

| Operation | Tensor | Tag        | Dims             |
|:---------:|:------:|:----------:|:----------------:|
| Dispatch  | Input  | TOKENS     | [B x H]          |
|           | Output | TOKENS     | [L x R x B x H]  |
|           | Output | **SCALES** | [L x R x B x S]  |
|           | Local  | CNTR_D     | [L]              |
| Combine   | Input  | TOKENS     | [L x R x B x H]  |
|           | Output | TOKENS     | [B x H]          |
|           | Local  | WEIGHTS    | [B x K]          |

#### HT mode (FP16 -> FP8 conversion - NOT SUPPORTED)

**Forward pass**

In the HT case, `SCALES` tensors are expected to be calculated by the user and passed as an input `SCALES` for the Dispatch operation.
MCCL EP will communicate along with the token data and will return via the output `SCALES` tensor.

| Operation | Tensor | Tag        | Dims         |
|:---------:|:------:|:----------:|:------------:|
| Dispatch  | Input  | TOKENS     | [B x H]      |
|           | Input  | WEIGHTS    | [B x K]      |
|           | Input  | INDEX      | [B x K]      |
|           | Input  | **SCALES** | [B x S]      |
|           | Output | TOKENS     | [N(r) x H]   |
|           | Output | WEIGHTS    | [N(r) x K]   |
|           | Output | INDEX      | [N(r) x K]   |
|           | Output | **SCALES** | [N(r) x S]   |
| Combine   | Input  | TOKENS     | [N(r) x H]   |
|           | Input  | WEIGHTS    | [N(r) x K]   |
|           | Output | TOKENS     | [B x H]      |

# Usage

## Prerequisites

### Dependencies

| Component | Version | Notes |
|-----------|---------|-------|
| MUSA | 13+ | Required |
| MCCL | 2.29+ | With Device API and GIN support |
| MPI | Any (OpenMPI, MPICH, etc.) | Required for multi-process launch |
| GPU | Hopper (H100) or Blackwell | Tested configurations |

### Discover compute capabilities

Use `nvidia-smi` command to detect the compute capabilities of your NVIDIA GPU.

For example, on Hopper system with `compute_cap` of `90`, the output looks like below:
```bash
$ nvidia-smi --query-gpu=compute_cap --format=csv
compute_cap
9.0
...
```

### Set the environment

The following paths are required for building and running the

```
export COMPUTE_CAP=<discovered compute_cap>
export MUSA_HOME=/path/to/musa
export MPI_HOME=/path/to/openmpi
export MCCL_HOME=/path/to/mccl/build # The desired MCCL build
export LD_LIBRARY_PATH="${MUSA_HOME}/lib:${MUSA_HOME}/lib64:${MUSA_HOME}/extras/MUPTI/lib64:${MCCL_HOME}/lib:$LD_LIBRARY_PATH"
export PATH="${MUSA_HOME}/bin:${MCCL_HOME}/bin:${MPI_HOME}/bin:$PATH"
```

## Building

### Step 1: Build MCCL with Device API Support

```bash
cd /path/to/mccl-source
make -j src.build BUILDDIR=${MCCL_HOME}
```

This creates the MCCL build artifacts in `BUILDDIR` (`./build` by default):
- `${MCCL_HOME}/lib/libmccl.so` - MCCL library with EP support
- `${MCCL_HOME}/include/` - Header files

### Step 2: Build MCCL EP Library and Test


```bash
make -C contrib/mccl_ep MPI=1 BUILDDIR=${MCCL_HOME} \
       MCC_GENCODE="-gencode=arch=compute_${COMPUTE_CAP},code=sm_${COMPUTE_CAP}"
```

Once `make` command is successfuly completed, the following files will be created:
- `${MCCL_HOME}/lib/libmccl_ep.a` - Static library
- `${MCCL_HOME}/lib/libmccl_ep.so` - Shared library (for Python bindings)
- `${MCCL_HOME}/include/mccl_ep.h` - C API header
- `${MCCL_HOME}/test/mccl_ep/ep_test` - Test application for both Low-Latency and High-Throughput modes
- `${MCCL_HOME}/test/mccl_ep/ep_bench` - Benchmark application for both Low-Latency and High-Throughput modes

## Running

### Environment Setup

Make sure to set the generic environment according to the
[Set the environment](#set-the-environment) section.

```bash
# MCCL GIN configuration recommended for multi-node RDMA:
export MCCL_GIN_TYPE=3  # GDAKI - GPU Direct Async Kernel-Initiated
```

For debugging, the following variables can be set

```bash
export MCCL_DEBUG=INFO        # Enable MCCL debug output
export MCCL_DEBUG_SUBSYS=ALL  # All subsystems
```

### `ep_test` application

The `ep_test` application (`ep_test.cu`) is a comprehensive working example that demonstrates both Low-Latency and High-Throughput modes.
It can be used as a reference implementation when integrating MCCL EP into an application.

#### Command-Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `-a <ll\|ht>` | Algorithm mode: `ll` (Low-Latency) or `ht` (High-Throughput) | `ll` |
| `-t <num>` | Number of tokens | 50 |
| `-d <num>` | Hidden dimension size | 7168 |
| `-m` | Disable max_tokens_per_rank (HT mode only) | disabled |
| `-s <mode>` | Send-only mode: `none`, `dispatch`, `combine`, `both` | `none` |
| `-c` | Enable cached mode (HT only) | disabled |
| `-r` | Enable random mode (random topk_idx) | disabled |

#### Single-node execution

```bash
# Low-Latency mode (default)
mpirun -np 8 ./build/test/mccl_ep/ep_test -a ll -t 128 -d 7168

# High-Throughput mode
mpirun -np 8 ./build/test/mccl_ep/ep_test -a ht -t 4096 -d 7168

```

#### Multi-Node Execution (MPI)

```bash
# 2 nodes, 8 GPUs per node
mpirun -np 16 \
  --map-by ppr:8:node \
  -x MCCL_GIN_TYPE=3 \
  -x LD_LIBRARY_PATH \
  ./build/test/mccl_ep/ep_test -a ll -t 128 -d 7168
```

# Core Concepts

## Key Data Structures

### `mcclNDTensor_t` - Opaque Multi-dimensional Tensor Handle

An opaque handle that encapsulates tensor metadata and data layout information.
Tensors are created with `mcclEpTensorCreate` and accessed through getter functions.
Pass `data=nullptr` for library-managed memory, or a non-null pointer for user-managed memory.

```c
typedef struct mcclNDTensor* mcclNDTensor_t;

// Access tensor properties:
mcclEpTensorGetData(tensor, &data);          // Get data pointer
mcclEpTensorGetSizes(tensor, &sizes, &ndim); // Get dimensions
```

### `mcclEpGroup_t` - EP Group Configuration

Created from an MCCL communicator, manages the distributed EP configuration across all ranks in the group:

```c
typedef struct {
    unsigned int version;           // Structure version (set to 1)
    mcclEpAlgorithm_t algorithm;   // HT or LL mode
    unsigned int num_experts;       // Total experts across all ranks
    unsigned int max_tokens_per_rank;  // Max tokens per rank
    unsigned int token_size_bytes;  // Maximum token size
    unsigned int rdma_buffer_size;  // RDMA buffer size (0=auto)
    unsigned int num_qp_per_rank;   // Queue pairs per rank (0=auto)
    unsigned int num_channels;      // Channels per rank (0=auto)
} mcclEpGroupConfig_t;
```

### `mcclEpHandle_t` - Operation Handle

Maintains state for a sequence of related MoE operations, i.e. dispatch and combine pairs for forward and (optionally) backward passes. The handle encapsulates routing metadata and communication buffers.

## Algorithm-related configurations

**High Throughput (HT)**:
- Output tokens must have 2D format: `[num_recv_tokens x hidden]` where `num_recv_tokens = num_ranks * max_tokens_per_rank`
- Supports dynamic `max_tokens_per_rank` (set to `MCCL_EP_AUTO`)

**Low Latency (LL)**:
- Output tokens must have 3D format: `[num_experts x max_tokens x hidden]`
- Expert-major data layout for efficient expert processing
- Supports `send_only` parameter to enable computation/communication overlapping
- Does not support dynamic `max_tokens_per_rank` detection

## Custom Allocators

The API supports custom memory allocators for custom buffer management. This enables integration with memory pools, custom allocation strategies, or framework-specific allocators.

### Function Signatures

```c
typedef musaError_t (*mcclEpAllocFn_t)(void** ptr, size_t size);
typedef musaError_t (*mcclEpFreeFn_t)(void* ptr);
```

Allocators must match the `musaMalloc`/`musaFree` signatures and return `musaSuccess` on success.

### Example

```c
// Custom allocator using a memory pool
musaError_t my_alloc(void** ptr, size_t size) {
    *ptr = myMemoryPool.allocate(size);
    return (*ptr != nullptr) ? musaSuccess : musaErrorMemoryAllocation;
}

musaError_t my_free(void* ptr) {
    myMemoryPool.deallocate(ptr);
    return musaSuccess;
}

// Pass to mcclEpCreateGroup
mcclEpCreateGroup(&ep_group, comm, &config, stream, my_alloc, my_free);
```

If `NULL` is passed for both allocator functions, the default `musaMalloc`/`musaFree` are used.


## API Reference

### Group Management

#### `mcclEpCreateGroup()`

```c
// Create an EP group from an MCCL communicator
//   This call is collective and must be invoked by all ranks in the group.
//
// Arguments:
//   ep_group   - [OUT] Pointer to newly created EP group
//   comm       - [IN]  Existing MCCL communicator
//   config     - [IN]  Pointer to EP configuration structure
//   stream     - [IN]  MUSA stream
//   alloc_fn   - [IN]  Optional custom allocator function (NULL for default musaMalloc)
//   free_fn    - [IN]  Optional custom free function (NULL for default musaFree)
//
// Returns:
//   mcclResult_t error code

mcclResult_t mcclEpCreateGroup(
    mcclEpGroup_t* ep_group,
    mcclComm_t comm,
    const mcclEpGroupConfig_t* config,
    musaStream_t stream,
    mcclEpAllocFn_t alloc_fn,
    mcclEpFreeFn_t free_fn
);
```

#### `mcclEpGroupDestroy()`

```c
// Destroy an EP group and release associated resources.
//
// Arguments:
//   ep_group     - [IN]  EP group to destroy
//   stream       - [IN]  MUSA stream on which the group is being destroyed
//
// Returns:
//   mcclResult_t error code

mcclResult_t mcclEpGroupDestroy(
    mcclEpGroup_t ep_group,
    musaStream_t stream
);
```

### Tensor Management

#### `mcclEpTensorCreate()`

```c
// Create a tensor with the given dimensions and data type.
//   Contiguous in memory (strides set to 1 for all dimensions).
//
//   data = nullptr : memory is allocated using the EP group's allocator (freed on destroy).
//   data != nullptr: wraps the user-provided pointer (NOT freed on destroy).
//
// Arguments:
//   ep_group     - [IN]  EP group to create the tensor for
//   tensor       - [OUT] Pointer to the newly created tensor
//   ndim         - [IN]  Number of dimensions
//   datatype     - [IN]  Data type
//   tag          - [IN]  Tensor identification tag
//   data         - [IN]  nullptr = library allocates, non-null = user-managed pointer
//   size0..size4 - [IN]  Dimension sizes
//
// Returns: mcclResult_t error code

mcclResult_t mcclEpTensorCreate(
    mcclEpGroup_t ep_group,
    mcclNDTensor_t* tensor,
    unsigned int ndim,
    mcclDataType_t datatype,
    mcclEpTensorTag_t tag,
    void* data,
    unsigned int size0,
    unsigned int size1 = 1,
    unsigned int size2 = 1,
    unsigned int size3 = 1,
    unsigned int size4 = 1
);
```

#### `mcclEpTensorDestroy()`

```c
// Destroy a tensor and free its handle.
//   If the tensor owns its data (created with data=nullptr), the data is freed
//   using the group's allocator. Otherwise only the handle is freed.
//
// Arguments:
//   ep_group     - [IN]  EP group the tensor belongs to
//   tensor       - [IN]  Tensor handle to destroy
//
// Returns: mcclResult_t error code

mcclResult_t mcclEpTensorDestroy(
    mcclEpGroup_t ep_group,
    mcclNDTensor_t tensor
);
```

#### Tensor Accessors

```c
// Get data pointer
mcclResult_t mcclEpTensorGetData(mcclNDTensor_t tensor, void** data);

// Get sizes and dimensions
mcclResult_t mcclEpTensorGetSizes(mcclNDTensor_t tensor, const unsigned int** sizes, unsigned int* ndim);
```

### Handle Management

#### `mcclEpCreateHandle()`

```c
// Create and initialize an EP handle.
//   Performs dispatch setup and (in HT mode only) metadata exchange.
//   This call is collective and must be invoked by all ranks in the group.
//
// Arguments:
//   handle              - [OUT] Pointer to newly created and initialized EP handle
//   ep_group            - [IN]  A valid EP group
//   topk_idx            - [IN]  Tensor holding top-K expert indices (routing information)
//   local_tensors       - [IN/OUT, optional] Array of pointers to local tensors.
//                         HT: accepts optional RECV_EXPERT_COUNTER tensor (1D, mcclInt32, size=num_local_experts)
//                         with tag MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_HOST (pinned+mapped) or _DEVICE.
//                         Required when max_tokens_per_rank is MCCL_EP_AUTO.
//                         LL mode: does not accept local tensors (num_local_tensors must be 0).
//   num_local_tensors   - [IN]  Number of local tensors.
//   config              - [IN]  Reserved for future options (should be set to NULL)
//   stream              - [IN]  MUSA stream
//   use_fp8             - [IN]  Enable FP8 for dispatch (default: false)
//
// Notes:
//   - If max_tokens_per_rank in mcclEpGroupConfig_t was set to MCCL_EP_AUTO,
//     this call may block as the host allocates memory for the actual number
//     of received tokens.
//   - The config argument is reserved; must be set to NULL for now.
//
// Returns: mcclResult_t error code

mcclResult_t mcclEpCreateHandle(
    mcclEpHandle_t* handle,
    mcclEpGroup_t ep_group,
    mcclNDTensor_t topk_idx,
    const mcclNDTensor_t* local_tensors,
    unsigned int num_local_tensors,
    const mcclEpHandleConfig_t* config,  // Reserved, should be set to NULL
    musaStream_t stream,
    bool use_fp8 = false
);
```

#### `mcclEpHandleDestroy()`

```c
// Destroy an EP handle and release all associated resources.
//
// Arguments:
//   handle         - [IN]  EP handle to destroy
//
// Returns: mcclResult_t error code

mcclResult_t mcclEpHandleDestroy(
    mcclEpHandle_t handle
);
```

#### `mcclEpHandleGetNumRecvTokens()` (HT mode only)

```c
// Query the number of received tokens that will be received after a call to EP dispatch (HT mode only).
//
// Arguments:
//   handle           - [IN]   A valid EP handle.
//   num_recv_tokens  - [OUT]  Pointer to int, will be set to the actual number of tokens expected to be received on this rank
//
// Notes:
//   - This API is only supported in HIGH_THROUGHPUT (HT) mode.
//
// Returns:
//   mcclResult_t error code (e.g., mcclInvalidArgument if called in LL mode)

mcclResult_t mcclEpHandleGetNumRecvTokens(
    mcclEpHandle_t handle,
    unsigned int* num_recv_tokens
);
```

### Communication Operations

#### `mcclEpDispatch()`

Perform EP dispatch: send tokens to experts according to routing decisions.

```c
// Perform EP dispatch
//   * Sends tokens and metadata to the experts according to routing decisions.
//   * This call is collective and must be invoked by all ranks in the group.
//   * All tensors are tagged using tags with `MCCL_EP_TENSOR_TAG` prefix
//     to indicate the types of tensor (i.e., tokens, topK indices, weights, etc.)
//
// Arguments:
//   handle        - [IN,OUT] EP handle
//   inputs        - [IN]     Array of pointers to input tensors;
//                            all must be 2D [num_tokens x data_size].
//                            The number of tokens must be equal across all tensors, but data_size may vary.
//                            Tensors are used to describe distinct pieces of data exchanged with experts.
//                            Must include token tensor (MCCL_EP_TENSOR_TAG_TOKENS) and
//                            (depending on the algorithm) may optionally be extended with metadata tensors
//                            (i.e., topK indices, weights, scales, etc.).
//   num_inputs    - [IN]     Number of input tensors
//   outputs       - [IN,OUT] Array of pointers to preallocated output tensors, provided in the same order
//                            as input tensors;
//                            If the datatypes of input and output token tensors are diffent,
//                            then the additional output tensor for scaling factors must be supplied (MCCL_EP_TENSOR_TAG_SCALES).
//
//                            Scaling will be applied during the collective and the output tensor will be scaled.
//                            For HT: the dimensions of output tensors are [num_recv_tokens x data_size] (2D),
//                                    where num_recv_tokens = num_ranks * max_tokens_per_rank.
//                            For LL: the dimensions of output tensors are
//                                    [local_experts x num_recv_tokens x data_size] (3D, expert-major).
//                                    The dimensions of the scaling factors tensor are:
//                                    [local_experts x num_recv_tokens x (hidden / 128)] (3D, mcclFloat32)
//                                    where num_recv_tokens = num_ranks * max_tokens_per_rank.
//   num_outputs   - [IN]     Number of output tensors (equal to num_inputs plus number of scaling tensors)
//   local_tensors - [IN,OUT] Array of pointers to preallocated tensors, with information that is local to the rank.
//                            LL mode: accepts 1 optional local tensor:
//                                    NUM_TOKENS_PER_EXPERTS: [OUT] a 1D tensor of unsigned int [num_experts]
//                                    that contains the number of tokens received by each expert on this rank.
//   num_local_tensors - [IN] Number of local tensors.
//   send_only     - [IN]     If true, the dispatch kernel will only initiate data transfers and
//                            release GPU resources before the data is received.
//                            When set, a blocking `mcclEpComplete` call must be used to complete the operation.
//                            Not supported in HT mode.
//                            Note that the output tensors must be preallocated even when send_only is set.
//   config        - [IN]     Dispatch configuration.
//   stream        - [IN]     MUSA stream. If mcclEpDispatch is called on a different stream than the stream used in
//                            `mcclEpCreateHandle`,
//                            it is the responsibility of the user to synchronize between streams to ensure correctness.
//
//
// Returns:
//   mcclResult_t error code

mcclResult_t mcclEpDispatch(
    mcclEpHandle_t handle,
    const mcclNDTensor_t* inputs,
    unsigned int num_inputs,
    const mcclNDTensor_t* outputs,
    unsigned int num_outputs,
    const mcclNDTensor_t* local_tensors,
    unsigned int num_local_tensors,
    unsigned int send_only,
    const mcclEpDispatchConfig_t* config,
    musaStream_t stream
);
```

#### `mcclEpCombine()`

Perform EP combine: gather expert outputs and return in original token order.

```c
// Perform EP combine
//   * Gathers outputs from experts and returns them to their source in original token order.
//   * This call is collective and must be invoked by all ranks in the group.
//   * All tensors are tagged using tags with `MCCL_EP_TENSOR_TAG` prefix
//     to indicate the types of tensor (i.e., tokens, topK indices, weights, etc.)
//   This call is collective and must be invoked by all ranks in the group.
//
// Arguments:
//   handle           - [IN,OUT] EP handle that was used for `mcclEpDispatch()` operation
//   inputs           - [IN]     Array of pointers to input tensors, each containing expert outputs.
//                               For HT: inputs are [num_recv_tokens x data_size] (2D),
//                                       where num_recv_tokens = num_ranks * max_tokens_per_rank.
//                               For LL: inputs are [local_experts x num_recv_tokens x data_size] (3D, expert-major),
//                                       where num_recv_tokens = num_ranks * max_tokens_per_rank.
//   num_inputs       - [IN]     Number of input tensors
//   outputs          - [IN,OUT] Array of pointers to preallocated output nd tensors, same number & order as inputs.
//                               All must be 2D [num_tokens x data_size]; tokens and metadata are restored to original order.
//   num_outputs      - [IN]     Number of output tensors (must equal num_inputs)
//   local_tensors    - [IN,OUT] Array of pointers to preallocated tensors, with information that is local to the rank.
//                               LL mode: accepts 1 optional local tensor:
//                                       TOP_K_WEIGHTS - IN [num_tokens x top_k] - top-k weights for each token.
//   num_local_tensors - [IN]    Number of local tensors.
//   send_only        - [IN]     If true, the combine will only initiate data transfers and immediately
//                               release GPU resources (without waiting for the data to be received).
//                               When set, a blocking `mcclEpComplete()` must be used to complete the operation.
//                               Note:
//                                 - Supported for LL mode only.
//                                 - The output tensors must still be preallocated even when send_only is set.
//   config           - [IN]     Reserved for future options (must be NULL).
//   stream           - [IN]     MUSA stream. If `mcclEpCombine()` is called on a different stream than the stream
//                               used in `mcclEpCreateHandle()`, it is the responsibility of the user to synchronize
//                               between streams to ensure correctness.
//
// Returns:
//   mcclResult_t error code

mcclResult_t mcclEpCombine(
    mcclEpHandle_t handle,
    const mcclNDTensor_t* inputs,
    unsigned int num_inputs,
    const mcclNDTensor_t* outputs,
    unsigned int num_outputs,
    const mcclNDTensor_t* local_tensors,
    unsigned int num_local_tensors,
    unsigned int send_only,
    const mcclEpCombineConfig_t* config,
    musaStream_t stream
);
```

#### `mcclEpComplete()` (LL mode only)

```c
// Continues a staged EP operation to completion.
//   * This should be called after a prior `mcclEpDispatch()` or `mcclEpCombine()` call with `send_only` flag set.
//
// Arguments:
//   handle     - [IN,OUT] EP handle used in the preceding staged operation
//   config     - [IN]     Reserved for future options (must be NULL).
//   stream     - [IN]     MUSA stream
//
// Notes:
//   - If `mcclEpComplete()` is called on a different stream than the operation initiation call
//     (i.e., `mcclEpDispatch()` or `mcclEpCombine()`), it is the responsibility of the user to
//     synchronize between streams to ensure correctness.
//   - Only LL mode is supported.
//
// Returns:
//   mcclResult_t error code

mcclResult_t mcclEpComplete(
    mcclEpHandle_t handle,
    const mcclEpCompleteConfig_t* config,
    musaStream_t stream
);
```

# Execution Modes

Both `mcclEpDispatch()` and `mcclEpCombine()` operations support synchronous and staged semantics.

## Synchronous Mode (Default)

Corresponds to a synchronous version of an operation where GPU resources are allocated during the whole operation execution
including the time to wait for the data to be received. This mode doesn't allow for
computation/communication overlap.

```c
int send_only = false;
mcclEpDispatch(handle, inputs, num_inputs, outputs, num_outputs,
                NULL, 0, send_only, NULL, stream);
// Dispatch is complete when this returns
```

## Staged Mode (Low Latency Only)

In this mode, the operation is split into the send and receive phases enabling computation computation/communication overlap:
  * The operation is invoked with `send_only = true` flag
  * In this case, after all data transfers are initiated, the corresponding GPU resources are released
  * This enables an application to utilize all avaialble GPU resources for computation while offloaded data transfers are performed.
  * To complete the operation, the `mcclEpComplete()` primitive is used.

This mode is particularly beneficial for inference with multiple micro-batches.

```c
// Stage 1: Post send requests without waiting for completion
int send_only = true;
mcclEpDispatch(handle, inputs, num_inputs, outputs, num_outputs,
                NULL, 0, send_only, NULL, stream);
// Returns after initiating the operations

// Stage 2: Continue other computations...

// Stage 3: Wait for actual completion
mcclEpCompleteConfig_t continue_config;
mcclEpComplete(handle, &continue_config, stream);
// Now all data is actually sent/received
```

# Usage Examples

> **Note:** For a complete working example, see `ep_test.cu` which demonstrates both LL and HT modes with all API calls.

## Example 1: High Throughput Mode - Forward and Backward Pass

```c
#include "mccl.h"
#include "mccl_ep.h"
#include "musa_runtime.h"

// Initialize MCCL communicator
mcclComm_t comm;
mcclCommInitRank(&comm, nRanks, id, myRank);

musaStream_t stream;
musaStreamCreate(&stream);

unsigned int top_k = 8;
unsigned int hidden = 4096;

// Configure for High Throughput mode
mcclEpGroupConfig_t config;
config.version = 1;
config.algorithm = MCCL_EP_ALGO_HIGH_THROUGHPUT;
config.num_experts = 256;
config.max_tokens_per_rank = 4;  // Or MCCL_EP_AUTO for dynamic sizing
config.token_size_bytes = hidden * 2;  // bfloat16
config.rdma_buffer_size = MCCL_EP_AUTO;     // Auto-size
config.num_qp_per_rank = MCCL_EP_AUTO;      // Auto-size
config.num_channels = MCCL_EP_AUTO;         // Auto-size

mcclEpGroup_t ep_group;
mcclEpCreateGroup(&ep_group, comm, &config, stream, my_alloc, my_free);

mcclNDTensor_t topk_idx;
mcclEpTensorCreate(ep_group, &topk_idx, 2, mcclInt64,
                    MCCL_EP_TENSOR_TAG_TOPK_IDX,
                    nullptr, num_tokens, top_k);

// Create recv_expert_counter local tensor for mcclEpCreateHandle (optional, for HT mode)
// This tensor will receive the number of tokens per expert after metadata exchange
mcclNDTensor_t recv_expert_counter = nullptr;
mcclNDTensor_t local_tensors[1] = {nullptr};
unsigned int num_local_tensors = 0;
if (config.max_tokens_per_rank == MCCL_EP_AUTO) {
    void* recv_counter_data;
    musaHostAlloc(&recv_counter_data, num_local_experts * sizeof(int), musaHostAllocMapped);
    mcclEpTensorCreate(ep_group, &recv_expert_counter, 1, mcclInt32,
                        MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_HOST,
                        recv_counter_data, num_local_experts);
    local_tensors[0] = recv_expert_counter;
    num_local_tensors = 1;
}

// Create EP handle (can be reused for forward and backward)
mcclEpHandle_t handle;
mcclEpCreateHandle(&handle, ep_group, topk_idx, local_tensors, num_local_tensors, NULL, stream);

// max_tokens_per_rank is the per-rank dispatch count.
// num_recv_tokens is the max tokens this rank can receive (nRanks * max_tokens_per_rank).
unsigned int num_recv_tokens;
if (config.max_tokens_per_rank == MCCL_EP_AUTO) {
    mcclEpHandleGetNumRecvTokens(handle, &num_recv_tokens);
} else {
    num_recv_tokens = config.max_tokens_per_rank * nRanks;
}

// === FORWARD PASS ===

// Create input tensors (HT mode uses 3 inputs)
mcclNDTensor_t input_tokens;
mcclEpTensorCreate(ep_group, &input_tokens, 2, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_tokens, hidden);

mcclNDTensor_t topk_weights;
mcclEpTensorCreate(ep_group, &topk_weights, 2, mcclFloat32,
                    MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS,
                    nullptr, num_tokens, top_k);

mcclNDTensor_t forward_inputs[3] = {input_tokens, topk_weights, topk_idx};

// Create output tensors (HT mode: 3 outputs, all 2D)
mcclNDTensor_t output_tokens;
mcclEpTensorCreate(ep_group, &output_tokens, 2, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_recv_tokens, hidden);

mcclNDTensor_t recv_topk_weights;
mcclEpTensorCreate(ep_group, &recv_topk_weights, 2, mcclFloat32,
                    MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS,
                    nullptr, num_recv_tokens, top_k);

mcclNDTensor_t recv_topk_idx;
mcclEpTensorCreate(ep_group, &recv_topk_idx, 2, mcclInt64,
                    MCCL_EP_TENSOR_TAG_TOPK_IDX,
                    nullptr, num_recv_tokens, top_k);

mcclNDTensor_t forward_outputs[3] = {output_tokens, recv_topk_weights, recv_topk_idx};

// Local tensors for dispatch
unsigned int num_local_experts = config.num_experts / nRanks;
mcclNDTensor_t tokens_per_expert;
mcclEpTensorCreate(ep_group, &tokens_per_expert, 1, mcclInt32,
                    MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_DEVICE,
                    nullptr, num_local_experts);

mcclNDTensor_t dispatch_local_tensors[1] = {tokens_per_expert};

// Dispatch tokens to experts
mcclEpDispatchConfig_t dispatch_config;
mcclEpDispatch(handle, forward_inputs, 3, forward_outputs, 3,
                dispatch_local_tensors, 1, 0, &dispatch_config, stream);

// Expert forward computation
// ... process output_tokens using tokens_per_expert counts ...

// Create expert output tensor
mcclNDTensor_t expert_outputs;
mcclEpTensorCreate(ep_group, &expert_outputs, 2, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_recv_tokens, hidden);

mcclNDTensor_t combined_output;
mcclEpTensorCreate(ep_group, &combined_output, 2, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_tokens, hidden);

mcclNDTensor_t combine_inputs[1] = {expert_outputs};
mcclNDTensor_t combine_outputs[1] = {combined_output};

mcclEpCombine(handle, combine_inputs, 1, combine_outputs, 1,
               nullptr, 0, 0, nullptr, stream);

// === BACKWARD PASS ===
// Use the same handle - routing information is reused

mcclNDTensor_t backward_dispatch_inputs[1] = {grad_combined};
mcclNDTensor_t backward_dispatch_outputs[1] = {grad_at_experts};

mcclEpDispatch(handle, backward_dispatch_inputs, 1, backward_dispatch_outputs, 1,
                nullptr, 0, 0, &dispatch_config, stream);

// Expert backward computation
// ... compute gradients for each expert ...

// Combine gradients
mcclNDTensor_t backward_combine_inputs[2] = {grad_expert_outputs, combine_topk_weights_input};
mcclNDTensor_t backward_combine_outputs[2] = {grad_tokens, combine_topk_weights_output};

mcclEpCombine(handle, backward_combine_inputs, 2, backward_combine_outputs, 2,
               nullptr, 0, 0, nullptr, stream);

// Cleanup
mcclEpHandleDestroy(handle);
mcclEpGroupDestroy(ep_group, stream);
mcclCommDestroy(comm);
musaStreamDestroy(stream);
```

## Example 2: Low Latency Mode - Forward Pass

```c
#include "mccl.h"
#include "mccl_ep.h"
#include "musa_runtime.h"

// Initialize MCCL communicator
mcclComm_t comm;
mcclCommInitRank(&comm, nRanks, id, myRank);

musaStream_t stream;
musaStreamCreate(&stream);

unsigned int top_k = 8;
unsigned int hidden = 4096;
unsigned int num_local_experts = config.num_experts / nRanks;

// Configure for Low Latency mode
mcclEpGroupConfig_t config;
config.version = 1;
config.algorithm = MCCL_EP_ALGO_LOW_LATENCY;
config.num_experts = 256;
config.max_tokens_per_rank = 128;  // Must be set for LL mode
config.token_size_bytes = hidden * 2;  // bfloat16
config.rdma_buffer_size = MCCL_EP_AUTO;     // Auto-size
config.num_qp_per_rank = MCCL_EP_AUTO;      // Auto-size (or specify for LL)
config.num_channels = MCCL_EP_AUTO;         // Auto-size

mcclEpGroup_t ep_group;
mcclEpCreateGroup(&ep_group, comm, &config, stream, my_alloc, my_free);

// Create routing tensor (topk_idx)
mcclNDTensor_t topk_idx;
mcclEpTensorCreate(ep_group, &topk_idx, 2, mcclInt64,
                    MCCL_EP_TENSOR_TAG_TOPK_IDX,
                    nullptr, num_tokens, top_k);

// Create EP handle
mcclEpHandle_t handle;
mcclEpCreateHandle(&handle, ep_group, topk_idx, NULL, 0, NULL, stream);

// === FORWARD PASS ===

// Create input tensor (LL mode uses 1 input)
mcclNDTensor_t input_tokens;
mcclEpTensorCreate(ep_group, &input_tokens, 2, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_tokens, hidden);

mcclNDTensor_t dispatch_inputs[1] = {input_tokens};

// Create output tensor (LL mode: 3D format [num_local_experts, nRanks * max_tokens, hidden])
mcclNDTensor_t output_tokens;
mcclEpTensorCreate(ep_group, &output_tokens, 3, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_local_experts, nRanks * config.max_tokens_per_rank, hidden);

mcclNDTensor_t dispatch_outputs[1] = {output_tokens};

// Create local tensors for LL mode
mcclNDTensor_t tokens_per_expert;
mcclEpTensorCreate(ep_group, &tokens_per_expert, 1, mcclInt32,
                    MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_DEVICE,
                    nullptr, num_local_experts);

mcclNDTensor_t local_tensors[1] = {tokens_per_expert};

// Dispatch tokens to experts (staged execution for overlap)
mcclEpDispatchConfig_t dispatch_config;
dispatch_config.round_scales = 0;

mcclEpDispatch(handle, dispatch_inputs, 1, dispatch_outputs, 1,
                local_tensors, 1, 1 /* send_only */, &dispatch_config, stream);

// Overlap with other computation...
// doOtherWork(stream);

// Wait for dispatch to complete
mcclEpComplete(handle, nullptr, stream);
musaStreamSynchronize(stream);

// Expert forward computation
// Process output_tokens in 3D layout [experts x tokens x hidden]
// Use tokens_per_expert to know how many valid tokens per expert
// ... expertCompute(output_tokens, expert_outputs, tokens_per_expert, stream) ...

// Create expert output tensor (also 3D in LL mode)
mcclNDTensor_t expert_outputs;
mcclEpTensorCreate(ep_group, &expert_outputs, 3, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_local_experts, nRanks * config.max_tokens_per_rank, hidden);

// Create topk_weights for combine
mcclNDTensor_t topk_weights;
mcclEpTensorCreate(ep_group, &topk_weights, 2, mcclFloat32,
                    MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS,
                    nullptr, num_tokens, top_k);

mcclNDTensor_t combine_local_tensors[1] = {topk_weights};

// Combine expert outputs back to original token order
mcclNDTensor_t combined_output;
mcclEpTensorCreate(ep_group, &combined_output, 2, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_tokens, hidden);

mcclNDTensor_t combine_inputs[1] = {expert_outputs};
mcclNDTensor_t combine_outputs[1] = {combined_output};

mcclEpCombine(handle, combine_inputs, 1, combine_outputs, 1,
               combine_local_tensors, 1, 0 /* send_only */, nullptr, stream);

mcclEpComplete(handle, nullptr, stream);
musaStreamSynchronize(stream);

// Cleanup
mcclEpHandleDestroy(handle);
mcclEpGroupDestroy(ep_group, stream);
mcclCommDestroy(comm);
musaStreamDestroy(stream);
```
