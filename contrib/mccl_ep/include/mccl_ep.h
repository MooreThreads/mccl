/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <musa.h>
#include <mccl.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MCCL_EP_AUTO 0

#define MCCL_EP_MAJOR 0
#define MCCL_EP_MINOR 1
#define MCCL_EP_PATCH 0
#define MCCL_EP_VERSION_CODE (MCCL_EP_MAJOR * 10000 + MCCL_EP_MINOR * 100 + MCCL_EP_PATCH)
#define MCCL_EP_API_VERSION 1
#define MCCL_EP_MAGIC 0xC00FFFEEu
#define MCCL_EP_TENSOR_MAGIC 0xCAFECAFEu

mcclResult_t mcclEpGetVersion(int* version);

typedef enum {
    MCCL_EP_TENSOR_FLAG_NONE = 0,
    MCCL_EP_TENSOR_FLAG_HOST = 1,
} mcclEpTensorFlags_t;

typedef enum {
    MCCL_EP_TENSOR_TAG_NONE = 0,
    MCCL_EP_TENSOR_TAG_TOKENS = 1,
    MCCL_EP_TENSOR_TAG_TOPK_IDX = 2,
    MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS = 3,
    MCCL_EP_TENSOR_TAG_SCALES = 4,
    MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_DEVICE = 5,
    MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_HOST = 6,
    MCCL_EP_TENSOR_TAG_TOKENS_PER_EXPERTS = 7,
} mcclEpTensorTag_t;

typedef enum {
    MCCL_EP_ALGO_LOW_LATENCY = 0,
    MCCL_EP_ALGO_HIGH_THROUGHPUT = 1,
} mcclEpAlgorithm_t;

typedef enum {
    MCCL_EP_LAYOUT_UNSET = 0,
    MCCL_EP_LAYOUT_EXPERT_MAJOR = 1,
    MCCL_EP_LAYOUT_RANK_MAJOR = 2,
    MCCL_EP_LAYOUT_FLAT = 3,
} mcclEpLayout_t;

typedef enum {
    MCCL_EP_FWD_PASS = 0,
    MCCL_EP_BWD_PASS = 1,
    MCCL_EP_PASS_DIR_FORWARD = MCCL_EP_FWD_PASS,
    MCCL_EP_PASS_DIR_BACKWARD = MCCL_EP_BWD_PASS,
} mcclEpPassDir_t;

typedef mcclEpPassDir_t mcclEpPassDirection_t;

typedef struct mcclEpTensor {
    unsigned int size;
    unsigned int magic;
    unsigned int ndim;
    mcclDataType_t datatype;
    void* data;
    mcclWindow_t win_hdl;
    uint64_t win_offset;
    size_t* sizes;

    // MCCL port compatibility: host/device counter tagging for local helper paths.
    mcclEpTensorFlags_t flags;
} mcclEpTensor_t;

#ifdef __cplusplus
#define MCCL_EP_STRUCT_INIT(type, magic_value) type{ (unsigned int)sizeof(type), (magic_value) }
#else
#define MCCL_EP_STRUCT_INIT(type, magic_value) ((type){ (unsigned int)sizeof(type), (magic_value) })
#endif

#define MCCL_EP_TENSOR_INIT MCCL_EP_STRUCT_INIT(mcclEpTensor_t, MCCL_EP_TENSOR_MAGIC)

typedef struct {
    unsigned int size;
    unsigned int magic;
} mcclEpTensorAllocConfig_t;

#define MCCL_EP_TENSOR_ALLOC_CONFIG_INIT MCCL_EP_STRUCT_INIT(mcclEpTensorAllocConfig_t, MCCL_EP_MAGIC)

mcclResult_t mcclEpTensorAlloc(
    mcclEpTensor_t** tensor,
    unsigned int ndim,
    mcclDataType_t datatype,
    const size_t* sizes,
    const mcclEpTensorAllocConfig_t* config
);

mcclResult_t mcclEpTensorDestroy(mcclEpTensor_t* tensor);

typedef musaError_t (*mcclEpAllocFn_t)(void** ptr, size_t size, void* context);
typedef musaError_t (*mcclEpFreeFn_t)(void* ptr, void* context);

typedef struct {
    mcclEpAllocFn_t alloc_fn;
    mcclEpFreeFn_t free_fn;
    void* context;
} mcclEpAllocConfig_t;

typedef struct {
    unsigned int size;
    unsigned int magic;
    unsigned int version;
    mcclEpAlgorithm_t algorithm;
    unsigned int num_experts;
    unsigned int max_dispatch_tokens_per_rank;
    unsigned int max_recv_tokens_per_rank;
    unsigned int max_token_bytes;
    unsigned long int rdma_buffer_size;
    unsigned int num_qp_per_rank;
    unsigned int num_channels;
    unsigned int max_num_sms;
    mcclEpAllocConfig_t alloc;
    unsigned int enable_mask;
    uint64_t timeout_ns;

    // MCCL porting compatibility: accepted as input and folded into num_experts
    // when num_experts is left as zero.
    unsigned int num_experts_per_rank;
    unsigned int num_ranks_per_node;
    unsigned int num_nodes;
    unsigned int use_fp8;
} mcclEpGroupConfig_t;

#define MCCL_EP_GROUP_CONFIG_INIT MCCL_EP_STRUCT_INIT(mcclEpGroupConfig_t, MCCL_EP_MAGIC)

typedef struct mcclEpGroup* mcclEpGroup_t;

mcclResult_t mcclEpCreateGroup(
    mcclEpGroup_t* ep_group,
    mcclComm_t comm,
    const mcclEpGroupConfig_t* config
);

mcclResult_t mcclEpGroupDestroy(mcclEpGroup_t ep_group);

typedef struct {
    unsigned int size;
    unsigned int magic;
    mcclEpTensor_t* expert_counters;
    mcclEpTensor_t* src_rank_counters;
    mcclEpTensor_t* expert_offsets;
    mcclEpTensor_t* recv_total_counter;
} mcclEpLayoutInfo_t;

#define MCCL_EP_LAYOUT_INFO_INIT MCCL_EP_STRUCT_INIT(mcclEpLayoutInfo_t, MCCL_EP_MAGIC)

typedef struct {
    unsigned int size;
    unsigned int magic;
    mcclEpTensor_t* tokens;
    mcclEpTensor_t* topk_weights;
    mcclEpTensor_t* scales;
} mcclEpDispatchInputs_t;

#define MCCL_EP_DISPATCH_INPUTS_INIT MCCL_EP_STRUCT_INIT(mcclEpDispatchInputs_t, MCCL_EP_MAGIC)

typedef struct {
    unsigned int size;
    unsigned int magic;
    mcclEpTensor_t* tokens;
    mcclEpTensor_t* topk_weights;
    mcclEpTensor_t* scales;
    mcclEpTensor_t* topk_idx;
} mcclEpDispatchOutputs_t;

#define MCCL_EP_DISPATCH_OUTPUTS_INIT MCCL_EP_STRUCT_INIT(mcclEpDispatchOutputs_t, MCCL_EP_MAGIC)

typedef struct {
    unsigned int size;
    unsigned int magic;
    mcclEpTensor_t* tokens;
    mcclEpTensor_t* topk_weights;
} mcclEpCombineInputs_t;

#define MCCL_EP_COMBINE_INPUTS_INIT MCCL_EP_STRUCT_INIT(mcclEpCombineInputs_t, MCCL_EP_MAGIC)

typedef struct {
    unsigned int size;
    unsigned int magic;
    mcclEpTensor_t* tokens;
    mcclEpTensor_t* topk_weights;
} mcclEpCombineOutputs_t;

#define MCCL_EP_COMBINE_OUTPUTS_INIT MCCL_EP_STRUCT_INIT(mcclEpCombineOutputs_t, MCCL_EP_MAGIC)

// Backwards-compatible aliases for the intermediate ported API.
typedef mcclEpDispatchInputs_t mcclEpDispatchInput_t;
typedef mcclEpDispatchOutputs_t mcclEpDispatchOutput_t;
typedef mcclEpCombineInputs_t mcclEpCombineInput_t;
typedef mcclEpCombineOutputs_t mcclEpCombineOutput_t;

typedef struct mcclEpHandle* mcclEpHandle_t;

typedef struct {
    unsigned int size;
    unsigned int magic;
    size_t dispatch_output_per_expert_alignment;

    // MCCL porting compatibility.
    unsigned int use_fp8;
    mcclEpPassDir_t pass_direction;
} mcclEpHandleConfig_t;

#define MCCL_EP_HANDLE_CONFIG_INIT MCCL_EP_STRUCT_INIT(mcclEpHandleConfig_t, MCCL_EP_MAGIC)

mcclResult_t mcclEpHandleMemSize(
    mcclEpGroup_t ep_group,
    mcclEpLayout_t layout,
    const mcclEpHandleConfig_t* config,
    size_t* size_out,
    int num_topk
);

mcclResult_t mcclEpInitHandle(
    mcclEpHandle_t* handle,
    mcclEpGroup_t ep_group,
    mcclEpLayout_t layout,
    const mcclEpHandleConfig_t* config,
    int num_topk,
    const mcclEpTensor_t* handle_mem
);

mcclResult_t mcclEpUpdateHandle(
    mcclEpHandle_t handle,
    const mcclEpTensor_t* topk_idx,
    const mcclEpLayoutInfo_t* layout_info,
    musaStream_t stream
);

mcclResult_t mcclEpCreateHandle(
    mcclEpHandle_t* handle,
    mcclEpGroup_t ep_group,
    mcclEpLayout_t layout,
    const mcclEpTensor_t* topk_idx,
    const mcclEpLayoutInfo_t* layout_info,
    const mcclEpHandleConfig_t* config,
    musaStream_t stream
);

mcclResult_t mcclEpHandleDestroy(mcclEpHandle_t handle);

typedef struct {
    unsigned int size;
    unsigned int magic;
    unsigned int send_only;
    unsigned int round_scales;
    mcclEpPassDir_t pass_direction;
} mcclEpDispatchConfig_t;

#define MCCL_EP_DISPATCH_CONFIG_INIT MCCL_EP_STRUCT_INIT(mcclEpDispatchConfig_t, MCCL_EP_MAGIC)

mcclResult_t mcclEpDispatch(
    mcclEpHandle_t handle,
    const mcclEpDispatchInputs_t* inputs,
    const mcclEpDispatchOutputs_t* outputs,
    const mcclEpLayoutInfo_t* layout_info,
    const mcclEpDispatchConfig_t* config,
    musaStream_t stream
);

typedef struct {
    unsigned int size;
    unsigned int magic;
    unsigned int send_only;
    mcclEpPassDir_t pass_direction;
} mcclEpCombineConfig_t;

#define MCCL_EP_COMBINE_CONFIG_INIT MCCL_EP_STRUCT_INIT(mcclEpCombineConfig_t, MCCL_EP_MAGIC)

mcclResult_t mcclEpCombine(
    mcclEpHandle_t handle,
    const mcclEpCombineInputs_t* inputs,
    const mcclEpCombineOutputs_t* outputs,
    const mcclEpCombineConfig_t* config,
    musaStream_t stream
);

typedef struct mcclEpCompleteConfig {
    unsigned int size;
    unsigned int magic;
} mcclEpCompleteConfig_t;

#define MCCL_EP_COMPLETE_CONFIG_INIT MCCL_EP_STRUCT_INIT(mcclEpCompleteConfig_t, MCCL_EP_MAGIC)

mcclResult_t mcclEpComplete(
    mcclEpHandle_t handle,
    const mcclEpCompleteConfig_t* config,
    musaStream_t stream
);

mcclResult_t mcclEpMaskQuery(
    mcclEpGroup_t ep_group,
    int* mask_status,
    musaStream_t stream
);

mcclResult_t mcclEpMaskUpdate(
    mcclEpGroup_t ep_group,
    const int* mask,
    musaStream_t stream
);

mcclResult_t mcclEpMaskClean(
    mcclEpGroup_t ep_group,
    musaStream_t stream
);

mcclResult_t mcclEpGetAsyncError(
    mcclEpGroup_t ep_group,
    int* error_out
);

mcclResult_t mcclEpErrorClear(
    mcclEpGroup_t ep_group
);

mcclResult_t mcclEpHandleGetNumRecvTokens(
    mcclEpHandle_t handle,
    unsigned int* num_recv_tokens
);

// Local compatibility helpers used by this MUSA port's tests and Python wrapper.
typedef struct mcclNDTensor* mcclNDTensor_t;

mcclResult_t mcclEpTensorCreate(
    mcclEpGroup_t ep_group,
    mcclNDTensor_t* tensor,
    unsigned int ndim,
    mcclDataType_t datatype,
    mcclEpTensorTag_t tag,
    void* data,
    unsigned int size0,
    unsigned int size1
#ifdef __cplusplus
    = 1
#endif
    ,
    unsigned int size2
#ifdef __cplusplus
    = 1
#endif
    ,
    unsigned int size3
#ifdef __cplusplus
    = 1
#endif
    ,
    unsigned int size4
#ifdef __cplusplus
    = 1
#endif
);

mcclResult_t mcclEpNDTensorDestroy(
    mcclEpGroup_t ep_group,
    mcclNDTensor_t tensor
);

mcclResult_t mcclEpTensorGetData(
    mcclNDTensor_t tensor,
    void** data
);

mcclResult_t mcclEpTensorGetSizes(
    mcclNDTensor_t tensor,
    const unsigned int** sizes,
    unsigned int* ndim
);

#ifdef __cplusplus
}
#endif
