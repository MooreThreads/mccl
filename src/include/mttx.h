/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_MTTX_H_
#define MCCL_MTTX_H_

#include "mttx3/mttx3.hpp"

#include "param.h"

#if __cpp_constexpr >= 201304L && !defined(MTTX3_CONSTEXPR_IF_CPP14)
#define MTTX3_CONSTEXPR_IF_CPP14 constexpr
#else
#define MTTX3_CONSTEXPR_IF_CPP14
#endif

// Define all MCCL-provided static schema IDs here (avoid duplicates).
#define MTTX_SID_CommInitRank         0
#define MTTX_SID_CommInitAll          1
#define MTTX_SID_CommDestroy          2 // same schema as MTTX_SID_CommInitRank
#define MTTX_SID_CommAbort            3 // same schema as MTTX_SID_CommInitRank
#define MTTX_SID_AllGather            4
#define MTTX_SID_AllReduce            5
#define MTTX_SID_Broadcast            6
#define MTTX_SID_ReduceScatter        7
#define MTTX_SID_Reduce               8
#define MTTX_SID_Send                 9
#define MTTX_SID_Recv                 10
#define MTTX_SID_CommInitRankConfig   11 // same schema as MTTX_SID_CommInitRank
#define MTTX_SID_CommInitRankScalable 12 // same schema as MTTX_SID_CommInitRank
#define MTTX_SID_CommSplit            13
#define MTTX_SID_CommFinalize         14
#define MTTX_SID_CommShrink           15
#define MTTX_SID_AlltoAll             16
#define MTTX_SID_Gather               17
#define MTTX_SID_Scatter              18
#define MTTX_SID_CommRevoke           19 // same schema as MTTX_SID_CommInitRank
#define MTTX_SID_CommGrow             20
// When adding new schema IDs, DO NOT re-use/overlap with the enum schema ID below!

// Define static schema ID for the reduction operation.
#define MTTX_PAYLOAD_ENTRY_MCCL_REDOP 21 + MTTX_PAYLOAD_ENTRY_TYPE_SCHEMA_ID_STATIC_START

extern const mttxDomainHandle_t mcclNvtxDomainHandle;

struct mccl_domain{static constexpr char const* name{"MCCL"};};

extern int64_t mcclParamNvtxDisable();

/// @brief Register an MTTX payload schema for static-size payloads.
class payload_schema {
 public:
  explicit payload_schema(const mttxPayloadSchemaEntry_t entries[], size_t numEntries,
    const uint64_t schemaId, const size_t size) noexcept
  {
    schema_attr.payloadStaticSize = size;
    schema_attr.entries = entries;
    schema_attr.numEntries = numEntries;
    schema_attr.schemaId = schemaId;
    mttxPayloadSchemaRegister(mttx3::domain::get<mccl_domain>(), &schema_attr);
  }

  payload_schema() = delete;
  ~payload_schema() = default;
  payload_schema(payload_schema const&) = default;
  payload_schema& operator=(payload_schema const&) = default;
  payload_schema(payload_schema&&) = default;
  payload_schema& operator=(payload_schema&&) = default;

 private:
  mttxPayloadSchemaAttr_t schema_attr{
    MTTX_PAYLOAD_SCHEMA_ATTR_TYPE |
    MTTX_PAYLOAD_SCHEMA_ATTR_ENTRIES |
    MTTX_PAYLOAD_SCHEMA_ATTR_NUM_ENTRIES |
    MTTX_PAYLOAD_SCHEMA_ATTR_STATIC_SIZE |
    MTTX_PAYLOAD_SCHEMA_ATTR_SCHEMA_ID,
    nullptr, /* schema name is not needed */
    MTTX_PAYLOAD_SCHEMA_TYPE_STATIC,
    MTTX_PAYLOAD_SCHEMA_FLAG_NONE,
    nullptr, 0, 0, 0, 0, nullptr};
};

class mcclOptionalNvtxScopedRange
{
 public:
  void push(const mttx3::event_attributes& attr) noexcept {
    // pushed must not be true already, but it's too expensive to check
    pushed = true;
    mttxDomainRangePushEx(mttx3::domain::get<mccl_domain>(), attr.get());
  }

  ~mcclOptionalNvtxScopedRange() noexcept {
    if (!pushed) {
      return;
    }
    mttxDomainRangePop(mttx3::domain::get<mccl_domain>());
  }

  mcclOptionalNvtxScopedRange() = default;
  mcclOptionalNvtxScopedRange(mcclOptionalNvtxScopedRange const&) = delete;
  mcclOptionalNvtxScopedRange& operator=(mcclOptionalNvtxScopedRange const&) = delete;
  mcclOptionalNvtxScopedRange(mcclOptionalNvtxScopedRange&&) = delete;
  mcclOptionalNvtxScopedRange& operator=(mcclOptionalNvtxScopedRange&&) = delete;

 private:
  bool pushed = false;
};

// Convenience macro to give the payload parameters a scope.
#define MTTX3_PAYLOAD(...) __VA_ARGS__

// Create MTTX push/pop range with parameters
// @param N MCCL API name without the `mccl` prefix.
// @param T name of the used MTTX payload schema without "Schema" suffix.
// @param P payload parameters/entries
#define MTTX3_FUNC_WITH_PARAMS(N, T, P)                                                          \
  mcclOptionalNvtxScopedRange mttx3_range__;                                                     \
  if (!mcclParamNvtxDisable())                                                                   \
  {                                                                                              \
    constexpr uint64_t schemaId = MTTX_PAYLOAD_ENTRY_TYPE_SCHEMA_ID_STATIC_START + MTTX_SID_##N; \
    static const payload_schema                                                                  \
        schema{T##Schema, std::extent<decltype(T##Schema)>::value - 1, schemaId, sizeof(T)};     \
    static ::mttx3::v1::registered_string_in<mccl_domain> const mttx3_func_name__{__func__};     \
    const T _payload = {P};                                                                      \
    mttxPayloadData_t mttx3_bpl__[] = {{schemaId, sizeof(_payload), &_payload}};                 \
    ::mttx3::v1::event_attributes const mttx3_func_attr__{mttx3_func_name__, mttx3_bpl__};       \
    mttx3_range__.push(mttx3_func_attr__);                                                       \
  }

#define MCCL_MTTX3_FUNC_RANGE \
  mcclOptionalNvtxScopedRange mttx3_range__; \
  if (!mcclParamNvtxDisable()) { \
    static ::mttx3::v1::registered_string_in<mccl_domain> const mttx3_func_name__{__func__}; \
    static ::mttx3::v1::event_attributes const mttx3_func_attr__{mttx3_func_name__}; \
    mttx3_range__.push(mttx3_func_attr__); \
  }

/// @brief Creates an MTTX range with extended payload using the RAII pattern.
/// @tparam PayloadType Data type of the payload.
template <typename PayloadType>
class mcclOptionalNvtxPayloadRange {
 public:
  void push(const mttx3::event_attributes& attr) noexcept {
    // pushed must not be true already, but it's too expensive to check
    pushed = true;
    mttxDomainRangePushEx(mttx3::domain::get<mccl_domain>(), attr.get());
  }

  ~mcclOptionalNvtxPayloadRange() noexcept {
    if (!pushed) {
      return;
    }
    if (payloadData.payload) {
      mttxRangePopPayload(mttx3::domain::get<mccl_domain>(), &payloadData, 1);
    } else {
      mttxDomainRangePop(mttx3::domain::get<mccl_domain>());
    }
  }

  void setPayloadData(const uint64_t schemaId) noexcept
  {
    payloadData = {schemaId, sizeof(PayloadType), &payload};
  }

  mcclOptionalNvtxPayloadRange() = default;
  mcclOptionalNvtxPayloadRange(mcclOptionalNvtxPayloadRange const&) = delete;
  mcclOptionalNvtxPayloadRange& operator=(mcclOptionalNvtxPayloadRange const&) = delete;
  mcclOptionalNvtxPayloadRange(mcclOptionalNvtxPayloadRange&&) = delete;
  mcclOptionalNvtxPayloadRange& operator=(mcclOptionalNvtxPayloadRange&&) = delete;

  // Holds the payload data.
  PayloadType payload{};

  bool isPushed() const noexcept {
    return pushed;
  }

 private:
  bool pushed = false;
  mttxPayloadData_t payloadData = {MTTX_PAYLOAD_ENTRY_TYPE_INVALID, 0, NULL};
};

// Create an MTTX range with the function name as the range name. Use RAII pattern.
// @param T Type ID of the MTTX payload (pointer for variable-size payloads).
#define MTTX3_RANGE(T)                                                                       \
  mcclOptionalNvtxPayloadRange<T> mttx3_range__;                                             \
  if (!mcclParamNvtxDisable())                                                               \
  {                                                                                          \
    static ::mttx3::v1::registered_string_in<mccl_domain> const mttx3_func_name__{__func__}; \
    ::mttx3::v1::event_attributes const mttx3_func_attr__{mttx3_func_name__};                \
    mttx3_range__.push(mttx3_func_attr__);                                                   \
  }

// Add static-size payload to the MTTX range created with `MTTX3_RANGE()`,
// which must be in this or an outer scope.
// @param N MCCL API name without the `mccl` prefix.
// @param S name of the used MTTX payload schema.
// @param P payload parameters/entries
#define MTTX3_RANGE_ADD_PAYLOAD(N, S, P) do { \
  if (!mttx3_range__.isPushed()) { \
    break; \
  } \
  constexpr uint64_t schema_id = MTTX_PAYLOAD_ENTRY_TYPE_SCHEMA_ID_STATIC_START + MTTX_SID_##N; \
  static const payload_schema schema{S, std::extent<decltype(S)>::value - 1, schema_id, \
    sizeof(mttx3_range__.payload)}; \
  mttx3_range__.payload = {P}; \
  mttx3_range__.setPayloadData(schema_id); \
} while (0)

extern void initNvtxRegisteredEnums();

#endif
