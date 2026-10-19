/*************************************************************************
 * Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Algorithm expression semantics follow NVIDIA NCCL v2.32.3-1.
 ************************************************************************/
#include "collconfig.h"
#include "config_compat.h"
#include "plugin/mccl_tuner.h"
#include <string>
#include <strings.h>

mcclResult_t mcclParseCollConfig(const mcclCollConfig_t* config, mcclCollConfig_t* out) {
  *out = MCCL_COLLCONFIG_INITIALIZER;
  if (config == nullptr) {
    out->size = 0;
    return mcclSuccess;
  }
  size_t size;
  memcpy(&size, config, sizeof(size));
  if (size < offsetof(mcclCollConfig_t, magic) + sizeof(out->magic)) return mcclInvalidArgument;
#define READ(field) mcclConfigReadField(config, size, offsetof(mcclCollConfig_t, field), &out->field)
  READ(magic); READ(version);
  if (out->magic != MCCL_API_MAGIC) return mcclInvalidArgument;
  READ(ext); READ(minCTAs); READ(maxCTAs); READ(mtlsCTAs); READ(cgaClusterSize);
  READ(algSelection); READ(forceAlgSelection); READ(CTAPolicy);
  READ(userProfilerTag); READ(launchCompletionEvent);
#undef READ
  if (out->forceAlgSelection != 0 && out->forceAlgSelection != 1) return mcclInvalidArgument;
  if (out->CTAPolicy != MCCL_CONFIG_UNDEF_INT &&
      (out->CTAPolicy < 0 || out->CTAPolicy >
       (MCCL_CTA_POLICY_DEFAULT | MCCL_CTA_POLICY_EFFICIENCY | MCCL_CTA_POLICY_ZERO)))
    return mcclInvalidArgument;
  // Unknown vendor options have no effect. Do not retain caller-owned list storage.
  out->ext = nullptr;
  return mcclSuccess;
}

int mcclCollConfigResolve(int64_t env, int perCall, int comm, int lo, int hi) {
  if (env >= lo && env <= hi) return int(env);
  if (perCall >= lo && perCall <= hi) return perCall;
  return comm;
}

int mcclCollConfigCTAPolicy(int perCall, int comm, bool envOverride) {
  if (envOverride || perCall == MCCL_CONFIG_UNDEF_INT) return comm;
  if (perCall & MCCL_CTA_POLICY_ZERO) perCall &= ~MCCL_CTA_POLICY_EFFICIENCY;
  return perCall;
}

bool mcclCollConfigIsolate(const mcclCollConfig_t* c) {
  return c->size != 0 && (c->minCTAs != MCCL_CONFIG_UNDEF_INT ||
      c->maxCTAs != MCCL_CONFIG_UNDEF_INT || c->mtlsCTAs != MCCL_CONFIG_UNDEF_INT ||
      c->cgaClusterSize != MCCL_CONFIG_UNDEF_INT ||
      (c->algSelection && c->algSelection[0]) || c->launchCompletionEvent);
}

namespace {
struct Algorithm { const char* name; int bit; unsigned functions; };
constexpr unsigned ar = 1u << mcclFuncAllReduce, ag = 1u << mcclFuncAllGather;
constexpr unsigned rs = 1u << mcclFuncReduceScatter;
constexpr unsigned all = ar | ag | rs | (1u << mcclFuncBroadcast) | (1u << mcclFuncReduce);
// Bits match algorithm * MCCL_NUM_PROTOCOLS + protocol, not device function IDs.
const Algorithm algorithms[] = {
  {"TREE_LL", 0, ar}, {"TREE_LL128", 1, ar}, {"TREE_SIMPLE", 2, ar},
  {"RING_LL", 3, all}, {"RING_LL128", 4, all}, {"RING_SIMPLE", 5, all},
  {"COLLNET_DIRECT_SIMPLE", 8, ar|ag|rs}, {"COLLNET_CHAIN_SIMPLE", 11, ar},
  {"MTLS_SIMPLE", 14, ar|ag|rs}, {"MTLSTREE_SIMPLE", 17, ar},
  {"NVLS_SIMPLE", 14, ar|ag|rs}, {"NVLSTREE_SIMPLE", 17, ar},
  {"PAT_SIMPLE", 20, ag|rs},
  // Recognize upstream SYMK names even while MCCL's symmetric scheduler is
  // disabled. Mixed expressions such as RING,SYMK and ^SYMK must still work;
  // availability is checked by the tuner, separately from expression syntax.
  {"SYMK_AGxLL_R", 21, ar}, {"SYMK_AGxLLMC_R", 22, ar},
  {"SYMK_RSxTmaLD_AGxTmaST", 23, ar}, {"SYMK_RSxLD_AGxST", 24, ar},
  {"SYMK_RSxLDMC_AGxSTMC", 25, ar},
  {"SYMK_LL", 26, ag}, {"SYMK_LLMC", 27, ag}, {"SYMK_TmaST", 28, ag},
  {"SYMK_ST", 29, ag}, {"SYMK_TmaSTMC", 30, ag}, {"SYMK_STMC", 31, ag},
  {"SYMK_RailRing_LsaSTMC", 32, ag},
  {"SYMK_LL", 33, rs}, {"SYMK_TmaLD", 34, rs}, {"SYMK_LD", 35, rs},
  {"SYMK_LDMC", 36, rs}, {"SYMK_RailA2A_LsaLD", 37, rs},
  {"SYMK_RailA2A_LsaLDMC", 38, rs},
};

mcclResult_t parse(const char* text, uint64_t* out) {
  std::string s;
  for (const char* p = text; *p; ++p)
    if (*p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') s += *p;
  uint64_t allBits = 0;
  for (const auto& a : algorithms) allBits |= 1ull << a.bit;
  *out = 0;
  if (s.empty()) return mcclSuccess;
  char* terms = nullptr;
  for (char* term = strtok_r(&s[0], ",", &terms); term; term = strtok_r(nullptr, ",", &terms)) {
    uint64_t termMask = allBits;
    int n = 0;
    char* factors = nullptr;
    for (char* factor = strtok_r(term, "+", &factors); factor; factor = strtok_r(nullptr, "+", &factors)) {
      bool neg = *factor == '^';
      const char* tag = factor + neg;
      if (!*tag) return mcclInvalidArgument;
      uint64_t m = 0;
      for (const auto& a : algorithms)
        if (strncasecmp(a.name, tag, strlen(tag)) == 0) m |= 1ull << a.bit;
      if (!m) return mcclInvalidArgument;
      termMask &= neg ? allBits & ~m : m;
      ++n;
    }
    if (!n || !termMask) return mcclInvalidArgument;
    *out |= termMask;
  }
  return mcclSuccess;
}
}

mcclResult_t mcclCollConfigAlgMask(const mcclCollConfig_t* c, mcclFunc_t func, uint64_t* mask) {
  *mask = 0;
  if (!c->algSelection || !c->algSelection[0]) return mcclSuccess;
  uint64_t parsed = 0, valid = 0;
  mcclResult_t ret = parse(c->algSelection, &parsed);
  for (const auto& a : algorithms)
    if (a.functions & (1u << func)) valid |= 1ull << a.bit;
  parsed &= valid;
  if (ret != mcclSuccess || !parsed) return c->forceAlgSelection ? mcclInvalidArgument : mcclSuccess;
  *mask = parsed;
  return mcclSuccess;
}
