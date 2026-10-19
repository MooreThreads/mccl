/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

#ifndef MCCL_RMA_PLUGIN_H_
#define MCCL_RMA_PLUGIN_H_

#include "mccl_rma.h"

mcclResult_t mcclRmaPluginAcquire(uint64_t commId, void** rmaContext,
                                  mcclRma_t** rma, int* version, int* pluginIndex);
mcclResult_t mcclRmaPluginRelease(int pluginIndex, void* rmaContext);
mcclResult_t mcclRmaPluginGetDevCount(int pluginIndex, int* nPhysDevs);

extern mcclRma_t mcclRmaIbProxy;

#endif
