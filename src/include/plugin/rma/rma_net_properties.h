/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

// RMA ABI dependency only. This does not upgrade the Net plugin.
#ifndef MCCL_RMA_NET_PROPERTIES_H_
#define MCCL_RMA_NET_PROPERTIES_H_
#include "mccl_net.h"

#define MCCL_NET_MAX_DEVS_PER_NIC_V12 8
#define MCCL_NET_ID_UNDEF -1
#define MCCL_NET_MR_FLAG_SIGNAL_NEVER_RESET (1 << 1)

typedef struct {
  int ndevs;
  int devs[MCCL_NET_MAX_DEVS_PER_NIC_V12];
} mcclNetVDeviceProps_v12_t;

typedef struct {
  char* name;                      // Used mostly for logging.
  char* pciPath;                   // Path to the PCI device in /sys.
  uint64_t guid;                   // Unique identifier for the NIC chip. Important for
                                   // cards with multiple PCI functions (Physical or virtual).
  int ptrSupport;                  // [MCCL_PTR_HOST|MCCL_PTR_MUSA|MCCL_PTR_DMABUF]
  int regIsGlobal;                 // regMr is not tied to a particular comm
  int forceFlush;                  // Force a flush on receives
  int speed;                       // Port speed in Mbps.
  int port;                        // Port number.
  float latency;                   // Network latency
  int maxComms;                    // Maximum number of comms we can create
  int maxRecvs;                    // Maximum number of grouped receives.
  mcclNetDeviceType netDeviceType; // Network offload type
  int netDeviceVersion;            // Version number for network offload
  mcclNetVDeviceProps_v12_t vProps;
  size_t maxP2pBytes;              // Max transfer size for point-to-point operations
  size_t maxCollBytes;             // Max transfer size for collective operations
  int maxMultiRequestSize;         // Maximum number of requests supported in a single multi-request.
  int16_t railId;                  // rail ID associated with the netdev
  int16_t planeId;                 //  plane ID associated with the netdev
} mcclNetProperties_v12_t;
#endif
