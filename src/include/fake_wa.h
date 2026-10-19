/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef MCCL_FAKE_WA_H_
#define MCCL_FAKE_WA_H_

#include <musa_runtime.h>
#include <musa_fp16.h>
#include <musa_bf16.h>
#include <musa_fp8.h>
#include <dlfcn.h>
#include <driver_types.h>

// based on 
/*

Package: musa
Status: install ok installed
Priority: optional
Section: graphics
Installed-Size: 856451
Maintainer: Moore Threads
Architecture: amd64
Version: 2025.07.04-59347-Ubuntu+5835b1b59
Replaces: mtsnd, mtgpu, musa-wine, musa_all-in-one, linux-firmware, musa (<< 3.0.0)
Depends: libdrm2 (>= 2.4.97), dkms
Conflicts: mtsnd, mtgpu, musa-wine, musa_all-in-one
Description: Moore Threads MUSA driver
Homepage: https://developer.mthreads.com/

musa_runtime:
{
        "version":      "4.2.1",
        "git branch":   "HEAD",
        "git tag":      "No tag",
        "commit id":    "e87b26394164238dd6521c46a9bf2b61d294bcd8",
        "commit date":  "2025-07-03 19:56:49 +0800"
}
*/

#if !defined(MUSART_VERSION) || MUSART_VERSION < 50000
// alloc.h
// https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html

// init.cc
// https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html
static musaError_t musaMemPoolCreate ( musaMemPool_t* memPool, const musaMemPoolProps* poolProps ){
    return (musaError_t)(0);
}
static musaError_t musaMemPoolDestroy ( musaMemPool_t memPool ){
    return (musaError_t)(0);
}
static musaError_t musaMemPoolSetAttribute ( musaMemPool_t memPool, musaMemPoolAttr attr, void* value ){
    return (musaError_t)(0);
}


// musawrap.cc
// https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DRIVER__ENTRY__POINT.html
#if !defined(MUSART_VERSION) || MUSART_VERSION < 40308
static musaError_t musaGetDriverEntryPointByVersion ( const char* symbol, void** funcPtr, unsigned int  musaVersion, unsigned long long flags, musaDriverEntryPointQueryResult* driverStatus = NULL ){
    return (musaError_t)(0);
}


static void* g_libdriver = nullptr;
static const char* g_libdriver_name = "libmusart.so";
typedef musaError_t (MUSAAPI *PFN_musaGetDriverEntryPoint)(
    const char* symbol,
    void** funcPtr,
    unsigned long long flags, 
    enum musaDriverEntryPointQueryResult *driverStatus);

static PFN_musaGetDriverEntryPoint real_musaGetDriverEntryPoint = nullptr;

static musaError_t myGetDriverEntryPoint(const char* symbol, void** funcPtr, unsigned long long flags, enum musaDriverEntryPointQueryResult *driverStatus) {
    if (!g_libdriver) {
        g_libdriver = dlopen(g_libdriver_name, RTLD_NOW);
        if (!g_libdriver) {
            WARN("Failed to open %s", g_libdriver_name); 
            return musaErrorUnknown;
        }
        // find real musaGetDriverEntryPoint
        real_musaGetDriverEntryPoint = reinterpret_cast<PFN_musaGetDriverEntryPoint>(
            dlsym(g_libdriver, "musaGetDriverEntryPoint"));
    }

    if (real_musaGetDriverEntryPoint) {
        return real_musaGetDriverEntryPoint(symbol, funcPtr, flags, driverStatus);
    } else {
        // fallback  dlsym  Driver API
        void* sym = dlsym(g_libdriver, symbol);
        if (!sym) {
            WARN("Failed to open %s", g_libdriver_name); 
            return musaErrorUnknown;
        }
        *funcPtr = sym;
        // printf("fallback dlsym driver api %s\n", symbol);
        return musaSuccess;
    }
}

static musaError_t musaGetDriverEntryPoint(const char *symbol, void **funcPtr, unsigned long long flags, enum musaDriverEntryPointQueryResult *driverStatus) {
    return myGetDriverEntryPoint(symbol, funcPtr, flags, driverStatus);
}
#endif
#endif

// musawrap.cc
// nvls.cc / mtls.cc
// https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MULTICAST.html
// MUresult MUSAAPI muMulticastCreate(MUmemGenericAllocationHandle *mcHandle, const MUmulticastObjectProp *prop);
// MUresult MUSAAPI muMulticastUnbind(MUmemGenericAllocationHandle mcHandle, MUdevice dev, size_t mcOffset, size_t size);
// MUresult MUSAAPI muMulticastAddDevice(MUmemGenericAllocationHandle mcHandle, MUdevice dev);
// MUresult MUSAAPI muMulticastGetGranularity(size_t *granularity, const MUmulticastObjectProp *prop, MUmulticastGranularity_flags option);
// MUresult MUSAAPI muMulticastBindAddr(MUmemGenericAllocationHandle mcHandle, size_t mcOffset, MUdeviceptr memptr, size_t size, unsigned long long flags);
// MUresult MUSAAPI muMulticastBindMem(MUmemGenericAllocationHandle mcHandle, size_t mcOffset, MUmemGenericAllocationHandle memHandle, size_t memOffset, size_t size, unsigned long long flags);

// Stub implementations for muMulticast* functions when driver doesn't support them
static inline MUresult MUSAAPI muMulticastCreate(MUmemGenericAllocationHandle *mcHandle, const MUmulticastObjectProp *prop) {
    (void)mcHandle; (void)prop;
    return MUSA_ERROR_NOT_SUPPORTED;
}
typedef MUresult (MUSAAPI *PFN_muMulticastCreate_v12010)(MUmemGenericAllocationHandle *mcHandle, const MUmulticastObjectProp *prop);
static PFN_muMulticastCreate_v12010 pfn_muMulticastCreate;

static inline MUresult MUSAAPI muMulticastUnbind(MUmemGenericAllocationHandle mcHandle, MUdevice dev, size_t mcOffset, size_t size) {
    (void)mcHandle; (void)dev; (void)mcOffset; (void)size;
    return MUSA_ERROR_NOT_SUPPORTED;
}
typedef MUresult (MUSAAPI *PFN_muMulticastUnbind_v12010)(MUmemGenericAllocationHandle mcHandle, MUdevice dev, size_t mcOffset, size_t size);
static PFN_muMulticastUnbind_v12010 pfn_muMulticastUnbind;

static inline MUresult MUSAAPI muMulticastAddDevice(MUmemGenericAllocationHandle mcHandle, MUdevice dev) {
    (void)mcHandle; (void)dev;
    return MUSA_ERROR_NOT_SUPPORTED;
}
typedef MUresult (MUSAAPI *PFN_muMulticastAddDevice_v12010)(MUmemGenericAllocationHandle mcHandle, MUdevice dev);
static PFN_muMulticastAddDevice_v12010 pfn_muMulticastAddDevice;

static inline MUresult MUSAAPI muMulticastGetGranularity(size_t *granularity, const MUmulticastObjectProp *prop, MUmulticastGranularity_flags option) {
    (void)granularity; (void)prop; (void)option;
    return MUSA_ERROR_NOT_SUPPORTED;
}
typedef MUresult (MUSAAPI *PFN_muMulticastGetGranularity_v12010)(size_t *granularity, const MUmulticastObjectProp *prop, MUmulticastGranularity_flags option);
static PFN_muMulticastGetGranularity_v12010 pfn_muMulticastGetGranularity;

static inline MUresult MUSAAPI muMulticastBindAddr(MUmemGenericAllocationHandle mcHandle, size_t mcOffset, MUdeviceptr memptr, size_t size, unsigned long long flags) {
    (void)mcHandle; (void)mcOffset; (void)memptr; (void)size; (void)flags;
    return MUSA_ERROR_NOT_SUPPORTED;
}
typedef MUresult (MUSAAPI *PFN_muMulticastBindAddr_v12010)(MUmemGenericAllocationHandle mcHandle, size_t mcOffset, MUdeviceptr memptr, size_t size, unsigned long long flags);
static PFN_muMulticastBindAddr_v12010 pfn_muMulticastBindAddr;

static inline MUresult MUSAAPI muMulticastBindMem(MUmemGenericAllocationHandle mcHandle, size_t mcOffset, MUmemGenericAllocationHandle memHandle, size_t memOffset, size_t size, unsigned long long flags) {
    (void)mcHandle; (void)mcOffset; (void)memHandle; (void)memOffset; (void)size; (void)flags;
    return MUSA_ERROR_NOT_SUPPORTED;
}
typedef MUresult (MUSAAPI *PFN_muMulticastBindMem_v12010)(MUmemGenericAllocationHandle mcHandle, size_t mcOffset, MUmemGenericAllocationHandle memHandle, size_t memOffset, size_t size, unsigned long long flags);
static PFN_muMulticastBindMem_v12010 pfn_muMulticastBindMem;


// // MUresult MUSAAPI muMemGetHandleForAddressRange(void *handle, MUdeviceptr dptr, size_t size, MUmemRangeHandleType handleType, unsigned long long flags);
// typedef MUresult (MUSAAPI *PFN_muMemGetHandleForAddressRange_v11070)(void *handle, MUdeviceptr dptr, size_t size, MUmemRangeHandleType handleType, unsigned long long flags);
// static PFN_muMemGetHandleForAddressRange_v11070 pfn_muMemGetHandleForAddressRange;


// transport/nvls.cc mtls.cc
// #include <cassert> --> use of undeclared identifier 'assert'


// Todo list
/*
enqueue.cc : 
    1561  #if MUSART_VERSION >= 11080 && 0 // Todo fix version compitable
    MUlaunchAttribute
    MU_LAUNCH_ATTRIBUTE_MTLINK_UTIL_CENTRIC_SCHEDULING

enhcompat.cc :
    9 // enum musaError_t { musaErrorStubLibrary = 34 };

transport.h
    57 CONNECT_SIZE 256 -> 384 (256+128)
*/



#endif //MCCL_FAKE_WA_H_
