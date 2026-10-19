/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

/* Define weak symbols used to allow libnccl_static.a to work with older libcudart_static.a */

extern "C" {

// musaError_t musaStreamGetCaptureInfo_v2(...)         __attribute__((visibility("hidden"))) __attribute((weak));
// musaError_t musaStreamGetCaptureInfo_v2(...)         { return musaErrorStubLibrary; }

// musaError_t musaUserObjectCreate(...)                __attribute__((visibility("hidden"))) __attribute((weak));
// musaError_t musaUserObjectCreate(...)                { return musaErrorStubLibrary; }

// musaError_t musaGraphRetainUserObject(...)           __attribute__((visibility("hidden"))) __attribute((weak));
// musaError_t musaGraphRetainUserObject(...)           { return musaErrorStubLibrary; }

// musaError_t musaStreamUpdateCaptureDependencies(...) __attribute__((visibility("hidden"))) __attribute((weak));
// musaError_t musaStreamUpdateCaptureDependencies(...) { return musaErrorStubLibrary; }

// musaError_t musaGetDriverEntryPoint(...)             __attribute__((visibility("hidden"))) __attribute((weak));
// musaError_t musaGetDriverEntryPoint(...)             { return musaErrorStubLibrary; }

}
