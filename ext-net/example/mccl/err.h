/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_ERR_H_
#define MCCL_ERR_H_

/* Error type for plugins */
typedef enum { mcclSuccess                 =  0,
               mcclUnhandledMusaError      =  1,
               mcclSystemError             =  2,
               mcclInternalError           =  3,
               mcclInvalidArgument         =  4,
               mcclInvalidUsage            =  5,
               mcclRemoteError             =  6 } mcclResult_t;

#endif
