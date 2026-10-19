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

#ifndef MCCL_TYPES_H_
#define MCCL_TYPES_H_

/* Data types */
typedef enum { mcclInt8       = 0, mcclChar       = 0,
               mcclUint8      = 1,
               mcclInt32      = 2, mcclInt        = 2,
               mcclUint32     = 3,
               mcclInt64      = 4,
               mcclUint64     = 5,
               mcclFloat16    = 6, mcclHalf       = 6,
               mcclFloat32    = 7, mcclFloat      = 7,
               mcclFloat64    = 8, mcclDouble     = 8,
               mcclBfloat16   = 9,
} mcclDataType_t;

#endif
