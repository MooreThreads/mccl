/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
* Copyright 2021-2023  NVIDIA Corporation.  All rights reserved.
*
* Licensed under the Apache License v2.0 with LLVM Exceptions.
* See https://llvm.org/LICENSE.txt for license information.
* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
*/

#ifndef MTTX_EXT_IMPL_PAYLOAD_GUARD
#error Never include this file directly -- it is automatically included by mtToolsExtPayload.h (except when MTTX_NO_IMPL is defined).
#endif

typedef void* mttx_payload_pointer_type;

#if (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L)
#include <uchar.h>
#include <stdalign.h>
#endif

/* `alignof` is available as of C11 or C++11. */
#if (defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)) || (defined(__cplusplus) && __cplusplus >= 201103L)

#define mttx_alignof(type) alignof(type)
#define mttx_alignof2(type,tname) alignof(type)

#else /* (__STDC_VERSION__ >= 201112L) || (__cplusplus >= 201103L) */

/* Create helper structs to determine type alignment. */
#define MKTYPEDEF(type) typedef struct {char c; type d;} _mttx_##type
#define MKTYPEDEF2(type,tname) typedef struct {char c; type d;} _mttx_##tname

MKTYPEDEF(char);
MKTYPEDEF2(unsigned char, uchar);
MKTYPEDEF(short);
MKTYPEDEF2(unsigned short, ushort);
MKTYPEDEF(int);
MKTYPEDEF2(unsigned int, uint);
MKTYPEDEF(long);
MKTYPEDEF2(unsigned long, ulong);
MKTYPEDEF2(long long, longlong);
MKTYPEDEF2(unsigned long long, ulonglong);

MKTYPEDEF(int8_t);
MKTYPEDEF(uint8_t);
MKTYPEDEF(int16_t);
MKTYPEDEF(uint16_t);
MKTYPEDEF(int32_t);
MKTYPEDEF(uint32_t);
MKTYPEDEF(int64_t);
MKTYPEDEF(uint64_t);

MKTYPEDEF(float);
MKTYPEDEF(double);
MKTYPEDEF2(long double, longdouble);

MKTYPEDEF(size_t);
MKTYPEDEF(mttx_payload_pointer_type);

MKTYPEDEF(wchar_t);

/* `char8_t` is available as of C++20 or C23 */
#if (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L) || (defined(__cplusplus) && __cplusplus >= 201811L)
    MKTYPEDEF(char8_t);
#endif

/* `char16_t` and `char32_t` are available as of C++11 or C11 */
#if (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L) || (defined(__cplusplus) && __cplusplus >= 200704L)
    MKTYPEDEF(char16_t);
    MKTYPEDEF(char32_t);
#endif

/* C requires to include stddef.h to use `offsetof` */
#ifndef __cplusplus
#include <stddef.h>
#endif

#define mttx_alignof(tname) offsetof(_mttx_##tname, d)
#define mttx_alignof2(type, tname) offsetof(_mttx_##tname, d)

#endif /*  __STDC_VERSION__ >= 201112L */

#undef MKTYPEDEF
#undef MKTYPEDEF2

/*
 * Helper array to get the alignment for each predefined C/C++ language type.
 * The order of entries must match the values in`enum mttxPayloadSchemaEntryType`.
 *
 * In C++, `const` variables use internal linkage by default, but we need it to
 * be public (extern) since weak declarations must be public.
 */
MTTX_LINKONCE_DEFINE_GLOBAL
#ifdef __cplusplus
extern
#endif
const mttxPayloadEntryTypeInfo_t
MTTX_EXT_PAYLOAD_VERSIONED_ID(mttxExtPayloadTypeInfo)[MTTX_PAYLOAD_ENTRY_TYPE_INFO_ARRAY_SIZE] =
{
    /* The first entry contains this array's length and the size of each entry in this array. */
    {MTTX_PAYLOAD_ENTRY_TYPE_INFO_ARRAY_SIZE, sizeof(mttxPayloadEntryTypeInfo_t)},

    /*** C integer types ***/
    /* MTTX_PAYLOAD_ENTRY_TYPE_CHAR */   {sizeof(char), mttx_alignof(char)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_UCHAR */  {sizeof(unsigned char), mttx_alignof2(unsigned char, uchar)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_SHORT */  {sizeof(short), mttx_alignof(short)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_USHORT */ {sizeof(unsigned short), mttx_alignof2(unsigned short, ushort)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_INT */    {sizeof(int), mttx_alignof(int)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_UINT */   {sizeof(unsigned int), mttx_alignof2(unsigned int, uint)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_LONG */   {sizeof(long), mttx_alignof(long)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_ULONG */  {sizeof(unsigned long), mttx_alignof2(unsigned long, ulong)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_LONGLONG */  {sizeof(long long), mttx_alignof2(long long, longlong)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_ULONGLONG */ {sizeof(unsigned long long), mttx_alignof2(unsigned long long,ulonglong)},

    /*** Integer types with explicit size ***/
    /* MTTX_PAYLOAD_ENTRY_TYPE_INT8 */   {sizeof(int8_t),   mttx_alignof(int8_t)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_UINT8 */  {sizeof(uint8_t),  mttx_alignof(uint8_t)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_INT16 */  {sizeof(int16_t),  mttx_alignof(int16_t)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_UINT16 */ {sizeof(uint16_t), mttx_alignof(uint16_t)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_INT32 */  {sizeof(int32_t),  mttx_alignof(int32_t)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_UINT32 */ {sizeof(uint32_t), mttx_alignof(uint32_t)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_INT64 */  {sizeof(int64_t),  mttx_alignof(int64_t)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_UINT64 */ {sizeof(uint64_t), mttx_alignof(uint64_t)},

    /*** C floating point types ***/
    /* MTTX_PAYLOAD_ENTRY_TYPE_FLOAT */      {sizeof(float),       mttx_alignof(float)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_DOUBLE */     {sizeof(double),      mttx_alignof(double)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_LONGDOUBLE */ {sizeof(long double), mttx_alignof2(long double, longdouble)},

    /* MTTX_PAYLOAD_ENTRY_TYPE_SIZE */    {sizeof(size_t),       mttx_alignof(size_t)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_ADDRESS */ {sizeof(mttx_payload_pointer_type), mttx_alignof(mttx_payload_pointer_type)},

    /*** Special character types ***/
    /* MTTX_PAYLOAD_ENTRY_TYPE_WCHAR */ {sizeof(wchar_t), mttx_alignof(wchar_t)},

#if (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L) || (defined(__cplusplus) && __cplusplus >= 201811L)
    /* MTTX_PAYLOAD_ENTRY_TYPE_CHAR8 */ {sizeof(char8_t), mttx_alignof(char8_t)},
#else
    /* MTTX_PAYLOAD_ENTRY_TYPE_CHAR8 */ {0, 0},
#endif

#if (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L) || (defined(__cplusplus) && __cplusplus >= 200704L)
    /* MTTX_PAYLOAD_ENTRY_TYPE_CHAR16 */ {sizeof(char16_t), mttx_alignof(char16_t)},
    /* MTTX_PAYLOAD_ENTRY_TYPE_CHAR32 */ {sizeof(char32_t), mttx_alignof(char32_t)}
#else
    /* MTTX_PAYLOAD_ENTRY_TYPE_CHAR16 */ {0, 0},
    /* MTTX_PAYLOAD_ENTRY_TYPE_CHAR32 */ {0, 0}
#endif
};

#undef mttx_alignof
#undef mttx_alignof2
