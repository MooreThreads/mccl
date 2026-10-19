/*************************************************************************
 * Copyright (c) 2015-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information
 ************************************************************************/

#ifndef MCCL_USDT_H_
#define MCCL_USDT_H_

#if defined(ENABLE_USDT) && defined(__has_include)
#if __has_include(<sys/sdt.h>)
#include <sys/sdt.h>
#define MCCL_USDT_AVAILABLE 1
#endif
#endif

#ifndef MCCL_USDT_AVAILABLE
#define MCCL_USDT_AVAILABLE 0
#endif

#if MCCL_USDT_AVAILABLE
#define MCCL_USDT_PROBE(name) STAP_PROBE(mccl, name)
#define MCCL_USDT_PROBE1(name, a0) STAP_PROBE1(mccl, name, a0)
#define MCCL_USDT_PROBE2(name, a0, a1) STAP_PROBE2(mccl, name, a0, a1)
#define MCCL_USDT_PROBE3(name, a0, a1, a2) STAP_PROBE3(mccl, name, a0, a1, a2)
#define MCCL_USDT_PROBE4(name, a0, a1, a2, a3) STAP_PROBE4(mccl, name, a0, a1, a2, a3)
#define MCCL_USDT_PROBE5(name, a0, a1, a2, a3, a4) STAP_PROBE5(mccl, name, a0, a1, a2, a3, a4)
#define MCCL_USDT_PROBE6(name, a0, a1, a2, a3, a4, a5) STAP_PROBE6(mccl, name, a0, a1, a2, a3, a4, a5)
#define MCCL_USDT_PROBE7(name, a0, a1, a2, a3, a4, a5, a6) STAP_PROBE7(mccl, name, a0, a1, a2, a3, a4, a5, a6)
#define MCCL_USDT_PROBE8(name, a0, a1, a2, a3, a4, a5, a6, a7) STAP_PROBE8(mccl, name, a0, a1, a2, a3, a4, a5, a6, a7)
#define MCCL_USDT_PROBE9(name, a0, a1, a2, a3, a4, a5, a6, a7, a8) STAP_PROBE9(mccl, name, a0, a1, a2, a3, a4, a5, a6, a7, a8)

#define MCCL_EBPF_USDT_PROBE(name) STAP_PROBE(mccl_ebpf, name)
#define MCCL_EBPF_USDT_PROBE1(name, a0) STAP_PROBE1(mccl_ebpf, name, a0)
#define MCCL_EBPF_USDT_PROBE2(name, a0, a1) STAP_PROBE2(mccl_ebpf, name, a0, a1)
#define MCCL_EBPF_USDT_PROBE3(name, a0, a1, a2) STAP_PROBE3(mccl_ebpf, name, a0, a1, a2)
#define MCCL_EBPF_USDT_PROBE4(name, a0, a1, a2, a3) STAP_PROBE4(mccl_ebpf, name, a0, a1, a2, a3)
#define MCCL_EBPF_USDT_PROBE5(name, a0, a1, a2, a3, a4) STAP_PROBE5(mccl_ebpf, name, a0, a1, a2, a3, a4)
#define MCCL_EBPF_USDT_PROBE6(name, a0, a1, a2, a3, a4, a5) STAP_PROBE6(mccl_ebpf, name, a0, a1, a2, a3, a4, a5)
#define MCCL_EBPF_USDT_PROBE7(name, a0, a1, a2, a3, a4, a5, a6) STAP_PROBE7(mccl_ebpf, name, a0, a1, a2, a3, a4, a5, a6)
#define MCCL_EBPF_USDT_PROBE8(name, a0, a1, a2, a3, a4, a5, a6, a7) STAP_PROBE8(mccl_ebpf, name, a0, a1, a2, a3, a4, a5, a6, a7)
#define MCCL_EBPF_USDT_PROBE9(name, a0, a1, a2, a3, a4, a5, a6, a7, a8) STAP_PROBE9(mccl_ebpf, name, a0, a1, a2, a3, a4, a5, a6, a7, a8)
#else
#define MCCL_USDT_PROBE(name) do {} while (0)
#define MCCL_USDT_PROBE1(name, a0) do {} while (0)
#define MCCL_USDT_PROBE2(name, a0, a1) do {} while (0)
#define MCCL_USDT_PROBE3(name, a0, a1, a2) do {} while (0)
#define MCCL_USDT_PROBE4(name, a0, a1, a2, a3) do {} while (0)
#define MCCL_USDT_PROBE5(name, a0, a1, a2, a3, a4) do {} while (0)
#define MCCL_USDT_PROBE6(name, a0, a1, a2, a3, a4, a5) do {} while (0)
#define MCCL_USDT_PROBE7(name, a0, a1, a2, a3, a4, a5, a6) do {} while (0)
#define MCCL_USDT_PROBE8(name, a0, a1, a2, a3, a4, a5, a6, a7) do {} while (0)
#define MCCL_USDT_PROBE9(name, a0, a1, a2, a3, a4, a5, a6, a7, a8) do {} while (0)
#define MCCL_EBPF_USDT_PROBE(name) do {} while (0)
#define MCCL_EBPF_USDT_PROBE1(name, a0) do {} while (0)
#define MCCL_EBPF_USDT_PROBE2(name, a0, a1) do {} while (0)
#define MCCL_EBPF_USDT_PROBE3(name, a0, a1, a2) do {} while (0)
#define MCCL_EBPF_USDT_PROBE4(name, a0, a1, a2, a3) do {} while (0)
#define MCCL_EBPF_USDT_PROBE5(name, a0, a1, a2, a3, a4) do {} while (0)
#define MCCL_EBPF_USDT_PROBE6(name, a0, a1, a2, a3, a4, a5) do {} while (0)
#define MCCL_EBPF_USDT_PROBE7(name, a0, a1, a2, a3, a4, a5, a6) do {} while (0)
#define MCCL_EBPF_USDT_PROBE8(name, a0, a1, a2, a3, a4, a5, a6, a7) do {} while (0)
#define MCCL_EBPF_USDT_PROBE9(name, a0, a1, a2, a3, a4, a5, a6, a7, a8) do {} while (0)
#endif

#endif
