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

#ifndef MCCL_CHECKS_H_
#define MCCL_CHECKS_H_

#include "debug.h"

// Check MUSA RT calls
#define MUSACHECK(cmd) do {                                 \
    musaError_t err = cmd;                                  \
    if( err != musaSuccess ) {                              \
        WARN("Musa failure '%s'", musaGetErrorString(err)); \
        return mcclUnhandledMusaError;                      \
    }                                                       \
} while(false)

#define MUSACHECKGOTO(cmd, RES, label) do {                 \
    musaError_t err = cmd;                                  \
    if( err != musaSuccess ) {                              \
        WARN("Musa failure '%s'", musaGetErrorString(err)); \
        RES = mcclUnhandledMusaError;                       \
        goto label;                                         \
    }                                                       \
} while(false)

// Report failure but clear error and continue
#define MUSACHECKIGNORE(cmd) do {  \
    musaError_t err = cmd;         \
    if( err != musaSuccess ) {     \
        INFO(MCCL_ALL,"%s:%d Musa failure '%s'", __FILE__, __LINE__, musaGetErrorString(err)); \
        (void) musaGetLastError(); \
    }                              \
} while(false)

#include <errno.h>
// Check system calls
#define SYSCHECK(statement, name) do { \
  int retval; \
  SYSCHECKSYNC((statement), name, retval); \
  if (retval == -1) { \
    WARN("Call to " name " failed: %s", strerror(errno)); \
    return mcclSystemError; \
  } \
} while (false)

#define SYSCHECKSYNC(statement, name, retval) do { \
  retval = (statement); \
  if (retval == -1 && (errno == EINTR || errno == EWOULDBLOCK || errno == EAGAIN)) { \
    INFO(MCCL_ALL,"Call to " name " returned %s, retrying", strerror(errno)); \
  } else { \
    break; \
  } \
} while(true)

#define SYSCHECKGOTO(statement, name, RES, label) do { \
  int retval; \
  SYSCHECKSYNC((statement), name, retval); \
  if (retval == -1) { \
    WARN("Call to " name " failed: %s", strerror(errno)); \
    RES = mcclSystemError; \
    goto label; \
  } \
} while (0)

// Pthread calls don't set errno and never return EINTR.
#define PTHREADCHECK(statement, name) do { \
  int retval = (statement); \
  if (retval != 0) { \
    WARN("Call to " name " failed: %s", strerror(retval)); \
    return mcclSystemError; \
  } \
} while (0)

#define PTHREADCHECKGOTO(statement, name, RES, label) do { \
  int retval = (statement); \
  if (retval != 0) { \
    WARN("Call to " name " failed: %s", strerror(retval)); \
    RES = mcclSystemError; \
    goto label; \
  } \
} while (0)

#define NEQCHECK(statement, value) do {   \
  if ((statement) != value) {             \
    /* Print the back trace*/             \
    INFO(MCCL_ALL,"%s:%d -> %d (%s)", __FILE__, __LINE__, mcclSystemError, strerror(errno));    \
    return mcclSystemError;     \
  }                             \
} while (0)

#define NEQCHECKGOTO(statement, value, RES, label) do { \
  if ((statement) != value) { \
    /* Print the back trace*/ \
    RES = mcclSystemError;    \
    INFO(MCCL_ALL,"%s:%d -> %d (%s)", __FILE__, __LINE__, RES, strerror(errno));    \
    goto label; \
  } \
} while (0)

#define EQCHECK(statement, value) do {    \
  if ((statement) == value) {             \
    /* Print the back trace*/             \
    INFO(MCCL_ALL,"%s:%d -> %d (%s)", __FILE__, __LINE__, mcclSystemError, strerror(errno));    \
    return mcclSystemError;     \
  }                             \
} while (0)

#define EQCHECKGOTO(statement, value, RES, label) do { \
  if ((statement) == value) { \
    /* Print the back trace*/ \
    RES = mcclSystemError;    \
    INFO(MCCL_ALL,"%s:%d -> %d (%s)", __FILE__, __LINE__, RES, strerror(errno));    \
    goto label; \
  } \
} while (0)

// Propagate errors up
#define MCCLCHECK(call) do { \
  mcclResult_t RES = call; \
  if (RES != mcclSuccess && RES != mcclInProgress) { \
    /* Print the back trace*/ \
    if (mcclDebugNoWarn == 0) INFO(MCCL_ALL,"%s:%d -> %d", __FILE__, __LINE__, RES);    \
    return RES; \
  } \
} while (0)

#define MCCLCHECKGOTO(call, RES, label) do { \
  RES = call; \
  if (RES != mcclSuccess && RES != mcclInProgress) { \
    /* Print the back trace*/ \
    if (mcclDebugNoWarn == 0) INFO(MCCL_ALL,"%s:%d -> %d", __FILE__, __LINE__, RES);    \
    goto label; \
  } \
} while (0)

#define MCCLCHECKNOWARN(call, FLAGS) do { \
  mcclResult_t RES; \
  NOWARN(RES = call, FLAGS); \
  if (RES != mcclSuccess && RES != mcclInProgress) { \
    return RES; \
  } \
} while (0)

#define MCCLCHECKGOTONOWARN(call, RES, label, FLAGS) do { \
  NOWARN(RES = call, FLAGS); \
  if (RES != mcclSuccess && RES != mcclInProgress) { \
    goto label; \
  } \
} while (0)

#define MCCLWAIT(call, cond, abortFlagPtr) do {         \
  uint32_t* tmpAbortFlag = (abortFlagPtr);     \
  mcclResult_t RES = call;                \
  if (RES != mcclSuccess && RES != mcclInProgress) {               \
    if (mcclDebugNoWarn == 0) INFO(MCCL_ALL,"%s:%d -> %d", __FILE__, __LINE__, RES);    \
    return mcclInternalError;             \
  }                                       \
  if (__atomic_load(tmpAbortFlag, __ATOMIC_ACQUIRE)) NEQCHECK(*tmpAbortFlag, 0); \
} while (!(cond))

#define MCCLWAITGOTO(call, cond, abortFlagPtr, RES, label) do { \
  uint32_t* tmpAbortFlag = (abortFlagPtr);             \
  RES = call;                             \
  if (RES != mcclSuccess && RES != mcclInProgress) {               \
    if (mcclDebugNoWarn == 0) INFO(MCCL_ALL,"%s:%d -> %d", __FILE__, __LINE__, RES);    \
    goto label;                           \
  }                                       \
  if (__atomic_load(tmpAbortFlag, __ATOMIC_ACQUIRE)) NEQCHECKGOTO(*tmpAbortFlag, 0, RES, label); \
} while (!(cond))

#define MCCLCHECKTHREAD(a, args) do { \
  if (((args)->ret = (a)) != mcclSuccess && (args)->ret != mcclInProgress) { \
    INFO(MCCL_INIT,"%s:%d -> %d [Async thread]", __FILE__, __LINE__, (args)->ret); \
    return args; \
  } \
} while(0)

#define MUSACHECKTHREAD(a) do { \
  if ((a) != musaSuccess) { \
    INFO(MCCL_INIT,"%s:%d -> %d [Async thread]", __FILE__, __LINE__, args->ret); \
    args->ret = mcclUnhandledMusaError; \
    return args; \
  } \
} while(0)

#endif
