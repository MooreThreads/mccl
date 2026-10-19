/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef UTILS_H_
#define UTILS_H_

#include "musa_runtime.h"
#include "mccl.h"
#include "mccl_utils.h"
#include <stdio.h>
#include <stdlib.h>

#ifdef MPI_SUPPORT
#include "mpi.h"
#include "mpi_utils.h"
#else
#include <pthread.h>
#include <unistd.h>
#endif

/**
 * Broadcast MCCL unique ID
 *
 * Broadcasts the MCCL unique ID from the root rank to all other ranks.
 * Uses MPI_Bcast in MPI mode and pthread barrier in pthread mode.
 *
 * @param root      Root rank that holds the MCCL unique ID
 * @param my_rank   Current rank or thread id
 * @param arg       Pointer to MCCL unique ID to broadcast
 *
 * @return 0 on success, non-zero on error
 */
int util_broadcast(int root, int my_rank, mcclUniqueId *arg);

/** Synchronize all ranks in the example launcher. */
int util_barrier_all(void);

/** Return the number of physical nodes participating in the example. */
int util_num_nodes(void);

/**
 * Run the given MCCL example in parallel
 *
 * This function performs the complete MCCL example lifecycle:
 * 1. Initialize backend (MPI or pthread)
 * 2. Execute MCCL communicator setup function
 * 3. Cleanup of all resources
 *
 * @param argc              Command line argument count
 * @param argv              Command line arguments
 * @param mcclExample       Function pointer to example-specific MCCL setup
 *
 * @return 0 on success, non-zero on error
 */
int run_example(int argc, char *argv[],
                void *(*mcclExample)(int, int, int, int));

#endif // UTILS_H_
