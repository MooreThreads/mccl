/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "test_common.h"

int main(int argc, char** argv) {
    TEST_MPI(MPI_Init(&argc, &argv));
    int rank = 0;
    TEST_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &rank));

    int device_count = 0;
    TEST_MUSA(musaGetDeviceCount(&device_count));
    TEST_CHECK(device_count > 0);
    TEST_MUSA(musaSetDevice(rank % device_count));

    size_t sizes[2] = {4, 16};
    mcclEpTensor_t* t = nullptr;
    TEST_MCCL(mcclEpTensorAlloc(&t, 2, mcclBfloat16, sizes, nullptr));
    TEST_CHECK(t != nullptr);
    TEST_CHECK(t->data == nullptr);
    TEST_CHECK(t->ndim == 2);
    TEST_CHECK(t->datatype == mcclBfloat16);
    TEST_CHECK(t->sizes != sizes);
    sizes[0] = 99;
    TEST_CHECK(t->sizes[0] == 4);
    TEST_CHECK(t->sizes[1] == 16);
    TEST_MCCL(mcclEpTensorDestroy(t));

    void* d = nullptr;
    TEST_MUSA(musaMalloc(&d, 64));
    size_t one_dim[1] = {64};
    TEST_MCCL(mcclEpTensorAlloc(&t, 1, mcclUint8, one_dim, nullptr));
    t->data = d;
    TEST_MCCL(mcclEpTensorDestroy(t));
    // Destroying the descriptor must not free caller-owned data.
    TEST_MUSA(musaMemset(d, 0, 64));
    TEST_MUSA(musaFree(d));

    if (rank == 0) printf("test_tensor_create PASSED\n");
    TEST_MPI(MPI_Finalize());
    return 0;
}
