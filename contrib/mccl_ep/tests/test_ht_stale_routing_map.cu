/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "test_common.h"

int main(int argc, char** argv) {
    EpTestContext ctx;
    ctx.init(&argc, &argv, /*max_tokens=*/4, /*hidden=*/16, /*topk=*/1);

    TestTensor topk_full = make_topk_idx(ctx, 4);
    TestTensor topk_one = make_topk_idx(ctx, 1);

    mcclEpHandle_t h = nullptr;
    TEST_MCCL(mcclEpInitHandle(&h, ctx.group, MCCL_EP_LAYOUT_FLAT,
                               nullptr, ctx.topk, nullptr));
    TEST_CHECK(h != nullptr);

    TEST_MCCL(mcclEpUpdateHandle(h, topk_full.desc, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    unsigned int first_recv = query_num_recv(h);
    TEST_CHECK(first_recv > 1u);
    run_ht_roundtrip(ctx, h, topk_full, 4);

    TEST_MCCL(mcclEpUpdateHandle(h, topk_one.desc, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    unsigned int num_recv = query_num_recv(h);
    if (num_recv == 0u || num_recv >= first_recv) {
        fprintf(stderr, "Rank %d stale routing check failed: first recv=%u second recv=%u\n",
                ctx.rank, first_recv, num_recv);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    run_ht_roundtrip(ctx, h, topk_one, 1);

    TEST_MCCL(mcclEpHandleDestroy(h));
    destroy_tensor(&topk_one);
    destroy_tensor(&topk_full);

    if (ctx.rank == 0) printf("test_ht_stale_routing_map PASSED\n");
    ctx.finalize();
    return 0;
}
