/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "test_common.h"

int main(int argc, char** argv) {
    EpTestContext ctx;
    ctx.init(&argc, &argv, /*max_tokens=*/4, /*hidden=*/16, /*topk=*/1);

    TestTensor topk = make_topk_idx(ctx, ctx.max_tokens);
    mcclEpHandle_t h = nullptr;
    TEST_MCCL(mcclEpCreateHandle(&h, ctx.group, MCCL_EP_LAYOUT_FLAT,
                                 topk.desc, nullptr, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));

    run_ht_roundtrip(ctx, h, topk, ctx.max_tokens, /*backward_combine=*/true);

    TEST_MCCL(mcclEpHandleDestroy(h));
    destroy_tensor(&topk);
    if (ctx.rank == 0) printf("test_ht_bwd PASSED\n");
    ctx.finalize();
    return 0;
}
