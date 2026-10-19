/*
 * Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "test_common.h"

static void test_create_handle(EpTestContext& ctx) {
    TestTensor topk = make_topk_idx(ctx, ctx.max_tokens);
    mcclEpHandle_t h = nullptr;
    TEST_MCCL(mcclEpCreateHandle(&h, ctx.group, MCCL_EP_LAYOUT_FLAT,
                                 topk.desc, nullptr, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    TEST_CHECK(h != nullptr);
    run_ht_roundtrip(ctx, h, topk, ctx.max_tokens);
    TEST_MCCL(mcclEpHandleDestroy(h));
    destroy_tensor(&topk);
}

static void test_init_update(EpTestContext& ctx) {
    TestTensor topk = make_topk_idx(ctx, ctx.max_tokens);
    mcclEpHandle_t h = nullptr;
    TEST_MCCL(mcclEpInitHandle(&h, ctx.group, MCCL_EP_LAYOUT_FLAT,
                               nullptr, ctx.topk, nullptr));
    TEST_CHECK(h != nullptr);
    TEST_MCCL(mcclEpUpdateHandle(h, topk.desc, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    TEST_CHECK(query_num_recv(h) == static_cast<unsigned int>(ctx.max_tokens));
    run_ht_roundtrip(ctx, h, topk, ctx.max_tokens);
    TEST_MCCL(mcclEpHandleDestroy(h));
    destroy_tensor(&topk);
}

static void test_two_updates(EpTestContext& ctx) {
    TestTensor topk = make_topk_idx(ctx, ctx.max_tokens);
    mcclEpHandle_t h = nullptr;
    TEST_MCCL(mcclEpInitHandle(&h, ctx.group, MCCL_EP_LAYOUT_FLAT,
                               nullptr, ctx.topk, nullptr));
    TEST_MCCL(mcclEpUpdateHandle(h, topk.desc, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    run_ht_roundtrip(ctx, h, topk, ctx.max_tokens);
    TEST_MCCL(mcclEpUpdateHandle(h, topk.desc, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    TEST_CHECK(query_num_recv(h) == static_cast<unsigned int>(ctx.max_tokens));
    run_ht_roundtrip(ctx, h, topk, ctx.max_tokens);
    TEST_MCCL(mcclEpHandleDestroy(h));
    destroy_tensor(&topk);
}

static void test_caller_owned_handle_mem(EpTestContext& ctx) {
    TestTensor topk = make_topk_idx(ctx, ctx.max_tokens);
    size_t handle_mem_size = 0;
    TEST_MCCL(mcclEpHandleMemSize(ctx.group, MCCL_EP_LAYOUT_FLAT, nullptr,
                                  &handle_mem_size, ctx.topk));
    TEST_CHECK(handle_mem_size > 0);
    TestTensor handle_mem = make_device_tensor(mcclUint8, {handle_mem_size});

    mcclEpHandle_t h = nullptr;
    TEST_MCCL(mcclEpInitHandle(&h, ctx.group, MCCL_EP_LAYOUT_FLAT,
                               nullptr, ctx.topk, handle_mem.desc));
    TEST_CHECK(h != nullptr);
    TEST_MCCL(mcclEpUpdateHandle(h, topk.desc, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    run_ht_roundtrip(ctx, h, topk, ctx.max_tokens);
    TEST_MCCL(mcclEpHandleDestroy(h));

    // Caller still owns handle_mem after handle destruction.
    TEST_MUSA(musaMemset(handle_mem.data, 0, handle_mem_size));
    destroy_tensor(&handle_mem);
    destroy_tensor(&topk);
}

int main(int argc, char** argv) {
    EpTestContext ctx;
    ctx.init(&argc, &argv, /*max_tokens=*/4, /*hidden=*/16, /*topk=*/1);
    test_create_handle(ctx);
    test_init_update(ctx);
    test_two_updates(ctx);
    test_caller_owned_handle_mem(ctx);
    if (ctx.rank == 0) printf("test_lifecycle PASSED\n");
    ctx.finalize();
    return 0;
}
