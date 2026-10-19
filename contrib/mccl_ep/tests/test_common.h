/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <unistd.h>

#include "musa_runtime.h"
#include "mccl.h"
#include "mccl_ep.h"
#include "mpi.h"

#define TEST_MPI(cmd) do { \
    int e_ = (cmd); \
    if (e_ != MPI_SUCCESS) { \
        fprintf(stderr, "MPI failure %s:%d code=%d\n", __FILE__, __LINE__, e_); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

#define TEST_MUSA(cmd) do { \
    musaError_t e_ = (cmd); \
    if (e_ != musaSuccess) { \
        fprintf(stderr, "MUSA failure %s:%d %s\n", __FILE__, __LINE__, musaGetErrorString(e_)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

#define TEST_MCCL(cmd) do { \
    mcclResult_t r_ = (cmd); \
    if (r_ != mcclSuccess) { \
        fprintf(stderr, "MCCL failure %s:%d %s\n", __FILE__, __LINE__, mcclGetErrorString(r_)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

#define TEST_CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "CHECK failure %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

namespace testing {
class Test {
public:
    virtual ~Test() = default;
protected:
    virtual void SetUp() {}
    virtual void TearDown() {}
};

using TestFunc = void (*)();

struct TestEntry {
    const char* suite;
    const char* name;
    TestFunc func;
};

static inline std::vector<TestEntry>& registry() {
    static std::vector<TestEntry> tests;
    return tests;
}

static inline bool register_test(const char* suite, const char* name, TestFunc func) {
    registry().push_back({suite, name, func});
    return true;
}

static inline void InitGoogleTest(int*, char***) {}
static inline void InitGoogleTest(int*, char**) {}
} // namespace testing

class TestCheckStream {
public:
    TestCheckStream(bool ok, const char* file, int line, const char* expr)
        : ok_(ok) {
        if (!ok_) {
            fprintf(stderr, "CHECK failure %s:%d: %s", file, line, expr);
        }
    }

    ~TestCheckStream() {
        if (!ok_) {
            fprintf(stderr, "\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    template<typename T>
    TestCheckStream& operator<<(const T& v) {
        if (!ok_) fprintf(stderr, " %s", to_string(v).c_str());
        return *this;
    }

private:
    template<typename T>
    static std::string to_string(const T& v) {
        char buf[128];
        if constexpr (std::is_integral<T>::value) {
            snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v));
            return std::string(buf);
        } else if constexpr (std::is_floating_point<T>::value) {
            snprintf(buf, sizeof(buf), "%g", static_cast<double>(v));
            return std::string(buf);
        } else if constexpr (std::is_pointer<T>::value) {
            snprintf(buf, sizeof(buf), "%p", static_cast<const void*>(v));
            return std::string(buf);
        } else {
            return std::string("<value>");
        }
    }

    bool ok_;
};

#define EXPECT_EQ(a, b) TestCheckStream(((a) == (b)), __FILE__, __LINE__, #a " == " #b)
#define ASSERT_EQ(a, b) EXPECT_EQ(a, b)
#define EXPECT_NE(a, b) TestCheckStream(((a) != (b)), __FILE__, __LINE__, #a " != " #b)
#define ASSERT_NE(a, b) EXPECT_NE(a, b)
#define EXPECT_GE(a, b) TestCheckStream(((a) >= (b)), __FILE__, __LINE__, #a " >= " #b)
#define ASSERT_GE(a, b) EXPECT_GE(a, b)
#define EXPECT_LT(a, b) TestCheckStream(((a) < (b)), __FILE__, __LINE__, #a " < " #b)
#define ASSERT_LT(a, b) EXPECT_LT(a, b)
#define EXPECT_TRUE(a) TestCheckStream(static_cast<bool>(a), __FILE__, __LINE__, #a)
#define ASSERT_TRUE(a) EXPECT_TRUE(a)
#define EXPECT_NEAR(a, b, tol) TestCheckStream((std::fabs((a) - (b)) <= (tol)), __FILE__, __LINE__, #a " ~= " #b)

#define TEST_F(Fixture, Name) \
class Fixture##_##Name##_Test : public Fixture { \
public: \
    void TestBody(); \
    static void Run() { \
        Fixture##_##Name##_Test t; \
        t.SetUp(); \
        t.TestBody(); \
        t.TearDown(); \
    } \
}; \
static bool Fixture##_##Name##_registered = \
    testing::register_test(#Fixture, #Name, &Fixture##_##Name##_Test::Run); \
void Fixture##_##Name##_Test::TestBody()

static inline int RUN_ALL_TESTS() {
    for (const auto& test : testing::registry()) {
        if (test.func != nullptr) test.func();
    }
    return 0;
}

#define MCCL_ASSERT(x) ASSERT_EQ((x), mcclSuccess)
#define MUSA_ASSERT(x) ASSERT_EQ((x), musaSuccess)

static musaError_t test_ep_malloc(void** ptr, size_t size, void* context) {
    (void)context;
    return musaMalloc(ptr, size);
}

static musaError_t test_ep_free(void* ptr, void* context) {
    (void)context;
    return musaFree(ptr);
}

static inline uint64_t test_host_hash(const char* s) {
    uint64_t h = 5381;
    for (int c = 0; s[c] != '\0'; ++c) h = ((h << 5) + h) + static_cast<uint64_t>(c);
    return h;
}

static inline uint16_t test_float_to_bf16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t rounding_bias = 0x00007fffu + ((x >> 16) & 1u);
    return static_cast<uint16_t>((x + rounding_bias) >> 16);
}

static inline float test_bf16_to_float(uint16_t v) {
    uint32_t x = static_cast<uint32_t>(v) << 16;
    float f;
    memcpy(&f, &x, sizeof(f));
    return f;
}

template<typename... Dims>
static inline mcclResult_t epTensorCreate(
    mcclEpTensor_t** t, unsigned int ndim, mcclDataType_t dtype, void* data, Dims... dims)
{
    const size_t sizes[] = {static_cast<size_t>(dims)...};
    mcclResult_t r = mcclEpTensorAlloc(t, ndim, dtype, sizes, nullptr);
    if (r != mcclSuccess) return r;
    (*t)->data = data;
    return mcclSuccess;
}

static inline size_t test_dtype_size(mcclDataType_t dtype) {
    switch (dtype) {
        case mcclInt8:
        case mcclUint8:
        case mcclFloat8e4m3:
        case mcclFloat8e5m2:
            return 1;
        case mcclFloat16:
        case mcclBfloat16:
            return 2;
        case mcclInt32:
        case mcclUint32:
        case mcclFloat32:
            return 4;
        case mcclInt64:
        case mcclUint64:
        case mcclFloat64:
            return 8;
        default:
            TEST_CHECK(false && "unsupported dtype");
            return 0;
    }
}

struct TestTensor {
    mcclEpTensor_t* desc = nullptr;
    void* data = nullptr;
    size_t bytes = 0;
};

static inline TestTensor make_device_tensor(mcclDataType_t dtype, std::initializer_list<size_t> dims) {
    TestTensor t;
    std::vector<size_t> sizes(dims);
    TEST_CHECK(!sizes.empty());
    size_t elems = 1;
    for (size_t d : sizes) elems *= d;
    t.bytes = elems * test_dtype_size(dtype);
    TEST_MUSA(musaMalloc(&t.data, std::max<size_t>(t.bytes, 1)));
    TEST_MCCL(mcclEpTensorAlloc(&t.desc, static_cast<unsigned int>(sizes.size()), dtype, sizes.data(), nullptr));
    t.desc->data = t.data;
    return t;
}

static inline void destroy_tensor(TestTensor* t) {
    if (t == nullptr) return;
    if (t->desc != nullptr) {
        TEST_MCCL(mcclEpTensorDestroy(t->desc));
        t->desc = nullptr;
    }
    if (t->data != nullptr) {
        TEST_MUSA(musaFree(t->data));
        t->data = nullptr;
    }
    t->bytes = 0;
}

struct EpTestContext {
    int rank = -1;
    int nranks = -1;
    int local_rank = 0;
    int experts_per_rank = 2;
    int num_experts = 0;
    int max_tokens = 0;
    int hidden = 0;
    int topk = 1;
    mcclComm_t comm = nullptr;
    mcclEpGroup_t group = nullptr;
    musaStream_t stream = nullptr;

    void init(int* argc, char*** argv, int max_tokens_in, int hidden_in, int topk_in = 1) {
        max_tokens = max_tokens_in;
        hidden = hidden_in;
        topk = topk_in;

        TEST_MPI(MPI_Init(argc, argv));
        TEST_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
        TEST_MPI(MPI_Comm_size(MPI_COMM_WORLD, &nranks));
        TEST_CHECK(nranks >= 2);
        TEST_CHECK(topk > 0 && topk <= experts_per_rank);
        num_experts = nranks * experts_per_rank;

        char hostname[256] = {};
        gethostname(hostname, sizeof(hostname));
        for (size_t i = 0; i < sizeof(hostname); ++i) {
            if (hostname[i] == '.') {
                hostname[i] = '\0';
                break;
            }
        }
        std::vector<uint64_t> hashes(nranks);
        uint64_t local_hash = test_host_hash(hostname);
        TEST_MPI(MPI_Allgather(&local_hash, sizeof(local_hash), MPI_BYTE,
                               hashes.data(), sizeof(local_hash), MPI_BYTE,
                               MPI_COMM_WORLD));
        for (int r = 0; r < rank; ++r) {
            if (hashes[r] == local_hash) ++local_rank;
        }

        int device_count = 0;
        TEST_MUSA(musaGetDeviceCount(&device_count));
        TEST_CHECK(device_count > 0);
        local_rank %= device_count;
        TEST_MUSA(musaSetDevice(local_rank));
        TEST_MUSA(musaStreamCreate(&stream));

        mcclUniqueId id;
        if (rank == 0) TEST_MCCL(mcclGetUniqueId(&id));
        TEST_MPI(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
        TEST_MCCL(mcclCommInitRank(&comm, nranks, id, rank));

        mcclEpGroupConfig_t cfg = MCCL_EP_GROUP_CONFIG_INIT;
        cfg.version = 1;
        cfg.algorithm = MCCL_EP_ALGO_HIGH_THROUGHPUT;
        cfg.num_experts = static_cast<unsigned int>(num_experts);
        cfg.num_experts_per_rank = static_cast<unsigned int>(experts_per_rank);
        cfg.max_dispatch_tokens_per_rank = static_cast<unsigned int>(max_tokens);
        cfg.max_recv_tokens_per_rank = MCCL_EP_AUTO;
        cfg.max_token_bytes = static_cast<unsigned int>(hidden * test_dtype_size(mcclBfloat16));
        cfg.rdma_buffer_size = MCCL_EP_AUTO;
        cfg.num_qp_per_rank = MCCL_EP_AUTO;
        cfg.num_channels = MCCL_EP_AUTO;
        cfg.alloc.alloc_fn = test_ep_malloc;
        cfg.alloc.free_fn = test_ep_free;
        TEST_MCCL(mcclEpCreateGroup(&group, comm, &cfg));
        TEST_MUSA(musaStreamSynchronize(stream));
    }

    void finalize() {
        if (group != nullptr) {
            TEST_MCCL(mcclEpGroupDestroy(group));
            group = nullptr;
        }
        if (stream != nullptr) {
            TEST_MUSA(musaStreamDestroy(stream));
            stream = nullptr;
        }
        if (comm != nullptr) {
            TEST_MCCL(mcclCommDestroy(comm));
            comm = nullptr;
        }
        TEST_MPI(MPI_Finalize());
    }
};

static int g_rank = -1;
static int g_nranks = -1;
static int g_local_rank = 0;
static mcclComm_t g_comm = nullptr;
static mcclEpGroup_t g_ep_group = nullptr;
static mcclEpGroup_t g_ep_group_em = nullptr;
static musaStream_t g_stream = nullptr;

static constexpr int kNumTokens = 4;
static constexpr int kNumExperts = 8;
static constexpr int kHidden = 16;
static constexpr int kTopK = 1;
static constexpr int kMaxRecvSlots = 16;

static inline int expert_for_token(int i) {
    return (g_rank * kNumTokens + i) % kNumExperts;
}

static inline int detect_local_rank_from_hostname(int rank, int nranks) {
    char hostname[256] = {};
    gethostname(hostname, sizeof(hostname));
    for (size_t i = 0; i < sizeof(hostname); ++i) {
        if (hostname[i] == '.') {
            hostname[i] = '\0';
            break;
        }
    }

    std::vector<uint64_t> hashes(nranks);
    uint64_t local_hash = test_host_hash(hostname);
    TEST_MPI(MPI_Allgather(&local_hash, sizeof(local_hash), MPI_BYTE,
                           hashes.data(), sizeof(local_hash), MPI_BYTE,
                           MPI_COMM_WORLD));
    int local_rank = 0;
    for (int r = 0; r < rank; ++r) {
        if (hashes[r] == local_hash) ++local_rank;
    }
    return local_rank;
}

static inline bool ep_bootstrap(int* argc, char*** argv) {
    TEST_MPI(MPI_Init(argc, argv));
    TEST_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &g_rank));
    TEST_MPI(MPI_Comm_size(MPI_COMM_WORLD, &g_nranks));

    if (g_nranks < 2) {
        if (g_rank == 0) printf("SKIP: at least 2 ranks required\n");
        MPI_Finalize();
        return false;
    }
    TEST_CHECK(kNumExperts % g_nranks == 0);

    int device_count = 0;
    TEST_MUSA(musaGetDeviceCount(&device_count));
    TEST_CHECK(device_count > 0);
    g_local_rank = detect_local_rank_from_hostname(g_rank, g_nranks) % device_count;
    TEST_MUSA(musaSetDevice(g_local_rank));
    TEST_MUSA(musaStreamCreate(&g_stream));

    mcclUniqueId id;
    if (g_rank == 0) TEST_MCCL(mcclGetUniqueId(&id));
    TEST_MPI(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
    TEST_MCCL(mcclCommInitRank(&g_comm, g_nranks, id, g_rank));

    mcclEpGroupConfig_t gcfg = MCCL_EP_GROUP_CONFIG_INIT;
    gcfg.version = 1;
    gcfg.algorithm = MCCL_EP_ALGO_HIGH_THROUGHPUT;
    gcfg.num_experts = kNumExperts;
    gcfg.num_experts_per_rank = kNumExperts / g_nranks;
    gcfg.max_dispatch_tokens_per_rank = kNumTokens;
    gcfg.max_token_bytes = kHidden * test_dtype_size(mcclBfloat16);
    gcfg.rdma_buffer_size = MCCL_EP_AUTO;
    gcfg.num_qp_per_rank = MCCL_EP_AUTO;
    gcfg.num_channels = MCCL_EP_AUTO;
    gcfg.max_recv_tokens_per_rank = static_cast<unsigned int>(kMaxRecvSlots);
    gcfg.alloc.alloc_fn = test_ep_malloc;
    gcfg.alloc.free_fn = test_ep_free;
    TEST_MCCL(mcclEpCreateGroup(&g_ep_group, g_comm, &gcfg));
    TEST_MCCL(mcclEpCreateGroup(&g_ep_group_em, g_comm, &gcfg));
    TEST_MUSA(musaStreamSynchronize(g_stream));
    return true;
}

static inline bool ep_bootstrap(int argc, char* argv[], const char*) {
    return ep_bootstrap(&argc, &argv);
}

static inline void ep_teardown() {
    if (g_ep_group_em != nullptr) {
        TEST_MCCL(mcclEpGroupDestroy(g_ep_group_em));
        g_ep_group_em = nullptr;
    }
    if (g_ep_group != nullptr) {
        TEST_MCCL(mcclEpGroupDestroy(g_ep_group));
        g_ep_group = nullptr;
    }
    if (g_stream != nullptr) {
        TEST_MUSA(musaStreamDestroy(g_stream));
        g_stream = nullptr;
    }
    if (g_comm != nullptr) {
        TEST_MCCL(mcclCommDestroy(g_comm));
        g_comm = nullptr;
    }
    TEST_MPI(MPI_Finalize());
}

class EpTestBase : public testing::Test {
protected:
    mcclEpTensor_t* topk_idx_ = nullptr;
    mcclEpTensor_t* topk_idx_em_ = nullptr;
    int64_t* d_topk_ = nullptr;

    void SetUp() override {
        MUSA_ASSERT(musaMalloc(&d_topk_, kNumTokens * kTopK * sizeof(int64_t)));
        int64_t h[kNumTokens];
        for (int i = 0; i < kNumTokens; ++i) h[i] = expert_for_token(i);
        MUSA_ASSERT(musaMemcpy(d_topk_, h, sizeof(h), musaMemcpyHostToDevice));
        MCCL_ASSERT(epTensorCreate(&topk_idx_, 2, mcclInt64, d_topk_, kNumTokens, kTopK));
        MCCL_ASSERT(epTensorCreate(&topk_idx_em_, 2, mcclInt64, d_topk_, kNumTokens, kTopK));
    }

    void TearDown() override {
        if (topk_idx_em_ != nullptr) {
            mcclEpTensorDestroy(topk_idx_em_);
            topk_idx_em_ = nullptr;
        }
        if (topk_idx_ != nullptr) {
            mcclEpTensorDestroy(topk_idx_);
            topk_idx_ = nullptr;
        }
        if (d_topk_ != nullptr) {
            musaFree(d_topk_);
            d_topk_ = nullptr;
        }
    }

    mcclEpHandle_t make_handle(const mcclEpHandleConfig_t* cfg,
                               const mcclEpLayoutInfo_t* layout_info = nullptr) {
        mcclEpHandle_t h = nullptr;
        EXPECT_EQ(mcclEpCreateHandle(&h, g_ep_group, MCCL_EP_LAYOUT_FLAT,
                                     topk_idx_, layout_info, cfg, g_stream),
                  mcclSuccess);
        EXPECT_EQ(musaStreamSynchronize(g_stream), musaSuccess);
        return h;
    }

    mcclEpHandle_t make_handle_em(const mcclEpHandleConfig_t* cfg,
                                  const mcclEpLayoutInfo_t* layout_info = nullptr) {
        mcclEpHandle_t h = nullptr;
        EXPECT_EQ(mcclEpCreateHandle(&h, g_ep_group_em, MCCL_EP_LAYOUT_EXPERT_MAJOR,
                                     topk_idx_em_, layout_info, cfg, g_stream),
                  mcclSuccess);
        EXPECT_EQ(musaStreamSynchronize(g_stream), musaSuccess);
        return h;
    }
};

static inline TestTensor make_topk_idx(const EpTestContext& ctx, int num_tokens, int delta_rank = 1) {
    TestTensor topk = make_device_tensor(mcclInt64, {
        static_cast<size_t>(num_tokens), static_cast<size_t>(ctx.topk)});
    std::vector<int64_t> h(static_cast<size_t>(num_tokens) * ctx.topk);
    int dst_rank = (ctx.rank + delta_rank + ctx.nranks) % ctx.nranks;
    for (int i = 0; i < num_tokens; ++i) {
        for (int k = 0; k < ctx.topk; ++k) {
            h[static_cast<size_t>(i) * ctx.topk + k] =
                static_cast<int64_t>(dst_rank * ctx.experts_per_rank + ((i + k) % ctx.experts_per_rank));
        }
    }
    TEST_MUSA(musaMemcpy(topk.data, h.data(), h.size() * sizeof(int64_t), musaMemcpyHostToDevice));
    return topk;
}

static inline TestTensor make_topk_weights(int num_tokens, int topk) {
    TestTensor weights = make_device_tensor(mcclFloat32, {
        static_cast<size_t>(num_tokens), static_cast<size_t>(topk)});
    std::vector<float> h(static_cast<size_t>(num_tokens) * topk, 1.0f / static_cast<float>(topk));
    TEST_MUSA(musaMemcpy(weights.data, h.data(), h.size() * sizeof(float), musaMemcpyHostToDevice));
    return weights;
}

static inline TestTensor make_tokens(const EpTestContext& ctx, int num_tokens) {
    TestTensor tokens = make_device_tensor(mcclBfloat16, {
        static_cast<size_t>(num_tokens), static_cast<size_t>(ctx.hidden)});
    std::vector<uint16_t> h(static_cast<size_t>(num_tokens) * ctx.hidden);
    for (int i = 0; i < num_tokens; ++i) {
        uint16_t v = test_float_to_bf16(static_cast<float>(ctx.rank * 1000 + i + 1));
        for (int j = 0; j < ctx.hidden; ++j) h[static_cast<size_t>(i) * ctx.hidden + j] = v;
    }
    TEST_MUSA(musaMemcpy(tokens.data, h.data(), h.size() * sizeof(uint16_t), musaMemcpyHostToDevice));
    return tokens;
}

static inline void verify_tokens_equal_rank_pattern(const EpTestContext& ctx, const TestTensor& tokens, int num_tokens) {
    std::vector<uint16_t> h(static_cast<size_t>(num_tokens) * ctx.hidden);
    TEST_MUSA(musaMemcpy(h.data(), tokens.data, h.size() * sizeof(uint16_t), musaMemcpyDeviceToHost));
    for (int i = 0; i < num_tokens; ++i) {
        uint16_t expected = test_float_to_bf16(static_cast<float>(ctx.rank * 1000 + i + 1));
        for (int j = 0; j < std::min(ctx.hidden, 8); ++j) {
            if (h[static_cast<size_t>(i) * ctx.hidden + j] != expected) {
                fprintf(stderr, "Rank %d token check failed token=%d elem=%d got=%u expected=%u\n",
                        ctx.rank, i, j, h[static_cast<size_t>(i) * ctx.hidden + j], expected);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
    }
}

static inline unsigned int query_num_recv(mcclEpHandle_t handle) {
    unsigned int n = 0;
    TEST_MCCL(mcclEpHandleGetNumRecvTokens(handle, &n));
    return n;
}

static inline void run_ht_roundtrip(
    const EpTestContext& ctx,
    mcclEpHandle_t handle,
    const TestTensor& topk_idx,
    int num_tokens,
    bool backward_combine = false
) {
    TestTensor tokens = make_tokens(ctx, num_tokens);
    TestTensor weights = make_topk_weights(num_tokens, ctx.topk);
    unsigned int num_recv = query_num_recv(handle);
    TEST_CHECK(num_recv > 0);
    TestTensor recv_tokens = make_device_tensor(mcclBfloat16, {num_recv, static_cast<size_t>(ctx.hidden)});
    TestTensor recv_weights = make_device_tensor(mcclFloat32, {num_recv, static_cast<size_t>(ctx.topk)});
    TestTensor recv_idx = make_device_tensor(mcclInt64, {num_recv, static_cast<size_t>(ctx.topk)});
    TestTensor combined = make_device_tensor(mcclBfloat16, {
        static_cast<size_t>(num_tokens), static_cast<size_t>(ctx.hidden)});

    mcclEpDispatchInputs_t din = MCCL_EP_DISPATCH_INPUTS_INIT;
    din.tokens = tokens.desc;
    din.topk_weights = weights.desc;
    (void)topk_idx;
    mcclEpDispatchOutputs_t dout = MCCL_EP_DISPATCH_OUTPUTS_INIT;
    dout.tokens = recv_tokens.desc;
    dout.topk_weights = recv_weights.desc;
    dout.topk_idx = recv_idx.desc;
    mcclEpDispatchConfig_t dcfg = MCCL_EP_DISPATCH_CONFIG_INIT;
    TEST_MCCL(mcclEpDispatch(handle, &din, &dout, nullptr, &dcfg, ctx.stream));
    TEST_MCCL(mcclEpComplete(handle, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));

    mcclEpCombineInputs_t cin = MCCL_EP_COMBINE_INPUTS_INIT;
    cin.tokens = recv_tokens.desc;
    if (backward_combine) cin.topk_weights = recv_weights.desc;
    mcclEpCombineOutputs_t cout = MCCL_EP_COMBINE_OUTPUTS_INIT;
    cout.tokens = combined.desc;
    TestTensor combined_weights;
    if (backward_combine) {
        combined_weights = make_device_tensor(mcclFloat32, {
            static_cast<size_t>(num_tokens), static_cast<size_t>(ctx.topk)});
        cout.topk_weights = combined_weights.desc;
    }
    mcclEpCombineConfig_t ccfg = MCCL_EP_COMBINE_CONFIG_INIT;
    ccfg.pass_direction = backward_combine ? MCCL_EP_BWD_PASS : MCCL_EP_FWD_PASS;
    TEST_MCCL(mcclEpCombine(handle, &cin, &cout, &ccfg, ctx.stream));
    TEST_MCCL(mcclEpComplete(handle, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));

    verify_tokens_equal_rank_pattern(ctx, combined, num_tokens);
    if (backward_combine) {
        std::vector<float> h(static_cast<size_t>(num_tokens) * ctx.topk);
        TEST_MUSA(musaMemcpy(h.data(), combined_weights.data, h.size() * sizeof(float), musaMemcpyDeviceToHost));
        for (float v : h) TEST_CHECK(std::fabs(v - (1.0f / static_cast<float>(ctx.topk))) < 1e-3f);
        destroy_tensor(&combined_weights);
    }

    destroy_tensor(&combined);
    destroy_tensor(&recv_idx);
    destroy_tensor(&recv_weights);
    destroy_tensor(&recv_tokens);
    destroy_tensor(&weights);
    destroy_tensor(&tokens);
}
