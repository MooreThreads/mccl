#include "verifiable.h"
#include <mccl.h>

#include <musa_runtime.h>
#include <musa_fp16.h>

// For integer values, we use values between 0 and 255
template <typename T>
__device__ T testValue(const size_t offset, const int rep, const int rank) {
  uint8_t v = (rep + rank + offset) % 256;
  return (T)v;
}

// For floating point datatype, we use values between 0 and 1 otherwise the
// Product operation will produce NaNs.
template <>
__device__ double testValue<double>(const size_t offset, const int rep,
                                    const int rank) {
  return 1.0 / (1.0 + (double)testValue<int>(offset, rep, rank));
}

template <>
__device__ float testValue<float>(const size_t offset, const int rep,
                                  const int rank) {
  return 1.0 / (1.0 + (float)testValue<int>(offset, rep, rank));
}

template <>
__device__ half testValue<half>(const size_t offset, const int rep,
                                const int rank) {
  return __float2half(testValue<float>(offset, rep, rank));
}

template <typename T>
__global__ void InitDataKernel(T* data, const size_t N, const int rep,
                               const int rank) {
  for (size_t o = blockIdx.x * blockDim.x + threadIdx.x; o < N;
       o += gridDim.x * blockDim.x)
    data[o] = testValue<T>(o, rep, rank);
}

static void* const initDataKerns[mcclNumTypes] = {
    (void*)InitDataKernel<int8_t>,  //
    (void*)InitDataKernel<uint8_t>,  //
    (void*)InitDataKernel<int32_t>,  //
    (void*)InitDataKernel<uint32_t>,  //
    (void*)InitDataKernel<int64_t>,  ///
    (void*)InitDataKernel<uint64_t>,  //
    (void*)InitDataKernel<half>,  //
    (void*)InitDataKernel<float>,  //
    (void*)InitDataKernel<double>,  //
};

void mcclVerifiablePrepareInput(void* elts, intptr_t elt_n, int elt_ty,
                                int red_op, int rank_n, int rank_me,
                                uint64_t seed, intptr_t elt_ix0,
                                musaStream_t stream) {
  dim3 grid = {32, 1, 1};
  dim3 block = {256, 1, 1};
  void* args[4] = {(void*)&elts, (void*)&elt_n, (void*)&red_op,
                   (void*)&rank_me};

  musaLaunchKernel(initDataKerns[elt_ty], grid, block, args, 0, stream);
}

// reduce op

// Operations
template <typename T>
__device__ T mcclOpSum(T a, T b) {
  return a + b;
}
template <typename T>
__device__ T mcclOpProd(T a, T b) {
  return a * b;
}
template <typename T>
__device__ T mcclOpMax(T a, T b) {
  return a > b ? a : b;
}
template <typename T>
__device__ T mcclOpMin(T a, T b) {
  return a < b ? a : b;
}

// Definitions for half
template <>
__device__ half mcclOpSum(half a, half b) {
  return __float2half(__half2float(a) + __half2float(b));
}
template <>
__device__ half mcclOpProd(half a, half b) {
  return __float2half(__half2float(a) * __half2float(b));
}
template <>
__device__ half mcclOpMax(half a, half b) {
  return __half2float(a) > __half2float(b) ? a : b;
}
template <>
__device__ half mcclOpMin(half a, half b) {
  return __half2float(a) < __half2float(b) ? a : b;
}

template <typename T>
__device__ T mcclPPOpIdent(T x, int arg) {
  return x;
}
template <typename T>
__device__ T mcclPPOpMul(T x, int arg) {
  return x * T(arg);
}
template <typename T>
__device__ T mcclPPOpDiv(T x, int arg) {
  return x / T(arg);
}
template <>
__device__ half mcclPPOpMul(half x, int arg) {
  return __float2half(__half2float(x) * float(arg));
}
template <>
__device__ half mcclPPOpDiv(half x, int n) {
  return __float2half(__half2float(x) / n);
}

__host__ __device__ int preMulScalar(int rank) { return 1 + rank % 2; }

template <typename T, T (*Op)(T, T), T (*PreOp)(T, int), T (*PostOp)(T, int)>
__global__ void InitDataReduceKernel(T* data, const size_t N,
                                     const size_t offset, const int rep,
                                     const int nranks) {
  for (size_t o = blockIdx.x * blockDim.x + threadIdx.x; o < N;
       o += gridDim.x * blockDim.x) {
    T val = testValue<T>(o + offset, rep, 0);
    val = PreOp(val, preMulScalar(0));
    for (int i = 1; i < nranks; i++) {
      T val1 = testValue<T>(o + offset, rep, i);
      val1 = PreOp(val1, preMulScalar(i));
      val = Op(val, val1);
    }
    data[o] = PostOp(val, nranks);
  }
}

#define KERN(type, op, preop, postop) \
  (void*)InitDataReduceKernel<type, op<type>, preop<type>, postop<type> >

#define OPS(type)                                                \
  KERN(type, mcclOpSum, mcclPPOpIdent, mcclPPOpIdent),           \
      KERN(type, mcclOpProd, mcclPPOpIdent, mcclPPOpIdent),      \
      KERN(type, mcclOpMax, mcclPPOpIdent, mcclPPOpIdent),       \
      KERN(type, mcclOpMin, mcclPPOpIdent, mcclPPOpIdent),       \
      KERN(type, mcclOpSum /*Avg*/, mcclPPOpIdent, mcclPPOpDiv), \
      KERN(type, mcclOpSum /*PreMulSum*/, mcclPPOpMul, mcclPPOpIdent)

constexpr int test_opNumMax = 6;

static void* const redInitDataKerns[test_opNumMax * mcclNumTypes] = {
    OPS(int8_t),  //
    OPS(uint8_t),  //
    OPS(int32_t),  //
    OPS(uint32_t),  //
    OPS(int64_t),  //
    OPS(uint64_t),  //
    OPS(half),  //
    OPS(float),  //
    OPS(double)  //
};

void mcclVerifiablePrepareExpected(void* elts, intptr_t elt_n, int elt_ty,
                                   int red_op, int rank_n, uint64_t seed,
                                   intptr_t elt_ix0, musaStream_t stream) {
  dim3 grid = {32, 1, 1};
  dim3 block = {256, 1, 1};

  void* args[5] = {(void*)&elts, (void*)&elt_n, (void*)&elt_ix0, (void*)&red_op,
                   (void*)&rank_n};
  musaLaunchKernel(initDataKerns[elt_ty * test_opNumMax + red_op], grid, block,
                   args, 0, stream);
}

void mcclVerifiableVerify(void const* results, void const* expected,
                          intptr_t elt_n, int elt_ty, int red_op, int rank_n,
                          uint64_t seed, intptr_t elt_ix0, int64_t* bad_elt_n,
                          musaStream_t stream) {
  return;
}
