// SPDX-License-Identifier: Apache-2.0

#include "mccl.h"
#include "../../common/include/mccl_utils.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

// A one-rank sum must preserve every input element. Use distinct nonzero values
// so that returning zeros or copying from the allocation base cannot pass.
static int checkSlice(mcclComm_t comm, musaStream_t stream, const int* send, int* recv,
                      const std::vector<int>& input, std::vector<int>& output,
                      int srcOffset, int dstOffset, int count) {
  const size_t bytes = output.size() * sizeof(int);
  MUSACHECK(musaMemsetAsync(recv, 0xff, bytes, stream));
  MCCLCHECK(mcclAllReduce(send + srcOffset, recv + dstOffset, count, mcclInt32,
                          mcclSum, comm, stream));
  MUSACHECK(musaStreamSynchronize(stream));
  MUSACHECK(musaMemcpy(output.data(), recv, bytes, musaMemcpyDeviceToHost));

  int errors = 0;
  for (int i = 0; i < static_cast<int>(output.size()); ++i) {
    const bool inSlice = i >= dstOffset && i < dstOffset + count;
    const int expected = inSlice ? input[srcOffset + i - dstOffset] : -1;
    if (output[i] != expected) {
      if (errors == 0) {
        std::fprintf(stderr, "count=%d srcOffset=%d dstOffset=%d recv[%d]=%d expected=%d\n",
                     count, srcOffset, dstOffset, i, output[i], expected);
      }
      ++errors;
    }
  }
  return errors;
}

int main() {
  static_assert(sizeof(int) == 4, "mcclInt32 requires 32-bit int");
  constexpr int center = 4096 / sizeof(int);
  constexpr int maxOffset = 4;
  constexpr int capacity = center + 1 + maxOffset + 1;
  constexpr size_t bytes = capacity * sizeof(int);
  std::vector<int> input(capacity), output(capacity);
  for (int i = 0; i < capacity; ++i) input[i] = 17 * i + 3;

  int device = 0;
  MUSACHECK(musaSetDevice(device));
  mcclComm_t comm;
  MCCLCHECK(mcclCommInitAll(&comm, 1, &device));
  musaStream_t stream;
  MUSACHECK(musaStreamCreate(&stream));
  int *send, *recv;
  MUSACHECK(musaMalloc((void**)&send, bytes));
  MUSACHECK(musaMalloc((void**)&recv, bytes));
  MUSACHECK(musaMemcpy(send, input.data(), bytes, musaMemcpyHostToDevice));

  int tested = 0, failed = 0;
  // Vary source and destination independently. Both pointers stay int-aligned.
  for (int count : {center - 1, center, center + 1}) {
    for (int src = 0; src <= maxOffset; ++src) {
      for (int dst : {0, 1}) {
        int errors = checkSlice(comm, stream, send, recv, input, output, src, dst, count);
        failed += errors != 0;
        ++tested;
      }
    }
  }

  MUSACHECK(musaFree(recv));
  MUSACHECK(musaFree(send));
  MUSACHECK(musaStreamDestroy(stream));
  MCCLCHECK(mcclCommDestroy(comm));
  std::printf("Single-rank AllReduce: %d of %d slices failed\n", failed, tested);
  return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
