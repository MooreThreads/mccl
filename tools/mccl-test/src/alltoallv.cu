/*************************************************************************
 * Copyright (c) 2026, MTHREADS CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "musa_runtime.h"
#include "common.h"
#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {

static std::once_flag init_once;
static bool init_error = false;
static bool generated = true;
static double spread = 1.0;
static double matrix_scale = 1.0;
static std::string matrix_path;
static std::vector<size_t> matrix;
static int matrix_dim = 0;
static thread_local size_t current_elt_size = 1;

static void SetError() { init_error = true; }

static size_t Align16(size_t bytes, size_t elt_size) {
  if (elt_size == 0 || 16 % elt_size != 0) return bytes - bytes % elt_size;
  const size_t align_elems = 16 / elt_size;
  return (bytes / elt_size) / align_elems * align_elems * elt_size;
}

static bool ParseNonnegativeDouble(const char* text, double* value) {
  if (!text || !*text) return false;
  char* end = nullptr;
  errno = 0;
  double parsed = std::strtod(text, &end);
  if (errno == ERANGE || end == text || *end != '\0' || !std::isfinite(parsed) || parsed < 0.0)
    return false;
  *value = parsed;
  return true;
}

static bool ParseMatrix() {
  std::ifstream input(matrix_path.c_str());
  if (!input) {
    std::fprintf(stderr, "Unable to open alltoallv traffic matrix file %s.\n", matrix_path.c_str());
    return false;
  }
  std::vector<std::vector<long double> > rows;
  std::string line;
  while (std::getline(input, line)) {
    std::istringstream stream(line);
    std::vector<long double> row;
    long double value;
    while (stream >> value) {
      if (!std::isfinite(static_cast<double>(value)) || value < 0.0L) {
        std::fprintf(stderr, "Invalid non-negative value in alltoallv matrix %s.\n", matrix_path.c_str());
        return false;
      }
      row.push_back(value);
    }
    if (!stream.eof()) {
      std::fprintf(stderr, "Invalid token in alltoallv matrix %s at row %zu.\n",
                   matrix_path.c_str(), rows.size());
      return false;
    }
    if (!row.empty()) rows.push_back(row);
  }
  if (rows.empty() || rows.size() != rows[0].size()) {
    std::fprintf(stderr, "Alltoallv matrix %s must be a non-empty square matrix.\n", matrix_path.c_str());
    return false;
  }
  for (size_t r = 0; r < rows.size(); ++r) {
    if (rows[r].size() != rows.size()) {
      std::fprintf(stderr, "Alltoallv matrix %s is not square at row %zu.\n", matrix_path.c_str(), r);
      return false;
    }
  }
  matrix_dim = static_cast<int>(rows.size());
  matrix.resize(rows.size() * rows.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    for (size_t j = 0; j < rows.size(); ++j) {
      long double scaled = rows[i][j] * matrix_scale;
      if (scaled > static_cast<long double>(std::numeric_limits<size_t>::max())) {
        std::fprintf(stderr, "Alltoallv matrix value overflows size_t.\n");
        return false;
      }
      matrix[i * rows.size() + j] = static_cast<size_t>(scaled);
    }
  }
  return true;
}

static void InitConfig() {
  const char* path = std::getenv("MCCL_TESTS_ALLTOALLV_MATRIX_FILE");
  if (path && *path) {
    generated = false;
    matrix_path = path;
    const char* scale = std::getenv("MCCL_TESTS_ALLTOALLV_MATRIX_SCALE");
    if (scale && !ParseNonnegativeDouble(scale, &matrix_scale)) {
      std::fprintf(stderr, "Invalid alltoallv matrix scale: %s\n", scale);
      SetError();
      return;
    }
    if (!ParseMatrix()) { SetError(); return; }
  } else {
    const char* spread_env = std::getenv("MCCL_TESTS_ALLTOALLV_SPREAD");
    if (spread_env && !ParseNonnegativeDouble(spread_env, &spread)) {
      std::fprintf(stderr, "Invalid alltoallv spread: %s\n", spread_env);
      SetError();
      return;
    }
    if (spread > 1.0) spread = 1.0;
  }
}

static void EnsureConfig() { std::call_once(init_once, InitConfig); }

static size_t GeneratedBytes(int src, int dst, int nranks, size_t total_bytes) {
  if (nranks <= 1) return total_bytes & ~(size_t)15;
  const int distance = (dst - src + nranks) % nranks;
  const size_t sum_distances = static_cast<size_t>(nranks) * (nranks - 1) / 2;
  const double uniform = static_cast<double>(total_bytes) / nranks;
  const double distance_weighted = static_cast<double>(distance) * total_bytes /
                                   static_cast<double>(sum_distances);
  const double bytes = (1.0 - spread) * uniform + spread * distance_weighted;
  return Align16(static_cast<size_t>(bytes), current_elt_size);
}

static size_t PeerBytes(int src, int dst, int nranks, size_t total_bytes) {
  if (generated) return GeneratedBytes(src, dst, nranks, total_bytes);
  if (src < 0 || dst < 0 || src >= matrix_dim || dst >= matrix_dim) return 0;
  return Align16(matrix[src * matrix_dim + dst], current_elt_size);
}

static void GetMaxCounts(size_t* max_send, size_t* max_recv, int nranks, size_t total_bytes) {
  *max_send = *max_recv = 0;
  for (int rank = 0; rank < nranks; ++rank) {
    size_t send = 0, recv = 0;
    for (int peer = 0; peer < nranks; ++peer) {
      send += PeerBytes(rank, peer, nranks, total_bytes);
      recv += PeerBytes(peer, rank, nranks, total_bytes);
    }
    *max_send = std::max(*max_send, send);
    *max_recv = std::max(*max_recv, recv);
  }
}

static bool CheckRankCount(int nranks) {
  EnsureConfig();
  if (init_error) return false;
  if (!generated && nranks > matrix_dim) {
    std::fprintf(stderr, "Alltoallv matrix has %d ranks, but test requests %d ranks.\n", matrix_dim, nranks);
    return false;
  }
  return true;
}

} // namespace

void AlltoAllvGetCollByteCount(size_t* sendcount, size_t* recvcount,
                               size_t* paramcount, size_t* sendInplaceOffset,
                               size_t* recvInplaceOffset, size_t count,
                               int nranks) {
  EnsureConfig();
  const size_t elt_size = current_elt_size;
  *sendcount = *recvcount = *paramcount = 0;
  *sendInplaceOffset = *recvInplaceOffset = 0;
  if (!CheckRankCount(nranks)) return;

  if (nranks <= 0 || elt_size == 0 || elt_size > 16 || 16 % elt_size != 0)
    return;
  *paramcount = generated ? (count / nranks) & ~(16 / elt_size - 1) : 0;
  if (*paramcount > std::numeric_limits<size_t>::max() /
                        static_cast<size_t>(nranks) / elt_size) {
    std::fprintf(stderr, "Alltoallv generated traffic size overflows size_t.\n");
    SetError();
    *paramcount = 0;
    return;
  }
  const size_t total_bytes = *paramcount * nranks * elt_size;
  size_t max_send = 0, max_recv = 0;
  GetMaxCounts(&max_send, &max_recv, nranks, total_bytes);
  *sendcount = max_send / elt_size;
  *recvcount = max_recv / elt_size;
}

testResult_t AlltoAllvInitData(struct threadArgs* args, mcclDataType_t type,
                                mcclRedOp_t op, int root, int rep, int in_place) {
  if (!CheckRankCount(args->nProcs * args->nThreads * args->nGpus)) return testInternalError;
  if (in_place) {
    args->reportErrors = 0;
    return testSuccess;
  }
  const int nranks = args->nProcs * args->nThreads * args->nGpus;
  const size_t elt = wordSize(type);
  const size_t total_bytes = generated ? args->nbytes * nranks : 0;
  for (int i = 0; i < args->nGpus; ++i) {
    MUSACHECK(musaSetDevice(args->gpus[i]));
    const int rank = ((args->proc * args->nThreads + args->thread) * args->nGpus + i);
    MUSACHECK(musaMemset(args->sendbuffs[i], 0, args->sendBytes));
    MUSACHECK(musaMemset(args->recvbuffs[i], 0, args->expectedBytes));
    MUSACHECK(musaMemset(args->expected[i], 0, args->expectedBytes));

    size_t total_send_count = 0;
    for (int peer = 0; peer < nranks; ++peer)
      total_send_count += PeerBytes(rank, peer, nranks, total_bytes) / elt;
    if (total_send_count > 0) {
      TESTCHECK(InitData(args->sendbuffs[i], total_send_count, 0, type,
                         mcclSum, 33 * rep + rank, 1, 0));
    }

    size_t recv_offset = 0;
    for (int src = 0; src < nranks; ++src) {
      const size_t recv_count = PeerBytes(src, rank, nranks, total_bytes) / elt;
      if (recv_count == 0) continue;
      size_t src_offset = 0;
      for (int peer = 0; peer < rank; ++peer)
        src_offset += PeerBytes(src, peer, nranks, total_bytes) / elt;
      TESTCHECK(InitData(static_cast<char*>(args->expected[i]) + recv_offset * elt,
                         recv_count, src_offset, type, mcclSum,
                         33 * rep + src, 1, 0));
      recv_offset += recv_count;
    }
    MUSACHECK(musaDeviceSynchronize());
  }
  args->reportErrors = 1;
  return testSuccess;
}

void AlltoAllvGetBw(size_t count, size_t typesize, double sec, double* algBw,
                    double* busBw, int nranks) {
  const size_t elt = static_cast<size_t>(typesize);
  const size_t total_bytes = generated ? count * static_cast<size_t>(nranks) * elt : 0;
  size_t max_send = 0, max_recv = 0;
  GetMaxCounts(&max_send, &max_recv, nranks, total_bytes);
  const double base = static_cast<double>(std::max(max_send, max_recv)) / 1.0E9 / sec;
  *algBw = base;
  *busBw = base * (static_cast<double>(nranks - 1) / static_cast<double>(nranks));
}

testResult_t AlltoAllvRunColl(void* sendbuff, void* recvbuff, size_t count,
                               mcclDataType_t type, mcclRedOp_t op, int root,
                               mcclComm_t comm, musaStream_t stream) {
  char* send_ptr = static_cast<char*>(sendbuff);
  char* recv_ptr = static_cast<char*>(recvbuff);
  int nranks = 0, rank = 0;
  MCCLCHECK(mcclCommCount(comm, &nranks));
  MCCLCHECK(mcclCommUserRank(comm, &rank));
  const size_t elt = wordSize(type);
  const size_t total_bytes = generated ? count * static_cast<size_t>(nranks) * elt : 0;
  MCCLCHECK(mcclGroupStart());
  for (int peer = 0; peer < nranks; ++peer) {
    const size_t send_count = PeerBytes(rank, peer, nranks, total_bytes) / elt;
    const size_t recv_count = PeerBytes(peer, rank, nranks, total_bytes) / elt;
    if (send_count) { MCCLCHECK(mcclSend(send_ptr, send_count, type, peer, comm, stream)); send_ptr += send_count * elt; }
    if (recv_count) { MCCLCHECK(mcclRecv(recv_ptr, recv_count, type, peer, comm, stream)); recv_ptr += recv_count * elt; }
  }
  MCCLCHECK(mcclGroupEnd());
  return testSuccess;
}

struct testColl alltoAllvTest = {"AlltoAllv", AlltoAllvGetCollByteCount,
                                 AlltoAllvInitData, AlltoAllvGetBw,
                                 AlltoAllvRunColl};

void AlltoAllvGetBuffSize(size_t* sendcount, size_t* recvcount, size_t count,
                          int nranks) {
  size_t paramcount, send_offset, recv_offset;
  current_elt_size = 1;
  AlltoAllvGetCollByteCount(sendcount, recvcount, &paramcount, &send_offset,
                            &recv_offset, count, nranks);
  if (!generated && std::max(*sendcount, *recvcount) > count) {
    std::fprintf(stderr,
                 "Alltoallv matrix requires %zu bytes, but -e is %zu bytes.\n",
                 std::max(*sendcount, *recvcount), count);
    SetError();
    *sendcount = *recvcount = 0;
  }
}

testResult_t AlltoAllvRunTest(struct threadArgs* args, int root,
                               mcclDataType_t type, const char* typeName,
                               mcclRedOp_t op, const char* opName) {
  EnsureConfig();
  if (init_error) return testInternalError;
  if (!generated && args->minbytes != args->maxbytes) {
    std::fprintf(stderr,
                 "Alltoallv matrix mode requires -b and -e to be identical.\n");
    return testInternalError;
  }
  args->collTest = &alltoAllvTest;
  mcclDataType_t* types = &type;
  const char** names = &typeName;
  int type_count = 1;
  if ((int)type == -1) { types = test_types; names = test_typenames; type_count = test_typenum; }
  for (int i = 0; i < type_count; ++i) {
    current_elt_size = wordSize(types[i]);
    TESTCHECK(TimeTest(args, types[i], names[i], (mcclRedOp_t)0, "none", -1));
  }
  return testSuccess;
}

struct testEngine alltoAllvEngine = {AlltoAllvGetBuffSize, AlltoAllvRunTest};
struct testEngine mcclTestEngine = alltoAllvEngine;
