/*************************************************************************
 * Copyright (c) 2026, MTHREADS CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/
#ifndef __JSON_OUTPUT_H__
#define __JSON_OUTPUT_H__

#include <stddef.h>
#include <stdint.h>

struct IterStats;

void jsonOutputInit(const char* path, int argc, char** argv, char** envp);
void jsonOutputFinalize();
void jsonWriteConfig(int nthreads, int ngpus, size_t minbytes, size_t maxbytes,
                     size_t stepbytes, size_t stepfactor, int warmup_iters,
                     int iters, int agg_iters, int validation, int blocking,
                     int per_iter_timing, int per_iter_skip,
                     int report_cputime);
void jsonResultStart(size_t bytes, size_t count, const char* type,
                     const char* op, int root);
void jsonResultBody(double time_usec, double alg_bw, double bus_bw,
                    bool report_errors, int64_t wrong, bool out_of_place);
void jsonWritePerIter(const char* mode, const struct IterStats* stats,
                      const double* times, int nIters, int skippedIters,
                      const double* processTimes, int nProcs);
void jsonResultFinish();
void jsonWriteSummary(int errors, double avg_bus_bw, double min_bus_bw);

#endif
