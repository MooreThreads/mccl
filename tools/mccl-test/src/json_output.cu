/*************************************************************************
 * Copyright (c) 2026, MTHREADS CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/
#include "json_output.h"
#include "common.h"

#include <assert.h>
#include <string>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vector>

extern int test_mcclVersion;

namespace {

enum JsonState {
  JSON_KEY,
  JSON_OBJECT_EMPTY,
  JSON_OBJECT_SOME,
  JSON_LIST_EMPTY,
  JSON_LIST_SOME
};

static FILE* output = NULL;
static bool enabled = false;
static std::vector<JsonState> states;

static void valuePrefix() {
  if (states.empty()) return;
  switch (states.back()) {
    case JSON_LIST_EMPTY: states.back() = JSON_LIST_SOME; break;
    case JSON_LIST_SOME: fputc(',', output); break;
    case JSON_KEY: states.pop_back(); break;
    default: assert(false);
  }
}

static void quoted(const char* text) {
  fputc('"', output);
  if (text) {
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(text); *p; ++p) {
      switch (*p) {
        case '"': fputs("\\\"", output); break;
        case '\\': fputs("\\\\", output); break;
        case '\b': fputs("\\b", output); break;
        case '\f': fputs("\\f", output); break;
        case '\n': fputs("\\n", output); break;
        case '\r': fputs("\\r", output); break;
        case '\t': fputs("\\t", output); break;
        default:
          if (*p < 0x20) fprintf(output, "\\u%04x", static_cast<unsigned>(*p));
          else fputc(*p, output);
      }
    }
  }
  fputc('"', output);
}

static void key(const char* name) {
  assert(!states.empty());
  if (states.back() == JSON_OBJECT_EMPTY) states.back() = JSON_OBJECT_SOME;
  else { assert(states.back() == JSON_OBJECT_SOME); fputc(',', output); }
  quoted(name);
  fputc(':', output);
  states.push_back(JSON_KEY);
}

static void startObject() {
  valuePrefix();
  fputc('{', output);
  states.push_back(JSON_OBJECT_EMPTY);
}

static void finishObject() {
  assert(!states.empty() && (states.back() == JSON_OBJECT_EMPTY || states.back() == JSON_OBJECT_SOME));
  states.pop_back();
  fputc('}', output);
}

static void startList() {
  valuePrefix();
  fputc('[', output);
  states.push_back(JSON_LIST_EMPTY);
}

static void finishList() {
  assert(!states.empty() && (states.back() == JSON_LIST_EMPTY || states.back() == JSON_LIST_SOME));
  states.pop_back();
  fputc(']', output);
}

static void stringValue(const char* text) { valuePrefix(); quoted(text); }
static void nullValue() { valuePrefix(); fputs("null", output); }
static void integer(long long value) { valuePrefix(); fprintf(output, "%lld", value); }
static void sizeValue(size_t value) { valuePrefix(); fprintf(output, "%zu", value); }
static void boolValue(bool value) { valuePrefix(); fputs(value ? "true" : "false", output); }
static void doubleValue(double value) {
  valuePrefix();
  if (isfinite(value)) fprintf(output, "%.17g", value);
  else fputs("null", output);
}

static void nowValue() {
  char buffer[64];
  time_t now = time(NULL);
  struct tm local;
  localtime_r(&now, &local);
  strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", &local);
  stringValue(buffer);
}

static void finishCurrent() {
  assert(!states.empty());
  switch (states.back()) {
    case JSON_KEY: nullValue(); break;
    case JSON_OBJECT_EMPTY:
    case JSON_OBJECT_SOME: finishObject(); break;
    case JSON_LIST_EMPTY:
    case JSON_LIST_SOME: finishList(); break;
  }
}

}  // namespace

void jsonOutputInit(const char* path, int argc, char** argv, char** envp) {
  if (!path || !*path || output) return;
  std::string candidate(path);
  for (int suffix = 0; ; ++suffix) {
    output = fopen(candidate.c_str(), "wx");
    if (output) break;
    if (errno != EEXIST) {
      fprintf(stderr, "Skipping JSON output: cannot open %s: %s\n",
              candidate.c_str(), strerror(errno));
      return;
    }
    char number[32];
    snprintf(number, sizeof(number), ".%d", suffix);
    candidate = std::string(path) + number;
  }
  fprintf(stdout, "# Writing JSON output to %s\n", candidate.c_str());
  enabled = true;
  states.clear();
  startObject();
  key("version"); integer(3);
  key("start_time"); nowValue();
  key("args"); startList();
  for (int i = 0; i < argc; ++i) stringValue(argv[i]);
  finishList();
  key("env"); startList();
  if (envp) for (char** item = envp; *item; ++item) stringValue(*item);
  finishList();
  key("mccl_version"); integer(test_mcclVersion);
}

void jsonOutputFinalize() {
  if (!enabled || !output) return;
  // fdc6090: an early return can leave a key, result object, or results list
  // open. Close nested containers first, append end_time to the root object,
  // then close the root so both normal and error outputs remain valid JSON.
  while (states.size() > 1) finishCurrent();
  if (states.size() == 1 &&
      (states.back() == JSON_OBJECT_EMPTY || states.back() == JSON_OBJECT_SOME)) {
    key("end_time"); nowValue();
  }
  while (!states.empty()) finishCurrent();
  fputc('\n', output);
  fclose(output);
  output = NULL;
  states.clear();
  enabled = false;
}

void jsonWriteConfig(int nthreads, int ngpus, size_t minbytes, size_t maxbytes,
                     size_t stepbytes, size_t stepfactor, int warmup_iters,
                     int iters, int agg_iters, int validation, int blocking,
                     int per_iter_timing, int per_iter_skip,
                     int report_cputime) {
  if (!enabled) return;
  key("config"); startObject();
  key("nthreads"); integer(nthreads);
  key("ngpus"); integer(ngpus);
  key("minimum_bytes"); sizeValue(minbytes);
  key("maximum_bytes"); sizeValue(maxbytes);
  key("step_bytes"); sizeValue(stepbytes);
  key("step_factor"); sizeValue(stepfactor);
  key("warmup_iters"); integer(warmup_iters);
  key("iterations"); integer(iters);
  key("aggregated_iterations"); integer(agg_iters);
  key("validation"); boolValue(validation != 0);
  key("blocking_collectives"); integer(blocking);
  key("per_iter_timing"); boolValue(per_iter_timing != 0);
  key("per_iter_skip"); integer(per_iter_skip);
  key("reported_time"); stringValue(report_cputime ? "cpu_submission_us" :
                                    (blocking == 3 ? "wall_barrier_excluded_us" :
                                                     "wall_completion_us"));
  key("per_iter_time"); stringValue("musa_device_event_us");
  finishObject();
  key("results"); startList();
}

void jsonResultStart(size_t bytes, size_t count, const char* type,
                     const char* op, int root) {
  if (!enabled) return;
  startObject();
  key("size"); sizeValue(bytes);
  key("count"); sizeValue(count);
  key("type"); stringValue(type);
  key("redop"); stringValue(op);
  key("root"); integer(root);
}

void jsonWritePerIter(const char* mode, const struct IterStats* stats,
                       const double* times, int nIters, int skippedIters,
                       const double* processTimes, int nProcs) {
  if (!enabled || !stats || !times || nIters <= 0) return;
  key(mode); startObject();
  key("skipped_iterations"); integer(skippedIters);
  key("min_us"); doubleValue(stats->min * 1e6);
  key("max_us"); doubleValue(stats->max * 1e6);
  key("avg_us"); doubleValue(stats->avg * 1e6);
  key("p50_us"); doubleValue(stats->p50 * 1e6);
  key("p95_us"); doubleValue(stats->p95 * 1e6);
  key("p99_us"); doubleValue(stats->p99 * 1e6);
  key("stdev_us"); doubleValue(stats->stdev * 1e6);
  key("cv_pct");
  doubleValue(stats->avg > 0 ? stats->stdev / stats->avg * 100.0 : 0.0);
  key("times_us"); startList();
  for (int i = 0; i < nIters; ++i) doubleValue(times[i] * 1e6);
  finishList();
  if (processTimes && nProcs > 1) {
    key("per_process_max_times_us"); startList();
    for (int p = 0; p < nProcs; ++p) {
      startList();
      for (int i = 0; i < nIters; ++i)
        doubleValue(processTimes[p * nIters + i] * 1e6);
      finishList();
    }
    finishList();
  }
  finishObject();
}

void jsonResultBody(double time_usec, double alg_bw, double bus_bw,
                    bool report_errors, int64_t wrong, bool out_of_place) {
  if (!enabled) return;
  key(out_of_place ? "out_of_place" : "in_place"); startObject();
  key("time"); doubleValue(time_usec);
  key("alg_bw"); doubleValue(alg_bw);
  key("bus_bw"); doubleValue(bus_bw);
  key("nwrong");
  if (report_errors) integer(wrong); else nullValue();
  finishObject();
}

void jsonResultFinish() {
  if (enabled) finishObject();
}

void jsonWriteSummary(int errors, double avg_bus_bw, double min_bus_bw) {
  if (!enabled) return;
  finishList();
  key("out_of_bounds"); startObject();
  key("count"); integer(errors);
  key("okay"); boolValue(errors == 0);
  finishObject();
  key("average_bus_bandwidth"); startObject();
  key("bandwidth"); doubleValue(avg_bus_bw);
  key("okay");
  if (min_bus_bw < 0) stringValue("unchecked"); else boolValue(avg_bus_bw >= min_bus_bw * 0.9);
  finishObject();
}
