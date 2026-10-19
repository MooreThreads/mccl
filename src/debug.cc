/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "core.h"
#include "mccl_net.h"
#include <ctime>
#include <stdlib.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <sys/syscall.h>
#include <chrono>
#include "param.h"
#include <mutex>
#include "env.h"

#define MCCL_DEBUG_RESET_TRIGGERED (-2)

int mcclDebugLevel = -1;
static uint32_t mcclDebugTimestampLevels = 0;     // bitmaps of levels that have timestamps turned on
static char mcclDebugTimestampFormat[256];        // with space for subseconds
static int mcclDebugTimestampSubsecondsStart;     // index where the subseconds starts
static uint64_t mcclDebugTimestampMaxSubseconds;  // Max number of subseconds plus 1, used in duration ratio
static int mcclDebugTimestampSubsecondDigits;     // Number of digits to display
static int pid = -1;
static char hostname[1024];
thread_local int mcclDebugNoWarn = 0;
char mcclLastError[1024] = ""; // Global string for the last error in human readable form
uint64_t mcclDebugMask = 0;
FILE *mcclDebugFile = stdout;
static std::mutex mcclDebugMutex;
static std::chrono::steady_clock::time_point mcclEpoch;
static bool mcclWarnSetDebugInfo = false;
static uint32_t mcclEventSeverityMask = 1u << MCCL_LOG_SEVERE;
static uint64_t mcclEventDomainMask = ~0ULL;
static bool mcclEventDomainTag = true;

static __thread int tid = -1;
__thread bool env_plugin_finalize = false;  // 用于避免 finalize 的时候调用 musa api

typedef const char* (*mcclGetEnvFunc_t)(const char*);

static const char* mcclErrorDomainName(mcclErrorDomain domain) {
  static const char* names[MCCL_DOMAIN_COUNT] = {
    "unknown", "socket", "ib_verbs", "rdma_provider", "gdr",
    "musa_runtime", "memory", "filesystem", "thread", "topology",
    "configuration", "mtml", "collnet"
  };
  return domain >= MCCL_DOMAIN_UNKNOWN && domain < MCCL_DOMAIN_COUNT ? names[domain] : "unknown";
}

static const char* mcclEventSeverityName(mcclLogEventSeverity severity) {
  switch (severity) {
    case MCCL_LOG_SEVERE: return "severe";
    case MCCL_LOG_EVENT_WARN: return "warn";
    case MCCL_LOG_FALLBACK: return "fallback";
    default: return "unknown";
  }
}

// Reserve one byte for the newline appended by mcclDebugEvent. snprintf's
// return value is the untruncated length, so only advance by bytes written.
static void mcclEventAppendFormat(char* buffer, size_t capacity, size_t* len,
                                  const char* fmt, ...) __attribute__((format(printf, 4, 5)));
static void mcclEventAppendFormat(char* buffer, size_t capacity, size_t* len,
                                  const char* fmt, ...) {
  if (*len >= capacity) return;
  va_list args;
  va_start(args, fmt);
  int written = vsnprintf(buffer + *len, capacity - *len, fmt, args);
  va_end(args);
  if (written > 0) *len += std::min((size_t)written, capacity - *len - 1);
}

// This function must be called with mcclDebugLock locked!
static void mcclDebugInit() {
  mcclGetEnvFunc_t getEnvFunc = mcclEnvPluginInitialized() ? mcclGetEnv : (mcclGetEnvFunc_t)getenv;
  const char* mccl_debug = getEnvFunc("MCCL_DEBUG");
  int tempMcclDebugLevel = -1;
  uint64_t tempMcclDebugMask = MCCL_INIT | MCCL_BOOTSTRAP | MCCL_ENV; // Default debug sub-system mask
  if (mcclDebugLevel == MCCL_DEBUG_RESET_TRIGGERED && mcclDebugFile != stdout) {
    // Finish the reset initiated via mcclResetDebugInit().
    fclose(mcclDebugFile);
    mcclDebugFile = stdout;
  }

  if (mccl_debug == NULL) {
    tempMcclDebugLevel = MCCL_LOG_NONE;
  } else if (strcasecmp(mccl_debug, "VERSION") == 0) {
    tempMcclDebugLevel = MCCL_LOG_VERSION;
  } else if (strcasecmp(mccl_debug, "WARN") == 0) {
    tempMcclDebugLevel = MCCL_LOG_WARN;
  } else if (strcasecmp(mccl_debug, "INFO") == 0) {
    tempMcclDebugLevel = MCCL_LOG_INFO;
  } else if (strcasecmp(mccl_debug, "ABORT") == 0) {
    tempMcclDebugLevel = MCCL_LOG_ABORT;
  } else if (strcasecmp(mccl_debug, "TRACE") == 0) {
    tempMcclDebugLevel = MCCL_LOG_TRACE;
  }

  mcclEventSeverityMask = 1u << MCCL_LOG_SEVERE;
  if (mccl_debug != NULL) {
    if (tempMcclDebugLevel >= MCCL_LOG_WARN) mcclEventSeverityMask |= 1u << MCCL_LOG_EVENT_WARN;
    if (tempMcclDebugLevel >= MCCL_LOG_INFO) mcclEventSeverityMask |= 1u << MCCL_LOG_FALLBACK;
  }
  const char* eventSeverityEnv = getEnvFunc("MCCL_DEBUG_SEVERITY");
  if (eventSeverityEnv != NULL) {
    int invert = 0;
    if (eventSeverityEnv[0] == '^') { invert = 1; eventSeverityEnv++; }
    char* values = strdup(eventSeverityEnv);
    if (values != NULL) {
      mcclEventSeverityMask = invert ? ((1u << MCCL_LOG_EVENT_SEVERITY_COUNT) - 1) : 0;
      for (char* value = strtok(values, ","); value != NULL; value = strtok(NULL, ",")) {
        uint32_t bit = 0;
        if (strcasecmp(value, "SEVERE") == 0 || strcasecmp(value, "ERROR") == 0)
          bit = 1u << MCCL_LOG_SEVERE;
        else if (strcasecmp(value, "WARN") == 0)
          bit = 1u << MCCL_LOG_EVENT_WARN;
        else if (strcasecmp(value, "FALLBACK") == 0 || strcasecmp(value, "DEGRADED") == 0)
          bit = 1u << MCCL_LOG_FALLBACK;
        else if (strcasecmp(value, "ALL") == 0)
          bit = (1u << MCCL_LOG_EVENT_SEVERITY_COUNT) - 1;
        if (invert) mcclEventSeverityMask &= ~bit; else mcclEventSeverityMask |= bit;
      }
      free(values);
    }
  }

  mcclEventDomainMask = (MCCL_DOMAIN_COUNT >= 64) ? ~0ULL : ((1ULL << MCCL_DOMAIN_COUNT) - 1);
  const char* eventDomainEnv = getEnvFunc("MCCL_DEBUG_DOMAIN");
  if (eventDomainEnv != NULL) {
    int invert = 0;
    if (eventDomainEnv[0] == '^') { invert = 1; eventDomainEnv++; }
    char* values = strdup(eventDomainEnv);
    if (values != NULL) {
      mcclEventDomainMask = invert ? ((MCCL_DOMAIN_COUNT >= 64) ? ~0ULL : ((1ULL << MCCL_DOMAIN_COUNT) - 1)) : 0;
      for (char* value = strtok(values, ","); value != NULL; value = strtok(NULL, ",")) {
        uint64_t bit = 0;
        for (int d = 0; d < MCCL_DOMAIN_COUNT; d++) {
          if (strcasecmp(value, mcclErrorDomainName((mcclErrorDomain)d)) == 0) {
            bit = 1ULL << d;
            break;
          }
        }
        if (strcasecmp(value, "ALL") == 0)
          bit = (MCCL_DOMAIN_COUNT >= 64) ? ~0ULL : ((1ULL << MCCL_DOMAIN_COUNT) - 1);
        if (invert) mcclEventDomainMask &= ~bit; else mcclEventDomainMask |= bit;
      }
      free(values);
    }
  }
  const char* eventDomainTagEnv = getEnvFunc("MCCL_DEBUG_DOMAIN_TAG");
  mcclEventDomainTag = eventDomainTagEnv == NULL || strcmp(eventDomainTagEnv, "0") != 0;

  /* Parse the MCCL_DEBUG_SUBSYS env var
   * This can be a comma separated list such as INIT,COLL
   * or ^INIT,COLL etc
   */
  const char* mcclDebugSubsysEnv = getEnvFunc("MCCL_DEBUG_SUBSYS");
  if (mcclDebugSubsysEnv != NULL) {
    int invert = 0;
    if (mcclDebugSubsysEnv[0] == '^') { invert = 1; mcclDebugSubsysEnv++; }
    tempMcclDebugMask = invert ? ~0ULL : 0ULL;
    char *mcclDebugSubsys = strdup(mcclDebugSubsysEnv);
    char *subsys = strtok(mcclDebugSubsys, ",");
    while (subsys != NULL) {
      uint64_t mask = 0;
      if (strcasecmp(subsys, "INIT") == 0) {
        mask = MCCL_INIT;
      } else if (strcasecmp(subsys, "COLL") == 0) {
        mask = MCCL_COLL;
      } else if (strcasecmp(subsys, "P2P") == 0) {
        mask = MCCL_P2P;
      } else if (strcasecmp(subsys, "SHM") == 0) {
        mask = MCCL_SHM;
      } else if (strcasecmp(subsys, "NET") == 0) {
        mask = MCCL_NET;
      } else if (strcasecmp(subsys, "GRAPH") == 0) {
        mask = MCCL_GRAPH;
      } else if (strcasecmp(subsys, "TUNING") == 0) {
        mask = MCCL_TUNING;
      } else if (strcasecmp(subsys, "ENV") == 0) {
        mask = MCCL_ENV;
      } else if (strcasecmp(subsys, "ALLOC") == 0) {
        mask = MCCL_ALLOC;
      } else if (strcasecmp(subsys, "CALL") == 0) {
        mask = MCCL_CALL;
      } else if (strcasecmp(subsys, "PROXY") == 0) {
        mask = MCCL_PROXY;
      } else if (strcasecmp(subsys, "MTLS") == 0) {
        mask = MCCL_MTLS;
      } else if (strcasecmp(subsys, "BOOTSTRAP") == 0) {
        mask = MCCL_BOOTSTRAP;
      } else if (strcasecmp(subsys, "REG") == 0) {
        mask = MCCL_REG;
      } else if (strcasecmp(subsys, "PROFILE") == 0) {
        mask = MCCL_PROFILE;
      } else if (strcasecmp(subsys, "RAS") == 0) {
        mask = MCCL_RAS;
      } else if (strcasecmp(subsys, "ALL") == 0) {
        mask = MCCL_ALL;
      }
      if (mask) {
        if (invert) tempMcclDebugMask &= ~mask; else tempMcclDebugMask |= mask;
      }
      subsys = strtok(NULL, ",");
    }
    free(mcclDebugSubsys);
  }

  const char* mcclWarnSetDebugInfoEnv = getEnvFunc("MCCL_WARN_ENABLE_DEBUG_INFO");
  if (mcclWarnSetDebugInfoEnv != NULL && strlen(mcclWarnSetDebugInfoEnv) > 0) {
    int64_t value;
    errno = 0;
    value = strtoll(mcclWarnSetDebugInfoEnv, NULL, 0);
    if (!errno)
      mcclWarnSetDebugInfo = value;
  }

  // Determine which debug levels will have timestamps.
  const char* timestamps = getEnvFunc("MCCL_DEBUG_TIMESTAMP_LEVELS");
  if (timestamps == nullptr) {
    mcclDebugTimestampLevels = (1<<MCCL_LOG_WARN);
  } else {
    int invert = 0;
    if (timestamps[0] == '^') { invert = 1; ++timestamps; }
    mcclDebugTimestampLevels = invert ? ~0U : 0U;
    char *timestampsDup = strdup(timestamps);
    char *level = strtok(timestampsDup, ",");
    while (level != NULL) {
      uint32_t mask = 0;
      if (strcasecmp(level, "ALL") == 0) {
        mask = ~0U;
      } else if (strcasecmp(level, "VERSION") == 0) {
        mask = (1<<MCCL_LOG_VERSION);
      } else if (strcasecmp(level, "WARN") == 0) {
        mask = (1<<MCCL_LOG_WARN);
      } else if (strcasecmp(level, "INFO") == 0) {
        mask = (1<<MCCL_LOG_INFO);
      } else if (strcasecmp(level, "ABORT") == 0) {
        mask = (1<<MCCL_LOG_ABORT);
      } else if (strcasecmp(level, "TRACE") == 0) {
        mask = (1<<MCCL_LOG_TRACE);
      } else {
        // Silently fail.
      }
      if (mask) {
        if (invert) mcclDebugTimestampLevels &= ~mask;
        else mcclDebugTimestampLevels |= mask;
      }
      level = strtok(NULL, ",");
    }
    free(timestampsDup);
  }

  // Store a copy of the timestamp format with space for the subseconds, if used.
  const char* tsFormat = getEnvFunc("MCCL_DEBUG_TIMESTAMP_FORMAT");
  if (tsFormat == nullptr) tsFormat = "[%F %T] ";
  mcclDebugTimestampSubsecondsStart = -1;
  // Find where the subseconds are in the format.
  for (int i=0; tsFormat[i] != '\0'; ++i) {
    if (tsFormat[i]=='%' && tsFormat[i+1]=='%') { // Next two chars are "%"
      // Skip the next character, too, and restart checking after that.
      ++i;
      continue;
    }
    if (tsFormat[i]=='%' &&                               // Found a percentage
        ('1' <= tsFormat[i+1] && tsFormat[i+1] <= '9') && // Next char is a digit between 1 and 9 inclusive
        tsFormat[i+2]=='f'                                // Two characters later is an "f"
        ) {
      constexpr int replaceLen = sizeof("%Xf") - 1;
      mcclDebugTimestampSubsecondDigits = tsFormat[i+1] - '0';
      if (mcclDebugTimestampSubsecondDigits + strlen(tsFormat) - replaceLen > sizeof(mcclDebugTimestampFormat) - 1) {
        // Won't fit; fall back on the default.
        break;
      }
      mcclDebugTimestampSubsecondsStart = i;
      mcclDebugTimestampMaxSubseconds = 1;

      memcpy(mcclDebugTimestampFormat, tsFormat, i);
      for (int j=0; j<mcclDebugTimestampSubsecondDigits; ++j) {
        mcclDebugTimestampFormat[i+j] = ' ';
        mcclDebugTimestampMaxSubseconds *= 10;
      }
      strcpy(mcclDebugTimestampFormat+i+mcclDebugTimestampSubsecondDigits, tsFormat+i+replaceLen);
      break;
    }
  }
  if (mcclDebugTimestampSubsecondsStart == -1) {
    if (strlen(tsFormat) < sizeof(mcclDebugTimestampFormat)) {
      strcpy(mcclDebugTimestampFormat, tsFormat);
    } else {
      strcpy(mcclDebugTimestampFormat, "[%F %T] ");
    }
  }

  // Replace underscore with spaces... it is hard to put spaces in command line parameters.
  for (int i=0; mcclDebugTimestampFormat[i] != '\0'; ++i) {
    if (mcclDebugTimestampFormat[i]=='_') mcclDebugTimestampFormat[i] = ' ';
  }

  // Cache pid and hostname
  getHostName(hostname, 1024, '.');
  pid = getpid();

  /* Parse and expand the MCCL_DEBUG_FILE path and
   * then create the debug file. But don't bother unless the
   * MCCL_DEBUG level is > VERSION
   */
  const char* mcclDebugFileEnv = getEnvFunc("MCCL_DEBUG_FILE");
  if (mcclDebugFileEnv != NULL) {
    int c = 0;
    char debugFn[PATH_MAX+1] = "";
    char *dfn = debugFn;
    while (mcclDebugFileEnv[c] != '\0' && (dfn - debugFn) < PATH_MAX) {
      if (mcclDebugFileEnv[c++] != '%') {
        *dfn++ = mcclDebugFileEnv[c-1];
        continue;
      }
      switch (mcclDebugFileEnv[c++]) {
        case '%': // Double %
          *dfn++ = '%';
          break;
        case 'h': // %h = hostname
          dfn += snprintf(dfn, PATH_MAX + 1 - (dfn - debugFn), "%s", hostname);
          break;
        case 'p': // %p = pid
          dfn += snprintf(dfn, PATH_MAX + 1 - (dfn - debugFn), "%d", pid);
          break;
        default: // Echo everything we don't understand
          *dfn++ = '%';
          if ((dfn - debugFn) < PATH_MAX) {
            *dfn++ = mcclDebugFileEnv[c-1];
          }
          break;
      }
      if ((dfn - debugFn) > PATH_MAX) {
        // snprintf wanted to overfill the buffer: set dfn to the end
        // of the buffer (for null char) and it will naturally exit
        // the loop.
        dfn = debugFn + PATH_MAX;
      }
    }
    *dfn = '\0';
    if (debugFn[0] != '\0') {
      FILE *file = fopen(debugFn, "w");
      if (file != nullptr) {
        setlinebuf(file); // disable block buffering
        mcclDebugFile = file;
      }
    }
  }

  mcclEpoch = std::chrono::steady_clock::now();
  mcclDebugMask = tempMcclDebugMask;
  __atomic_store_n(&mcclDebugLevel, tempMcclDebugLevel, __ATOMIC_RELEASE);
}

/* Common logging function used by the INFO, WARN and TRACE macros
 * Also exported to the dynamically loadable Net transport modules so
 * they can share the debugging mechanisms and output files
 */
void mcclDebugLog(mcclDebugLogLevel level, unsigned long flags, const char *filefunc, int line, const char *fmt, ...) {
  int gotLevel = __atomic_load_n(&mcclDebugLevel, __ATOMIC_ACQUIRE);

  if (mcclDebugNoWarn != 0 && level == MCCL_LOG_WARN) { level = MCCL_LOG_INFO; flags = mcclDebugNoWarn; }

  // Save the last error (WARN) as a human readable string
  if (level == MCCL_LOG_WARN) {
    std::lock_guard<std::mutex> lock(mcclDebugMutex);
    va_list vargs;
    va_start(vargs, fmt);
    (void) vsnprintf(mcclLastError, sizeof(mcclLastError), fmt, vargs);
    va_end(vargs);
  }

  if (gotLevel >= 0 && (gotLevel < level || (flags & mcclDebugMask) == 0)) {
    return;
  }

  std::lock_guard<std::mutex> lock(mcclDebugMutex);
  if (mcclDebugLevel < 0)
    mcclDebugInit();
  if (mcclDebugLevel < level || ((flags & mcclDebugMask) == 0)) {
    return;
  }

  if (tid == -1) {
    tid = syscall(SYS_gettid);
  }

  char buffer[1024];
  size_t len = 0;

  // WARNs come with an extra newline at the beginning.
  if (level == MCCL_LOG_WARN) {
    buffer[len++] = '\n';
  };

  // Add the timestamp to the buffer if they are turned on for this level.
  if (mcclDebugTimestampLevels & (1<<level)) {
    if (mcclDebugTimestampFormat[0] != '\0') {
      struct timespec ts;
      clock_gettime(CLOCK_REALTIME, &ts);   // clock_gettime failure should never happen
      std::tm nowTm;
      localtime_r(&ts.tv_sec, &nowTm);

      // Add the subseconds portion if it is part of the format.
      char localTimestampFormat[sizeof(mcclDebugTimestampFormat)];
      const char* pformat = mcclDebugTimestampFormat;
      if (mcclDebugTimestampSubsecondsStart != -1) {
        pformat = localTimestampFormat;   // Need to use the local version which has subseconds
        memcpy(localTimestampFormat, mcclDebugTimestampFormat, mcclDebugTimestampSubsecondsStart);
        snprintf(localTimestampFormat + mcclDebugTimestampSubsecondsStart,
                 mcclDebugTimestampSubsecondDigits+1,
                 "%0*ld", mcclDebugTimestampSubsecondDigits,
                 ts.tv_nsec / (1000000000UL/mcclDebugTimestampMaxSubseconds));
        strcpy(    localTimestampFormat+mcclDebugTimestampSubsecondsStart+mcclDebugTimestampSubsecondDigits,
               mcclDebugTimestampFormat+mcclDebugTimestampSubsecondsStart+mcclDebugTimestampSubsecondDigits);
      }

      // Format the time. If it runs out of space, fall back on a simpler format.
      int adv = std::strftime(buffer+len, sizeof(buffer)-len, pformat, &nowTm);
      if (adv==0 && mcclDebugTimestampFormat[0] != '\0') {
        // Ran out of space. Fall back on the default. This should never fail.
        adv = std::strftime(buffer+len, sizeof(buffer)-len, "[%F %T] ", &nowTm);
      }
      len += adv;
    }
  }
  len = std::min(len, sizeof(buffer)-1);  // prevent overflows

  // Add hostname, pid and tid portion of the log line.
  if (level != MCCL_LOG_VERSION) {
    len += snprintf(buffer+len, sizeof(buffer)-len, "%s:%d:%d ", hostname, pid, tid);
    len = std::min(len, sizeof(buffer)-1);  // prevent overflows
  }

  int musaDev = 0;
  if (!env_plugin_finalize && !(level == MCCL_LOG_TRACE && flags == MCCL_CALL)) {
    (void)musaGetDevice(&musaDev);
  }

  // Add level specific formatting.
  if (level == MCCL_LOG_WARN) {
    len += snprintf(buffer+len, sizeof(buffer)-len, "[%d] %s:%d MCCL WARN ", musaDev, filefunc, line);
    if (mcclWarnSetDebugInfo) __atomic_store_n(&mcclDebugLevel, MCCL_LOG_INFO, __ATOMIC_RELEASE);
  } else if (level == MCCL_LOG_INFO) {
    len += snprintf(buffer+len, sizeof(buffer)-len, "[%d] MCCL INFO ", musaDev);
  } else if (level == MCCL_LOG_TRACE && flags == MCCL_CALL) {
    len += snprintf(buffer+len, sizeof(buffer)-len, "MCCL CALL ");
  } else if (level == MCCL_LOG_TRACE) {
    auto delta = std::chrono::steady_clock::now() - mcclEpoch;
    double timestamp = std::chrono::duration_cast<std::chrono::duration<double>>(delta).count()*1000;
    len += snprintf(buffer+len, sizeof(buffer)-len, "[%d] %f %s:%d MCCL TRACE ", musaDev, timestamp, filefunc, line);
  }
  len = std::min(len, sizeof(buffer)-1);  // prevent overflows

  // Add the message as given by the call site.
  va_list vargs;
  va_start(vargs, fmt);
  len += vsnprintf(buffer+len, sizeof(buffer)-len, fmt, vargs);
  va_end(vargs);
  // vsnprintf may return len >= sizeof(buffer) in the case of a truncated output.
  // Rewind len so that we can replace the final \0 by "\n"
  len = std::min(len, sizeof(buffer)-1);  // prevent overflows

  // Add a newline and write it to the debug file. No terminating null is
  // necessary since we write bytes instead of the string.
  buffer[len++] = '\n';
  fwrite(buffer, 1, len, mcclDebugFile);
}

void mcclDebugEvent(mcclLogEventSeverity severity, mcclErrorDomain domain,
                    unsigned long flags, const char *filefunc, int line,
                    const char *fmt, ...) {
  // Shared with mcclDebugLog: serialize event formatting and the console/file
  // writes so MCCL threads cannot interleave fragments of separate events.
  std::lock_guard<std::mutex> lock(mcclDebugMutex);
  if (mcclDebugLevel < 0) mcclDebugInit();
  // Severe events are production breadcrumbs for paths that may terminate
  // the current operation.  They must never be hidden by a user-provided
  // severity/domain/subsystem filter.  Warn/fallback events retain the old
  // filtering behavior so enabling debug output does not become noisy.
  if (severity < MCCL_LOG_SEVERE || severity >= MCCL_LOG_EVENT_SEVERITY_COUNT) {
    return;
  }
  if (severity != MCCL_LOG_SEVERE) {
    bool subsystemAllowed = (flags & mcclDebugMask) != 0;
    if ((mcclEventSeverityMask & (1u << severity)) == 0 ||
        domain < MCCL_DOMAIN_UNKNOWN || domain >= MCCL_DOMAIN_COUNT ||
        (mcclEventDomainMask & (1ULL << domain)) == 0 ||
        !subsystemAllowed) {
      return;
    }
  } else if (domain < MCCL_DOMAIN_UNKNOWN || domain >= MCCL_DOMAIN_COUNT) {
    // A malformed domain must not hide a severe breadcrumb.  Preserve the
    // event and make the uncertainty visible in the rendered domain field.
    domain = MCCL_DOMAIN_UNKNOWN;
  }

  if (tid == -1) tid = syscall(SYS_gettid);
  char buffer[1024];
  size_t len = 0;
  // Pass sizeof(buffer)-1 to leave room for the final newline.
  mcclEventAppendFormat(buffer, sizeof(buffer) - 1, &len, "[MCCL][%s]",
                        mcclEventSeverityName(severity));
  if (mcclEventDomainTag) {
    mcclEventAppendFormat(buffer, sizeof(buffer) - 1, &len, "[domain=%s]",
                          mcclErrorDomainName(domain));
  }
  mcclEventAppendFormat(buffer, sizeof(buffer) - 1, &len, " %s:%d ", filefunc, line);
  va_list vargs;
  va_start(vargs, fmt);
  if (len < sizeof(buffer) - 1) {
    int written = vsnprintf(buffer + len, sizeof(buffer) - 1 - len, fmt, vargs);
    if (written > 0) len += std::min((size_t)written, sizeof(buffer) - 2 - len);
  }
  va_end(vargs);
  buffer[len++] = '\n';

  FILE* console = severity == MCCL_LOG_SEVERE ? stderr : stdout;
  fwrite(buffer, 1, len, console);
  fflush(console);
  if (mcclDebugFile != stdout && mcclDebugFile != stderr) {
    fwrite(buffer, 1, len, mcclDebugFile);
    fflush(mcclDebugFile);
  }
}

// Non-deprecated version for internal use.
extern "C"
__attribute__ ((visibility("default")))
void mcclResetDebugInitInternal() {
  // Cleans up from a previous mcclDebugInit() and reruns.
  // Use this after changing MCCL_DEBUG and related parameters in the environment.
  std::lock_guard<std::mutex> lock(mcclDebugMutex);
  // Let mcclDebugInit() know to complete the reset.
  __atomic_store_n(&mcclDebugLevel, MCCL_DEBUG_RESET_TRIGGERED, __ATOMIC_RELEASE);
}

// In place of: MCCL_API(void, mcclResetDebugInit);
extern "C"
__attribute__ ((visibility("default")))
#if !defined(__MUSA_ARCH__)
__attribute__ ((alias("mcclResetDebugInit")))
#endif
void pmcclResetDebugInit();
extern "C"
__attribute__ ((visibility("default")))
__attribute__ ((weak))
__attribute__ ((deprecated("mcclResetDebugInit is not supported as part of the MCCL API and will be removed in the future")))
void mcclResetDebugInit();


void mcclResetDebugInit() {
  // This is now deprecated as part of the MCCL API. It will be removed
  // from the API in the future. It is still available as an
  // exported symbol.
  mcclResetDebugInitInternal();
}

MCCL_PARAM(SetThreadName, "SET_THREAD_NAME", 0);

void mcclSetThreadName(pthread_t thread, const char *fmt, ...) {
  // pthread_setname_np is nonstandard GNU extension
  // needs the following feature test macro
#ifdef _GNU_SOURCE
  if (mcclParamSetThreadName() != 1) return;
  char threadName[MCCL_THREAD_NAMELEN];
  va_list vargs;
  va_start(vargs, fmt);
  vsnprintf(threadName, MCCL_THREAD_NAMELEN, fmt, vargs);
  va_end(vargs);
  pthread_setname_np(thread, threadName);
#endif
}
