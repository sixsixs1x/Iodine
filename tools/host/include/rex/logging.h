#pragma once

#include <cstdio>
#include <cstdlib>

namespace eh::log {
void Fatal(const char* msg) noexcept;
}

#define REXCPU_TRACE(...) ((void)0)
#define REXCPU_DEBUG(...) ((void)0)
#define REXCPU_INFO(...) ((void)0)
#define REXCPU_WARN(...) ((void)0)
#define REXCPU_ERROR(...) ((void)0)

#define REXLOG_TRACE(...) ((void)0)
#define REXLOG_DEBUG(...) ((void)0)
#define REXLOG_INFO(...) ((void)0)
#define REXLOG_WARN(...) ((void)0)
#define REXLOG_ERROR(...) ((void)0)

#define REX_FATAL(...) ::eh::log::Fatal("REX_FATAL")
#define REX_FATAL_IF(cond, ...) \
  do {                          \
    if (cond) [[unlikely]] {    \
      ::eh::log::Fatal(#cond);  \
    }                           \
  } while (0)
