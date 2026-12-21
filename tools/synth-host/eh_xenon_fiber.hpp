#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <pthread.h>

namespace eh {

struct EhFiber {
  using EntryFn = void (*)(void*);

  std::mutex mu;
  std::condition_variable cv;
  bool runnable = false;
  bool exit_requested = false;
  bool is_main_thread_fiber = false;
  bool joined = false;
  pthread_t thread{};
  EntryFn entry = nullptr;
  void* arg = nullptr;
  EhFiber* return_fallback = nullptr;
};

inline thread_local EhFiber* g_tls_current_fiber = nullptr;

inline void eh_park_until_runnable(EhFiber* f) {
  std::unique_lock<std::mutex> lock(f->mu);
  f->cv.wait(lock, [f] { return f->runnable || f->exit_requested; });
  f->runnable = false;
}

inline void eh_wake_fiber(EhFiber* f) {
  {
    std::lock_guard<std::mutex> lock(f->mu);
    f->runnable = true;
  }
  f->cv.notify_one();
}

inline void* eh_fiber_pthread_trampoline(void* raw) {
  auto* f = static_cast<EhFiber*>(raw);
  g_tls_current_fiber = f;
  eh_park_until_runnable(f);
  if (!f->exit_requested && f->entry) {
    f->entry(f->arg);
  }
  if (!f->exit_requested && f->return_fallback) {
    eh_wake_fiber(f->return_fallback);
  }
  return nullptr;
}

inline EhFiber* eh_convert_thread_to_fiber(void* param) {
  if (g_tls_current_fiber != nullptr) return nullptr;
  auto* f = new EhFiber();
  f->is_main_thread_fiber = true;
  f->arg = param;
  g_tls_current_fiber = f;
  return f;
}

inline bool eh_convert_fiber_to_thread() {
  EhFiber* f = g_tls_current_fiber;
  if (!f || !f->is_main_thread_fiber) return false;
  g_tls_current_fiber = nullptr;
  delete f;
  return true;
}

inline EhFiber* eh_create_fiber(EhFiber::EntryFn entry, void* arg, EhFiber* fallback) {
  auto* f = new EhFiber();
  f->entry = entry;
  f->arg = arg;
  f->return_fallback = fallback;
  if (pthread_create(&f->thread, nullptr, eh_fiber_pthread_trampoline, f) != 0) {
    delete f;
    return nullptr;
  }
  return f;
}

inline void eh_switch_to_fiber(EhFiber* target) {
  EhFiber* self = g_tls_current_fiber;
  if (!self || !target || self == target) return;
  eh_wake_fiber(target);
  eh_park_until_runnable(self);
}

inline void eh_delete_fiber(EhFiber* f) {
  if (!f) return;
  if (!f->is_main_thread_fiber && !f->joined) {
    {
      std::lock_guard<std::mutex> lock(f->mu);
      f->exit_requested = true;
    }
    f->cv.notify_one();
    pthread_join(f->thread, nullptr);
    f->joined = true;
  }
  if (g_tls_current_fiber == f) {
    g_tls_current_fiber = nullptr;
  }
  delete f;
}

}
