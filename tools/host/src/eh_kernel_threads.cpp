#include <eh_kernel.hpp>
#include <rex/chrono/clock.h>
#include <rex/logging.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

#ifdef __EMSCRIPTEN__
#include <emscripten/threading.h>
#endif

namespace eh {

bool audio_trace_in_pump() noexcept;
void audio_trace_add_pump_wait(uint64_t us) noexcept;
uint64_t audio_trace_now_us() noexcept;
void sleep_trace_note_signal(const void* obj) noexcept;
void sleep_trace_note_wait(uint32_t kind, uint64_t t0_us, int64_t req_us, uint32_t status, const void* sig_obj) noexcept;
void sleep_trace_note_abs(uint32_t kind) noexcept;
constexpr uint32_t kSlpTraceDelay = 1u, kSlpTraceWaitOne = 2u, kSlpTraceWaitMany = 3u;

namespace {

thread_local EhThreadLocal g_tls_thread;
std::atomic<uint32_t> g_next_thread_id{0xF8000004u};

struct EhThreadObj : public EhObject {
  pthread_t host_thread{};
  uint32_t entry_va = 0;
  uint32_t param = 0;
  uint32_t param2 = 0;
  uint32_t stack_base = 0;
  uint32_t stack_size = 0;
  uint32_t kthread_va = 0;
  uint32_t kpcr_va = 0;
  uint32_t tid = 0;
  bool suspended = false;
  uint32_t suspend_count = 0;
  bool started = false;
  std::mutex start_mu;
  std::condition_variable start_cv;
};

struct EhFiberNode {
  uint32_t guest_fiber_va = 0;
  uint32_t entry_va = 0;
  uint32_t param = 0;
  uint32_t stack_base = 0;
  uint32_t stack_size = 0;
  uint32_t carrier_tid = 0;
  uint32_t carrier_kpcr = 0;
  uint32_t carrier_kthread = 0;
  uint32_t carrier_handle = 0;
  bool is_main = false;
  bool runnable = false;
  bool exit_req = false;
  bool joined = false;
  std::mutex mu;
  std::condition_variable cv;
  pthread_t thread{};
  PPCContext saved_ctx{};
  EhFiberNode* return_fallback = nullptr;
};

std::mutex g_fiber_map_mu;
std::unordered_map<uint32_t, EhFiberNode*> g_fiber_by_va;
thread_local EhFiberNode* g_tls_fiber = nullptr;

std::mutex g_wait_all_mu;
std::condition_variable g_wait_all_cv;

void notify_wait_all() {
  std::lock_guard<std::mutex> lk(g_wait_all_mu);
  g_wait_all_cv.notify_all();
}

struct UserApcItem {
  uint32_t routine = 0;
  uint32_t arg1 = 0;
  uint32_t arg2 = 0;
  uint32_t arg3 = 0;
};
std::mutex g_apc_mu;
std::unordered_map<uint32_t, std::deque<UserApcItem>> g_apc_queues;

bool has_pending_apc(uint32_t tid) {
  if (tid == 0) return false;
  std::lock_guard<std::mutex> lk(g_apc_mu);
  auto it = g_apc_queues.find(tid);
  return it != g_apc_queues.end() && !it->second.empty();
}

void clear_thread_apcs(uint32_t tid) {
  if (tid == 0) return;
  std::lock_guard<std::mutex> lk(g_apc_mu);
  g_apc_queues.erase(tid);
}

struct ActiveTimerEntry {
  std::weak_ptr<EhObject> obj;
  const EhObject* raw_ptr = nullptr;
  uint32_t apc_tid = 0;
  uint32_t apc_routine = 0;
  uint32_t apc_arg = 0;
  uint32_t dpc_va = 0;
  uint64_t dispatched_seq = 0;
};
struct TimerFireSeqEntry {
  std::weak_ptr<EhObject> obj;
  uint64_t seq = 0;
};
std::mutex g_timers_mu;
std::vector<ActiveTimerEntry> g_active_timers;
std::mutex g_timer_seq_mu;
std::unordered_map<const EhObject*, TimerFireSeqEntry> g_timer_fire_seq;

uint64_t read_timer_fire_seq(const std::shared_ptr<EhObject>& obj) {
  std::lock_guard<std::mutex> slk(g_timer_seq_mu);
  auto it = g_timer_fire_seq.find(obj.get());
  if (it == g_timer_fire_seq.end()) return 0ull;
  if (it->second.obj.owner_before(obj) || obj.owner_before(it->second.obj)) {
    it->second.obj = obj;
    it->second.seq = 0ull;
  }
  return it->second.seq;
}

uint64_t bump_timer_fire_seq(const std::shared_ptr<EhObject>& obj) {
  std::lock_guard<std::mutex> slk(g_timer_seq_mu);
  auto& st = g_timer_fire_seq[obj.get()];
  if (st.obj.owner_before(obj) || obj.owner_before(st.obj)) {
    st.obj = obj;
    st.seq = 0ull;
  }
  st.seq += 1ull;
  return st.seq;
}

void erase_timer_fire_seq_if_match(const std::shared_ptr<EhObject>& obj) {
  std::lock_guard<std::mutex> slk(g_timer_seq_mu);
  auto it = g_timer_fire_seq.find(obj.get());
  if (it != g_timer_fire_seq.end() &&
      !it->second.obj.owner_before(obj) && !obj.owner_before(it->second.obj)) {
    g_timer_fire_seq.erase(it);
  }
}

void erase_timer_fire_seq_if_expired(const EhObject* ptr) {
  std::lock_guard<std::mutex> slk(g_timer_seq_mu);
  auto it = g_timer_fire_seq.find(ptr);
  if (it != g_timer_fire_seq.end() && it->second.obj.expired()) {
    g_timer_fire_seq.erase(it);
  }
}

inline uint64_t steady_now_ns() noexcept {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

inline uint64_t nt_timeout_to_rel_us(int64_t t) noexcept {
  if (t < 0) {
    return static_cast<uint64_t>(-t) / 10ull;
  }
  if (t == 0) {
    return 0ull;
  }
  const uint64_t now = rex::chrono::Clock::QueryGuestSystemTime();
  return (static_cast<uint64_t>(t) > now) ? ((static_cast<uint64_t>(t) - now) / 10ull) : 0ull;
}

inline uint64_t nt_timeout_to_rel_ns(int64_t t) noexcept {
  if (t < 0) {
    return static_cast<uint64_t>(-t) * 100ull;
  }
  if (t == 0) {
    return 0ull;
  }
  const uint64_t now = rex::chrono::Clock::QueryGuestSystemTime();
  return (static_cast<uint64_t>(t) > now) ? ((static_cast<uint64_t>(t) - now) * 100ull) : 0ull;
}

void sync_guest_dispatcher_header(const std::shared_ptr<EhObject>& obj);

bool check_timer_due_locked(const std::shared_ptr<EhObject>& obj) {
  if (!obj || obj->type != EhObjType::Timer || !obj->timer_active) return false;
  const uint64_t now_ns = steady_now_ns();
  if (now_ns < obj->timer_due_ns) return false;
  sleep_trace_note_signal(obj.get());
  obj->signaled = true;
  bump_timer_fire_seq(obj);
  if (obj->timer_period_ms > 0u) {
    const uint64_t period_ns = static_cast<uint64_t>(obj->timer_period_ms) * 1000000ull;
    obj->timer_due_ns += period_ns;
    if (obj->timer_due_ns <= now_ns) obj->timer_due_ns = now_ns + period_ns;
  } else {
    obj->timer_active = false;
  }
  sync_guest_dispatcher_header(obj);
  if (obj->manual_reset) obj->cv.notify_all();
  else obj->cv.notify_one();
  return true;
}

uint32_t arm_active_timer(const std::shared_ptr<EhObject>& obj, uint64_t due_ns, uint32_t period_ms,
                          bool clear_signaled, uint32_t apc_tid, uint32_t apc_routine, uint32_t apc_arg,
                          uint32_t dpc_va) {
  std::lock_guard<std::mutex> tlk(g_timers_mu);
  uint32_t was_active = 0;
  uint64_t cur_seq = 0;
  {
    std::lock_guard<std::mutex> olk(obj->mu);
    was_active = obj->timer_active ? 1u : 0u;
    obj->type = EhObjType::Timer;
    if (clear_signaled) obj->signaled = false;
    obj->timer_period_ms = period_ms;
    obj->timer_due_ns = due_ns;
    obj->timer_active = true;
    cur_seq = read_timer_fire_seq(obj);
    sync_guest_dispatcher_header(obj);
  }
  for (auto& e : g_active_timers) {
    if (auto sp = e.obj.lock(); sp && sp.get() == obj.get()) {
      e.apc_tid = apc_tid;
      e.apc_routine = apc_routine;
      e.apc_arg = apc_arg;
      e.dpc_va = dpc_va;
      e.dispatched_seq = cur_seq;
      return was_active;
    }
  }
  g_active_timers.push_back(ActiveTimerEntry{obj, obj.get(), apc_tid, apc_routine, apc_arg, dpc_va, cur_seq});
  return was_active;
}

void dispatch_guest_dpc(uint32_t dpc_va, uint32_t arg1, uint32_t arg2) {
  if (dpc_va == 0) return;
  uint8_t* base = EhKernel::instance().membase();
  g_st32(base, dpc_va + 20, arg1);
  g_st32(base, dpc_va + 24, arg2);
  const uint32_t routine = g_ld32(base, dpc_va + 12);
  const uint32_t deferred_ctx = g_ld32(base, dpc_va + 16);
  if (routine != 0) {
    eh_run_guest_callback(routine, dpc_va, deferred_ctx, arg1, arg2);
  }
}

uint32_t cancel_active_timer(const std::shared_ptr<EhObject>& obj, bool return_signaled = false) {
  std::lock_guard<std::mutex> tlk(g_timers_mu);
  uint32_t prev = 0;
  {
    std::lock_guard<std::mutex> olk(obj->mu);
    prev = return_signaled ? (obj->signaled ? 1u : 0u) : (obj->timer_active ? 1u : 0u);
    obj->timer_active = false;
    obj->timer_period_ms = 0;
  }
  erase_timer_fire_seq_if_match(obj);
  const EhObject* ptr = obj.get();
  g_active_timers.erase(
      std::remove_if(g_active_timers.begin(), g_active_timers.end(),
                     [ptr](const ActiveTimerEntry& e) {
                       auto sp = e.obj.lock();
                       if (!sp) {
                         erase_timer_fire_seq_if_expired(e.raw_ptr);
                         return true;
                       }
                       return sp.get() == ptr;
                     }),
      g_active_timers.end());
  return prev;
}

void unregister_active_timer(const EhObject* ptr) {
  std::lock_guard<std::mutex> lk(g_timers_mu);
  g_active_timers.erase(
      std::remove_if(g_active_timers.begin(), g_active_timers.end(),
                     [ptr](const ActiveTimerEntry& e) {
                       auto sp = e.obj.lock();
                       if (!sp) {
                         erase_timer_fire_seq_if_expired(e.raw_ptr);
                         return true;
                       }
                       if (sp.get() == ptr) {
                         erase_timer_fire_seq_if_match(sp);
                         return true;
                       }
                       return false;
                     }),
      g_active_timers.end());
}

void sync_guest_dispatcher_header(const std::shared_ptr<EhObject>& obj) {
  if (!obj || obj->guest_obj_ptr == 0) return;
  uint8_t* base = EhKernel::instance().membase();
  int32_t state = 0;
  if (obj->type == EhObjType::Event || obj->type == EhObjType::Timer || obj->type == EhObjType::Thread) {
    state = obj->signaled ? 1 : 0;
  } else if (obj->type == EhObjType::Semaphore) {
    state = obj->sem_count;
  } else if (obj->type == EhObjType::Mutant) {
    state = (obj->owner_thread_id == 0) ? 1 : -obj->mutant_recursion;
  }
  g_st32(base, obj->guest_obj_ptr + 4, static_cast<uint32_t>(state));
}

void sync_from_guest_dispatcher_header(const std::shared_ptr<EhObject>& obj) {
  if (!obj || obj->guest_obj_ptr == 0) return;
  uint8_t* base = EhKernel::instance().membase();
  const uint8_t hdr_type = g_ld8(base, obj->guest_obj_ptr + 0);
  const int32_t gsig = static_cast<int32_t>(g_ld32(base, obj->guest_obj_ptr + 4));
  if (obj->type == EhObjType::Event) {
    if (hdr_type == 0) obj->manual_reset = true;
    else if (hdr_type == 1) obj->manual_reset = false;
    obj->signaled = (gsig > 0);
  } else if (obj->type == EhObjType::Timer) {
    if (hdr_type == 8) obj->manual_reset = true;
    else if (hdr_type == 9) obj->manual_reset = false;
    obj->signaled = (gsig > 0);
  } else if (obj->type == EhObjType::Semaphore) {
    obj->sem_count = gsig;
  }
}

bool is_object_ready_locked(const std::shared_ptr<EhObject>& obj, uint32_t tid,
                            bool* out_timer_fired = nullptr) {
  sync_from_guest_dispatcher_header(obj);
  if (obj->type == EhObjType::Timer) {
    if (check_timer_due_locked(obj) && out_timer_fired) *out_timer_fired = true;
  }
  switch (obj->type) {
    case EhObjType::Event:
    case EhObjType::Timer:
    case EhObjType::Thread:
    case EhObjType::File:
      return obj->signaled;
    case EhObjType::Semaphore:
      return obj->sem_count > 0;
    case EhObjType::Mutant:
      return (obj->owner_thread_id == 0 || obj->owner_thread_id == tid);
    default:
      return true;
  }
}

bool try_consume_locked(const std::shared_ptr<EhObject>& obj, uint32_t tid,
                        bool* out_timer_fired = nullptr) {
  sync_from_guest_dispatcher_header(obj);
  if (obj->type == EhObjType::Timer) {
    if (check_timer_due_locked(obj) && out_timer_fired) *out_timer_fired = true;
  }
  switch (obj->type) {
    case EhObjType::Event:
    case EhObjType::Timer:
      if (obj->signaled) {
        if (!obj->manual_reset) {
          obj->signaled = false;
          sync_guest_dispatcher_header(obj);
        }
        return true;
      }
      return false;
    case EhObjType::Thread:
    case EhObjType::File:
      return obj->signaled;
    case EhObjType::Semaphore:
      if (obj->sem_count > 0) {
        --obj->sem_count;
        sync_guest_dispatcher_header(obj);
        return true;
      }
      return false;
    case EhObjType::Mutant:
      if (obj->owner_thread_id == 0 || obj->owner_thread_id == tid) {
        obj->owner_thread_id = tid;
        ++obj->mutant_recursion;
        obj->signaled = false;
        sync_guest_dispatcher_header(obj);
        return true;
      }
      return false;
    default:
      return true;
  }
}

void* guest_thread_trampoline(void* raw) {
  auto* holder = static_cast<std::shared_ptr<EhThreadObj>*>(raw);
  std::shared_ptr<EhThreadObj> t = *holder;
  delete holder;

  auto& k = EhKernel::instance();
  {
    std::unique_lock<std::mutex> lk(t->start_mu);
    t->start_cv.wait(lk, [&] { return t->suspend_count == 0u || k.is_shutting_down(); });
  }
  if (k.is_shutting_down()) {
    k.telemetry().threads_active.fetch_sub(1, std::memory_order_relaxed);
    return nullptr;
  }

  init_guest_thread_structures(t->stack_base, t->stack_size, t->tid);
  auto& tls = current_thread();
  tls.handle = t->handle;
  tls.watch_slot = eh_register_thread_watch(t->tid, t->param ? t->param : t->entry_va);
  t->kpcr_va = tls.kpcr_va;
  t->kthread_va = tls.kthread_va;

  PPCContext ctx{};
  ctx.fpscr.InitHost();
  ctx.r1.u32 = t->stack_base + t->stack_size - 0x100u;
  ctx.r13.u32 = tls.kpcr_va;
  ctx.r3.u64 = t->param;
  ctx.r4.u64 = t->param2;
  tls.ctx = &ctx;

  PPCFunc* fn = k.lookup_guest_func(t->entry_va);
  if (fn) {
    fn(ctx, k.membase());
  } else {
    std::fprintf(stderr, "[eh-thread] Missing guest thread entry 0x%08X\n", t->entry_va);
  }

  tls.ctx = nullptr;
  clear_thread_apcs(tls.thread_id);
  if (tls.watch_slot < kMaxWatchThreads) g_thread_watch[tls.watch_slot].exited.store(1u, std::memory_order_relaxed);
  eh_signal_object(t);
  k.telemetry().threads_active.fetch_sub(1, std::memory_order_relaxed);
  return nullptr;
}

void fiber_park(EhFiberNode* f) {
  std::unique_lock<std::mutex> lk(f->mu);
  f->cv.wait(lk, [f] { return f->runnable || f->exit_req || EhKernel::instance().is_shutting_down(); });
  f->runnable = false;
}

void fiber_wake(EhFiberNode* f) {
  {
    std::lock_guard<std::mutex> lk(f->mu);
    f->runnable = true;
  }
  f->cv.notify_one();
}

struct EhFiberExit {};

void* fiber_pthread_trampoline(void* raw) {
  auto* f = static_cast<EhFiberNode*>(raw);
  g_tls_fiber = f;
  fiber_park(f);
  if (!f->exit_req && !EhKernel::instance().is_shutting_down() && f->entry_va != 0) {
    auto& k = EhKernel::instance();
    auto& tls = current_thread();
    tls.thread_id = f->carrier_tid;
    tls.kpcr_va = f->carrier_kpcr;
    tls.kthread_va = f->carrier_kthread;
    tls.handle = f->carrier_handle;
    PPCContext ctx = f->saved_ctx;
    ctx.fpscr.InitHost();
    ctx.r1.u32 = f->stack_base + f->stack_size - 0x100u;
    ctx.r13.u32 = f->carrier_kpcr;
    ctx.r3.u64 = f->param;
    tls.ctx = &ctx;
    PPCFunc* fn = k.lookup_guest_func(f->entry_va);
    try {
      if (fn) fn(ctx, k.membase());
    } catch (const EhFiberExit&) {
    }
    tls.ctx = nullptr;
  }
  if (!f->exit_req && f->return_fallback) {
    fiber_wake(f->return_fallback);
  }
  return nullptr;
}

}

EhThreadLocal& current_thread() noexcept { return g_tls_thread; }

uint32_t init_guest_thread_structures(uint32_t stack_base, uint32_t stack_size, uint32_t thread_id) {
  auto& k = EhKernel::instance();
  uint8_t* base = k.membase();
  auto& tls = current_thread();

  const uint32_t kpcr_va = k.mem().alloc_kernel_scratch(0x400u, 64);
  const uint32_t kthread_va = k.mem().alloc_kernel_scratch(0x400u, 64);

  const auto& xtls = k.xex().tls;
  const uint32_t tls_bytes = std::max<uint32_t>(xtls.data_size + xtls.slot_count * 4u + 0x100u, 0x1000u);
  const uint32_t tls_va = k.mem().alloc_virtual(0, tls_bytes, 0x1000u, 0x04u);
  const uint32_t tls_ptr = tls_va + 0x100u;
  if (xtls.raw_data_address && xtls.raw_data_size) {
    std::memcpy(guest_ptr(base, tls_ptr), guest_ptr(base, xtls.raw_data_address), xtls.raw_data_size);
  }

  g_st32(base, kpcr_va + 0x00, tls_ptr);
  g_st32(base, kpcr_va + 0x30, kpcr_va);
  g_st32(base, kpcr_va + 0x70, stack_base + stack_size);
  g_st32(base, kpcr_va + 0x74, stack_base);
  g_st32(base, kpcr_va + 0x100, kthread_va);
  g_st8(base, kpcr_va + 0x10C, static_cast<uint8_t>(thread_id % 6u));

  g_st8(base, kthread_va + 0x00, 6u);
  g_st32(base, kthread_va + 0x5C, stack_base + stack_size);
  g_st32(base, kthread_va + 0x60, stack_base);
  g_st32(base, kthread_va + 0x68, tls_ptr);
  g_st32(base, kthread_va + 0x14C, thread_id);
  g_st8(base, kthread_va + 0x154, 1u);
  g_st32(base, kthread_va + 0x160, 0u);
  g_st32(base, kthread_va + 0x164, 0u);

  tls.thread_id = thread_id;
  tls.kpcr_va = kpcr_va;
  tls.kthread_va = kthread_va;
  tls.tls_va = tls_ptr;
  tls.stack_base = stack_base;
  tls.stack_size = stack_size;
  return kpcr_va;
}

void eh_run_guest_callback(uint32_t guest_fn_va, uint32_t r3, uint32_t r4, uint32_t r5,
                           uint32_t r6) {
  auto& k = EhKernel::instance();
  PPCFunc* fn = k.lookup_guest_func(guest_fn_va);
  if (!fn) return;
  auto& tls = current_thread();
  if (tls.kpcr_va == 0) {
    uint32_t sb = k.mem().alloc_stack(0x40000u);
    init_guest_thread_structures(sb, 0x40000u, g_next_thread_id.fetch_add(4u));
  }
  if (tls.cb_stack_base == 0) {
    tls.cb_stack_base = k.mem().alloc_stack(0x20000u);
    tls.cb_stack_sp = tls.cb_stack_base + 0x20000u - 0x200u;
  }
  const uint32_t saved_sp = tls.cb_stack_sp;
  uint32_t run_sp = saved_sp;
  if (saved_sp <= tls.cb_stack_base + 0x4000u) {
    run_sp = k.mem().alloc_stack(0x10000u) + 0x10000u - 0x200u;
  } else {
    tls.cb_stack_sp = saved_sp - 0x4000u;
  }
  PPCContext* prev_ctx = tls.ctx;
  PPCContext ctx{};
  ctx.fpscr.InitHost();
  ctx.r1.u32 = run_sp;
  ctx.r13.u32 = tls.kpcr_va;
  ctx.r3.u64 = r3;
  ctx.r4.u64 = r4;
  ctx.r5.u64 = r5;
  ctx.r6.u64 = r6;
  tls.ctx = &ctx;
  fn(ctx, k.membase());
  tls.ctx = prev_ctx;
  tls.cb_stack_sp = saved_sp;
}

void eh_enqueue_user_apc(uint32_t tid, uint32_t routine, uint32_t arg1, uint32_t arg2, uint32_t arg3) {
  if (tid == 0 || routine == 0) return;
  {
    std::lock_guard<std::mutex> lk(g_apc_mu);
    g_apc_queues[tid].push_back(UserApcItem{routine, arg1, arg2, arg3});
  }
  notify_wait_all();
}

bool eh_deliver_user_apcs() {
  const uint32_t tid = current_thread().thread_id;
  if (tid == 0) return false;
  bool delivered = false;
  for (;;) {
    std::vector<UserApcItem> batch;
    {
      std::lock_guard<std::mutex> lk(g_apc_mu);
      auto it = g_apc_queues.find(tid);
      if (it == g_apc_queues.end() || it->second.empty()) break;
      batch.assign(it->second.begin(), it->second.end());
      it->second.clear();
    }
    delivered = true;
    for (const auto& item : batch) {
      eh_run_guest_callback(item.routine, item.arg1, item.arg2, item.arg3);
    }
  }
  return delivered;
}

void eh_poll_timers() {
  struct FiredApc {
    uint32_t tid;
    uint32_t routine;
    uint32_t arg;
  };
  std::vector<FiredApc> apcs;
  std::vector<uint32_t> dpcs;
  bool any_fired = false;
  {
    std::lock_guard<std::mutex> tlk(g_timers_mu);
    auto it = g_active_timers.begin();
    while (it != g_active_timers.end()) {
      auto obj = it->obj.lock();
      if (!obj) {
        erase_timer_fire_seq_if_expired(it->raw_ptr);
        it = g_active_timers.erase(it);
        continue;
      }
      uint64_t pending_fires = 0;
      bool still_active = false;
      {
        std::lock_guard<std::mutex> olk(obj->mu);
        check_timer_due_locked(obj);
        const uint64_t cur_seq = read_timer_fire_seq(obj);
        if (cur_seq > it->dispatched_seq) {
          pending_fires = cur_seq - it->dispatched_seq;
          it->dispatched_seq = cur_seq;
        }
        still_active = obj->timer_active;
      }
      if (pending_fires > 0) {
        any_fired = true;
        const uint64_t capped = std::min<uint64_t>(pending_fires, 16ull);
        for (uint64_t k = 0; k < capped; ++k) {
          if (it->apc_routine != 0 && it->apc_tid != 0) {
            apcs.push_back(FiredApc{it->apc_tid, it->apc_routine, it->apc_arg});
          }
          if (it->dpc_va != 0) {
            dpcs.push_back(it->dpc_va);
          }
        }
      }
      if (!still_active) {
        erase_timer_fire_seq_if_match(obj);
        it = g_active_timers.erase(it);
      } else {
        ++it;
      }
    }
  }
  if (!apcs.empty() || !dpcs.empty()) {
    const uint64_t now_sys = rex::chrono::Clock::QueryGuestSystemTime();
    const uint32_t lo = static_cast<uint32_t>(now_sys & 0xFFFFFFFFull);
    const uint32_t hi = static_cast<uint32_t>(now_sys >> 32);
    for (const auto& a : apcs) {
      eh_enqueue_user_apc(a.tid, a.routine, a.arg, lo, hi);
    }
    for (uint32_t dpc_va : dpcs) {
      dispatch_guest_dpc(dpc_va, lo, hi);
    }
  }
  if (any_fired) {
    notify_wait_all();
  }
}

std::atomic<uint32_t> g_short_sleep_tick{0};

void eh_wake_short_sleepers() noexcept {
  g_short_sleep_tick.fetch_add(1u, std::memory_order_release);
#ifdef __EMSCRIPTEN__
  emscripten_futex_wake(&g_short_sleep_tick, INT_MAX);
#endif
}

void eh_reset_object(const std::shared_ptr<EhObject>& obj) {
  if (!obj) return;
  std::lock_guard<std::mutex> lk(obj->mu);
  obj->signaled = false;
  sync_guest_dispatcher_header(obj);
}

void eh_signal_object(const std::shared_ptr<EhObject>& obj) {
  if (!obj) return;
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    sleep_trace_note_signal(obj.get());
    if (obj->type == EhObjType::Event || obj->type == EhObjType::Timer ||
        obj->type == EhObjType::Thread || obj->type == EhObjType::File) {
      obj->signaled = true;
      sync_guest_dispatcher_header(obj);
      if (obj->manual_reset || obj->type == EhObjType::Thread || obj->type == EhObjType::File) {
        obj->cv.notify_all();
      } else {
        obj->cv.notify_one();
      }
    } else if (obj->type == EhObjType::Semaphore) {
      obj->sem_count = std::min(obj->sem_max, obj->sem_count + 1);
      sync_guest_dispatcher_header(obj);
      obj->cv.notify_one();
    }
  }
  notify_wait_all();
}

static uint32_t eh_wait_single_object_impl(const std::shared_ptr<EhObject>& obj, int64_t* timeout_100ns,
                                          bool alertable);

uint32_t eh_wait_single_object_ex(const std::shared_ptr<EhObject>& obj, int64_t* timeout_100ns,
                                  bool alertable) {
  if (!audio_trace_in_pump()) return eh_wait_single_object_impl(obj, timeout_100ns, alertable);
  const uint64_t t0 = audio_trace_now_us();
  const uint32_t rc = eh_wait_single_object_impl(obj, timeout_100ns, alertable);
  audio_trace_add_pump_wait(audio_trace_now_us() - t0);
  return rc;
}

uint32_t eh_wait_single_object(const std::shared_ptr<EhObject>& obj, int64_t* timeout_100ns) {
  return eh_wait_single_object_ex(obj, timeout_100ns, false);
}

static uint32_t eh_wait_single_object_impl(const std::shared_ptr<EhObject>& obj, int64_t* timeout_100ns,
                                          bool alertable) {
  if (!obj) return kStatusInvalidHandle;
  const uint32_t tid = current_thread().thread_id;

  {
    bool fired = false;
    bool ok = false;
    {
      std::lock_guard<std::mutex> lk(obj->mu);
      ok = try_consume_locked(obj, tid, &fired);
    }
    if (fired) eh_poll_timers();
    if (ok) return kStatusSuccess;
  }

  if (alertable && has_pending_apc(tid)) {
    eh_deliver_user_apcs();
    return kStatusUserApc;
  }

  if (timeout_100ns && *timeout_100ns == 0) return kStatusTimeout;

  auto deadline = std::chrono::steady_clock::time_point::max();
  int64_t trace_req_us = -1;
  if (timeout_100ns) {
    const uint64_t wait_us = nt_timeout_to_rel_us(*timeout_100ns);
    trace_req_us = static_cast<int64_t>(wait_us);
    if (wait_us == 0) {
      bool fired = false;
      bool ok = false;
      {
        std::lock_guard<std::mutex> lk(obj->mu);
        ok = try_consume_locked(obj, tid, &fired);
      }
      if (fired) eh_poll_timers();
      return ok ? kStatusSuccess : kStatusTimeout;
    }
    deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(wait_us);
  }

  const uint64_t trace_t0 = audio_trace_now_us();

  if (alertable || obj->type == EhObjType::Timer) {
    uint64_t start_pulse = 0;
    {
      std::lock_guard<std::mutex> olk(obj->mu);
      start_pulse = obj->pulse_gen;
      ++obj->active_waiters;
    }
    auto dec_waiter = [&] {
      std::lock_guard<std::mutex> olk(obj->mu);
      if (obj->active_waiters > 0u) --obj->active_waiters;
    };
    std::unique_lock<std::mutex> lk(g_wait_all_mu);
    while (!EhKernel::instance().is_shutting_down()) {
      uint64_t timer_due = 0;
      bool timer_act = false;
      bool timer_fired = false;
      bool consumed = false;
      {
        std::lock_guard<std::mutex> olk(obj->mu);
        consumed = try_consume_locked(obj, tid, &timer_fired);
        if (!consumed && obj->type == EhObjType::Event) {
          if (obj->manual_reset && obj->pulse_gen != start_pulse) {
            consumed = true;
          } else if (!obj->manual_reset && obj->pulse_wake_credits > 0u) {
            --obj->pulse_wake_credits;
            consumed = true;
          }
        }
        if (!consumed && obj->type == EhObjType::Timer && obj->timer_active) {
          timer_act = true;
          timer_due = obj->timer_due_ns;
        }
      }
      if (consumed) {
        lk.unlock();
        dec_waiter();
        if (timer_fired) eh_poll_timers();
        sleep_trace_note_wait(kSlpTraceWaitOne, trace_t0, trace_req_us, kStatusSuccess, obj.get());
        return kStatusSuccess;
      }
      if (timer_fired) {
        lk.unlock();
        eh_poll_timers();
        lk.lock();
      }
      if (alertable && has_pending_apc(tid)) {
        lk.unlock();
        dec_waiter();
        eh_deliver_user_apcs();
        sleep_trace_note_wait(kSlpTraceWaitOne, trace_t0, trace_req_us, kStatusUserApc, nullptr);
        return kStatusUserApc;
      }
      auto now_tp = std::chrono::steady_clock::now();
      if (deadline != std::chrono::steady_clock::time_point::max() && now_tp >= deadline) {
        lk.unlock();
        dec_waiter();
        sleep_trace_note_wait(kSlpTraceWaitOne, trace_t0, trace_req_us, kStatusTimeout, nullptr);
        return kStatusTimeout;
      }
      auto wake_tp = deadline;
      if (timer_act) {
        auto t_tp = std::chrono::steady_clock::time_point(std::chrono::nanoseconds(timer_due));
        if (t_tp < wake_tp) wake_tp = t_tp;
      }
      if (wake_tp == std::chrono::steady_clock::time_point::max()) {
        g_wait_all_cv.wait_for(lk, std::chrono::milliseconds(5));
      } else {
        auto max_slice = now_tp + std::chrono::milliseconds(50);
        g_wait_all_cv.wait_until(lk, wake_tp < max_slice ? wake_tp : max_slice);
      }
    }
    lk.unlock();
    dec_waiter();
    pthread_exit(nullptr);
  }

  std::unique_lock<std::mutex> lk(obj->mu);
  if (try_consume_locked(obj, tid)) return kStatusSuccess;
  const uint64_t start_pulse = obj->pulse_gen;
  ++obj->active_waiters;

  auto pred = [&] {
    if (EhKernel::instance().is_shutting_down()) return true;
    if (try_consume_locked(obj, tid)) return true;
    if (obj->type == EhObjType::Event) {
      if (obj->manual_reset && obj->pulse_gen != start_pulse) return true;
      if (!obj->manual_reset && obj->pulse_wake_credits > 0u) {
        --obj->pulse_wake_credits;
        return true;
      }
    }
    return false;
  };

  if (!timeout_100ns) {
    obj->cv.wait(lk, pred);
    if (obj->active_waiters > 0u) --obj->active_waiters;
    if (EhKernel::instance().is_shutting_down()) {
      lk.unlock();
      pthread_exit(nullptr);
    }
    lk.unlock();
    sleep_trace_note_wait(kSlpTraceWaitOne, trace_t0, -1, kStatusSuccess, obj.get());
    return kStatusSuccess;
  }

  bool ok = obj->cv.wait_until(lk, deadline, pred);
  if (obj->active_waiters > 0u) --obj->active_waiters;
  if (EhKernel::instance().is_shutting_down()) {
    lk.unlock();
    pthread_exit(nullptr);
  }
  lk.unlock();
  const uint32_t rc = ok ? kStatusSuccess : kStatusTimeout;
  sleep_trace_note_wait(kSlpTraceWaitOne, trace_t0, trace_req_us, rc, ok ? obj.get() : nullptr);
  return rc;
}

}

extern "C" void rexcrt_ConvertThreadToFiber(PPCContext& __restrict ctx, uint8_t* base) {
  auto& tls = eh::current_thread();
  if (eh::g_tls_fiber != nullptr) {
    if (tls.kthread_va) eh::g_st32(base, tls.kthread_va + 0x160, eh::kErrorAlreadyFiber);
    ctx.r3.u64 = 0;
    return;
  }
  uint32_t fva = eh::EhKernel::instance().mem().alloc_virtual(0, 2640u, 0x1000u, 0x04u);
  eh::g_st32(base, fva + 0, ctx.r3.u32);
  auto* f = new eh::EhFiberNode();
  f->guest_fiber_va = fva;
  f->param = ctx.r3.u32;
  f->is_main = true;
  eh::g_tls_fiber = f;
  {
    std::lock_guard<std::mutex> lk(eh::g_fiber_map_mu);
    eh::g_fiber_by_va[fva] = f;
  }
  if (tls.kthread_va) eh::g_st32(base, tls.kthread_va + 0x164, fva);
  ctx.r3.u64 = fva;
}

extern "C" void rexcrt_ConvertFiberToThread(PPCContext& __restrict ctx, uint8_t* base) {
  auto* f = eh::g_tls_fiber;
  if (!f || !f->is_main) {
    ctx.r3.u64 = 0;
    return;
  }
  auto& tls = eh::current_thread();
  if (tls.kthread_va) eh::g_st32(base, tls.kthread_va + 0x164, 0);
  {
    std::lock_guard<std::mutex> lk(eh::g_fiber_map_mu);
    eh::g_fiber_by_va.erase(f->guest_fiber_va);
  }
  eh::EhKernel::instance().mem().free_virtual(f->guest_fiber_va);
  delete f;
  eh::g_tls_fiber = nullptr;
  ctx.r3.u64 = 1;
}

extern "C" void rexcrt_CreateFiber(PPCContext& __restrict ctx, uint8_t* base) {
  const uint32_t stack_sz = ctx.r3.u32 ? ctx.r3.u32 : 0x40000u;
  const uint32_t start_va = ctx.r4.u32;
  const uint32_t param = ctx.r5.u32;
  auto& k = eh::EhKernel::instance();
  uint32_t fva = k.mem().alloc_virtual(0, 2640u, 0x1000u, 0x04u);
  eh::g_st32(base, fva + 0, param);
  uint32_t sb = k.mem().alloc_stack(stack_sz);
  auto* f = new eh::EhFiberNode();
  f->guest_fiber_va = fva;
  f->entry_va = start_va;
  f->param = param;
  f->stack_base = sb;
  f->stack_size = std::max<uint32_t>(stack_sz, 0x10000u);
  f->return_fallback = eh::g_tls_fiber;
  f->saved_ctx.r13.u32 = eh::current_thread().kpcr_va;
  if (pthread_create(&f->thread, nullptr, eh::fiber_pthread_trampoline, f) != 0) {
    delete f;
    ctx.r3.u64 = 0;
    return;
  }
  {
    std::lock_guard<std::mutex> lk(eh::g_fiber_map_mu);
    eh::g_fiber_by_va[fva] = f;
  }
  ctx.r3.u64 = fva;
}

extern "C" void rexcrt_DeleteFiber(PPCContext& __restrict ctx, uint8_t*) {
  const uint32_t fva = ctx.r3.u32;
  eh::EhFiberNode* f = nullptr;
  {
    std::lock_guard<std::mutex> lk(eh::g_fiber_map_mu);
    auto it = eh::g_fiber_by_va.find(fva);
    if (it != eh::g_fiber_by_va.end()) {
      f = it->second;
      eh::g_fiber_by_va.erase(it);
    }
  }
  if (!f) return;
  if (!f->is_main && !f->joined) {
    {
      std::lock_guard<std::mutex> lk(f->mu);
      f->exit_req = true;
    }
    f->cv.notify_one();
    pthread_join(f->thread, nullptr);
    f->joined = true;
  }
  eh::EhKernel::instance().mem().free_virtual(f->guest_fiber_va);
  delete f;
}

extern "C" void rexcrt_SwitchToFiber(PPCContext& __restrict ctx, uint8_t* base) {
  const uint32_t target_va = ctx.r3.u32;
  eh::EhFiberNode* self = eh::g_tls_fiber;
  eh::EhFiberNode* target = nullptr;
  {
    std::lock_guard<std::mutex> lk(eh::g_fiber_map_mu);
    auto it = eh::g_fiber_by_va.find(target_va);
    if (it != eh::g_fiber_by_va.end()) target = it->second;
  }
  if (!self || !target || self == target) return;
  auto& tls = eh::current_thread();
  uint64_t fc = eh::EhKernel::instance().telemetry().fibers_switched.fetch_add(1, std::memory_order_relaxed) + 1;
  if (fc <= 10) {
    std::printf("[eh-fib #%llu] SwitchToFiber tid=0x%08X self=0x%08X -> target=0x%08X (entry=0x%08X) lr=0x%08X\n",
                static_cast<unsigned long long>(fc), tls.thread_id, self->guest_fiber_va,
                target->guest_fiber_va, target->entry_va, static_cast<uint32_t>(ctx.lr));
  }
  target->carrier_tid = tls.thread_id;
  target->carrier_kpcr = tls.kpcr_va;
  target->carrier_kthread = tls.kthread_va;
  target->carrier_handle = tls.handle;
  if (tls.kthread_va) eh::g_st32(base, tls.kthread_va + 0x164, target_va);
  eh::fiber_wake(target);
  eh::fiber_park(self);
  if (!self->is_main && (self->exit_req || eh::EhKernel::instance().is_shutting_down())) {
    throw eh::EhFiberExit{};
  }
  if (self->carrier_kpcr) {
    tls.thread_id = self->carrier_tid;
    tls.kpcr_va = self->carrier_kpcr;
    tls.kthread_va = self->carrier_kthread;
    tls.handle = self->carrier_handle;
    ctx.r13.u32 = self->carrier_kpcr;
  }
  if (tls.kthread_va) eh::g_st32(base, tls.kthread_va + 0x164, self->guest_fiber_va);
}

EH_EXPORT(ExCreateThread) {
  auto& k = eh::EhKernel::instance();
  k.telemetry().syscalls_total.fetch_add(1, std::memory_order_relaxed);
  const uint32_t handle_out = eh::arg_u32(ctx, base, 0);
  uint32_t stack_sz = eh::arg_u32(ctx, base, 1);
  const uint32_t tid_out = eh::arg_u32(ctx, base, 2);
  const uint32_t xapi_startup = eh::arg_u32(ctx, base, 3);
  const uint32_t start_addr = eh::arg_u32(ctx, base, 4);
  const uint32_t start_param = eh::arg_u32(ctx, base, 5);
  const uint32_t flags = eh::arg_u32(ctx, base, 6);

  if (stack_sz == 0) stack_sz = k.xex().default_stack_size;
  stack_sz = std::max<uint32_t>(stack_sz, 0x40000u);

  auto t = std::make_shared<eh::EhThreadObj>();
  t->type = eh::EhObjType::Thread;
  t->manual_reset = true;
  t->tid = eh::g_next_thread_id.fetch_add(4u);
  t->stack_size = stack_sz;
  t->stack_base = k.mem().alloc_stack(stack_sz);
  if (xapi_startup) {
    t->entry_va = xapi_startup;
    t->param = start_addr;
    t->param2 = start_param;
  } else {
    t->entry_va = start_addr;
    t->param = start_param;
    t->param2 = 0;
  }
  t->suspend_count = (flags & 1u) ? 1u : 0u;
  t->suspended = (t->suspend_count > 0u);

  uint32_t h = k.add_object(t);
  if (handle_out) eh::g_st32(base, handle_out, h);
  if (tid_out) eh::g_st32(base, tid_out, t->tid);

  k.telemetry().threads_created.fetch_add(1, std::memory_order_relaxed);
  k.telemetry().threads_active.fetch_add(1, std::memory_order_relaxed);

  auto* holder = new std::shared_ptr<eh::EhThreadObj>(t);
  if (pthread_create(&t->host_thread, nullptr, eh::guest_thread_trampoline, holder) != 0) {
    delete holder;
    k.telemetry().threads_active.fetch_sub(1, std::memory_order_relaxed);
    eh::ret_u32(ctx, eh::kStatusInsufficientResources);
    return;
  }
  pthread_detach(t->host_thread);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(ExTerminateThread) {
  auto& tls = eh::current_thread();
  eh::clear_thread_apcs(tls.thread_id);
  if (tls.handle) {
    auto obj = eh::EhKernel::instance().get_object(tls.handle);
    if (obj) eh::eh_signal_object(obj);
  }
  eh::EhKernel::instance().telemetry().threads_active.fetch_sub(1, std::memory_order_relaxed);
  pthread_exit(nullptr);
}

EH_EXPORT(KeResumeThread) {
  const uint32_t kthread_or_handle = eh::arg_u32(ctx, base, 0);
  auto& k = eh::EhKernel::instance();
  auto obj = k.get_object(kthread_or_handle);
  if (!obj && kthread_or_handle >= 0x10000u) {
    obj = k.get_or_create_guest_sync_object(kthread_or_handle, eh::EhObjType::Thread);
  }
  if (auto t = std::dynamic_pointer_cast<eh::EhThreadObj>(obj)) {
    std::lock_guard<std::mutex> lk(t->start_mu);
    uint32_t prev = t->suspend_count;
    if (t->suspend_count > 0u) --t->suspend_count;
    if (t->suspend_count == 0u) {
      t->suspended = false;
      t->start_cv.notify_all();
    }
    eh::ret_u32(ctx, prev);
    return;
  }
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(NtResumeThread) {
  const uint32_t handle = eh::arg_u32(ctx, base, 0);
  const uint32_t prev_out = eh::arg_u32(ctx, base, 1);
  auto obj = eh::EhKernel::instance().get_object(handle);
  uint32_t prev = 0;
  if (auto t = std::dynamic_pointer_cast<eh::EhThreadObj>(obj)) {
    std::lock_guard<std::mutex> lk(t->start_mu);
    prev = t->suspend_count;
    if (t->suspend_count > 0u) --t->suspend_count;
    if (t->suspend_count == 0u) {
      t->suspended = false;
      t->start_cv.notify_all();
    }
  }
  if (prev_out) eh::g_st32(base, prev_out, prev);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(KeDelayExecutionThread) {
  if (eh::EhKernel::instance().is_shutting_down()) {
    pthread_exit(nullptr);
  }
  const bool alertable = eh::arg_u32(ctx, base, 1) != 0;
  const uint32_t interval_va = eh::arg_u32(ctx, base, 2);
  const uint32_t tid = eh::current_thread().thread_id;

  const bool in_pump = eh::audio_trace_in_pump();
  const uint64_t delay_t0 = in_pump ? eh::audio_trace_now_us() : 0;

  if (alertable && eh::has_pending_apc(tid)) {
    eh::eh_deliver_user_apcs();
    if (in_pump) eh::audio_trace_add_pump_wait(eh::audio_trace_now_us() - delay_t0);
    eh::ret_u32(ctx, eh::kStatusUserApc);
    return;
  }

  const uint64_t trace_t0 = eh::audio_trace_now_us();
  uint64_t wait_us = 100ull;
  if (interval_va) {
    const int64_t interval = static_cast<int64_t>(eh::g_ld64(base, interval_va));
    if (interval < 0) {
      const uint64_t us = static_cast<uint64_t>(-interval) / 10ull;
      wait_us = (us == 0) ? 100ull : us;
    } else if (interval == 0) {
      wait_us = 100ull;
    } else {
      eh::sleep_trace_note_abs(eh::kSlpTraceDelay);
      wait_us = eh::nt_timeout_to_rel_us(interval);
    }
  }

  uint32_t rc = eh::kStatusSuccess;
  if (wait_us > 0) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(wait_us);
    if (alertable) {
      std::unique_lock<std::mutex> lk(eh::g_wait_all_mu);
      while (!eh::EhKernel::instance().is_shutting_down()) {
        if (eh::has_pending_apc(tid)) {
          lk.unlock();
          eh::eh_deliver_user_apcs();
          rc = eh::kStatusUserApc;
          break;
        }
        const auto now_tp = std::chrono::steady_clock::now();
        if (now_tp >= deadline) break;
        const auto slice = now_tp + std::chrono::milliseconds(50);
        eh::g_wait_all_cv.wait_until(lk, deadline < slice ? deadline : slice);
      }
      if (eh::EhKernel::instance().is_shutting_down()) {
        if (lk.owns_lock()) lk.unlock();
        pthread_exit(nullptr);
      }
    } else {
#ifdef __EMSCRIPTEN__
      if (wait_us >= 500ull && wait_us <= 5000ull) {
        while (!eh::EhKernel::instance().is_shutting_down()) {
          const auto now_tp = std::chrono::steady_clock::now();
          if (now_tp >= deadline) break;
          const double rem_ms = std::chrono::duration<double, std::milli>(deadline - now_tp).count();
          const uint32_t seq = eh::g_short_sleep_tick.load(std::memory_order_acquire);
          emscripten_futex_wait(&eh::g_short_sleep_tick, seq, std::max(0.1, rem_ms));
        }
      } else
#endif
      while (!eh::EhKernel::instance().is_shutting_down()) {
        const auto now_tp = std::chrono::steady_clock::now();
        if (now_tp >= deadline) break;
        const auto rem = deadline - now_tp;
        std::this_thread::sleep_for(rem > std::chrono::milliseconds(50) ? std::chrono::milliseconds(50) : rem);
      }
      if (eh::EhKernel::instance().is_shutting_down()) {
        pthread_exit(nullptr);
      }
    }
  }

  eh::sleep_trace_note_wait(eh::kSlpTraceDelay, trace_t0, static_cast<int64_t>(wait_us), rc, nullptr);
  if (in_pump) eh::audio_trace_add_pump_wait(eh::audio_trace_now_us() - delay_t0);
  eh::ret_u32(ctx, rc);
}

EH_EXPORT(NtYieldExecution) {
  if (eh::EhKernel::instance().is_shutting_down()) {
    pthread_exit(nullptr);
  }
  const bool in_pump = eh::audio_trace_in_pump();
  const uint64_t yield_t0 = in_pump ? eh::audio_trace_now_us() : 0;
  std::this_thread::sleep_for(std::chrono::microseconds(100));
  if (in_pump) eh::audio_trace_add_pump_wait(eh::audio_trace_now_us() - yield_t0);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(KeSetAffinityThread) {
  const uint32_t prev = eh::current_thread().affinity_mask;
  eh::current_thread().affinity_mask = eh::arg_u32(ctx, base, 1);
  eh::ret_u32(ctx, prev);
}
EH_EXPORT(KeSetBasePriorityThread) {
  int32_t prev = eh::current_thread().base_priority;
  eh::current_thread().base_priority = static_cast<int32_t>(eh::arg_u32(ctx, base, 1));
  eh::ret_u32(ctx, static_cast<uint32_t>(prev));
}
EH_EXPORT(KeQueryBasePriorityThread) {
  eh::ret_u32(ctx, static_cast<uint32_t>(eh::current_thread().base_priority));
}
EH_EXPORT(KeGetCurrentProcessType) { eh::ret_u32(ctx, eh::current_thread().process_type); }
EH_EXPORT(KeSetCurrentProcessType) {
  eh::current_thread().process_type = eh::arg_u32(ctx, base, 0);
  eh::ret_u32(ctx, 0);
}
EH_EXPORT(KeSetCurrentStackPointers) { eh::ret_u32(ctx, 0); }

EH_EXPORT(KeTlsAlloc) { eh::ret_u32(ctx, eh::EhKernel::instance().tls_alloc()); }
EH_EXPORT(KeTlsFree) {
  const uint32_t slot = eh::arg_u32(ctx, base, 0);
  if (slot < eh::EhThreadLocal::kFastTlsSlots) {
    eh::current_thread().tls_fast[slot] = 0ull;
  }
  eh::ret_u32(ctx, eh::EhKernel::instance().tls_free(slot) ? 1u : 0u);
}
EH_EXPORT(KeTlsGetValue) {
  const uint32_t slot = eh::arg_u32(ctx, base, 0);
  auto& tl = eh::current_thread();
  if (slot < eh::EhThreadLocal::kFastTlsSlots) {
    eh::ret_u64(ctx, tl.tls_fast[slot]);
    return;
  }
  auto it = tl.tls_slots.find(slot);
  eh::ret_u64(ctx, (it != tl.tls_slots.end()) ? it->second : 0ull);
}
EH_EXPORT(KeTlsSetValue) {
  const uint32_t slot = eh::arg_u32(ctx, base, 0);
  const uint64_t val = eh::arg_u64(ctx, base, 1);
  auto& tl = eh::current_thread();
  if (slot < eh::EhThreadLocal::kFastTlsSlots) {
    tl.tls_fast[slot] = val;
  } else {
    tl.tls_slots[slot] = val;
  }
  eh::ret_u32(ctx, 1u);
}

EH_EXPORT(KeEnterCriticalRegion) { eh::ret_u32(ctx, 0); }
EH_EXPORT(KeLeaveCriticalRegion) { eh::ret_u32(ctx, 0); }
EH_EXPORT(KeSaveFloatingPointState) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(KeRestoreFloatingPointState) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(KeLockL2) { eh::ret_u32(ctx, 0); }
EH_EXPORT(KeUnlockL2) { eh::ret_u32(ctx, 0); }
EH_EXPORT(KeQueryPerformanceFrequency) { eh::ret_u64(ctx, 49875000ull); }
EH_EXPORT(KeQuerySystemTime) {
  uint32_t out_va = eh::arg_u32(ctx, base, 0);
  if (out_va) eh::g_st64(base, out_va, rex::chrono::Clock::QueryGuestSystemTime());
  eh::ret_u32(ctx, 0);
}
EH_EXPORT(KeBugCheck) { eh::log::Fatal("KeBugCheck"); }
EH_EXPORT(KeBugCheckEx) { eh::log::Fatal("KeBugCheckEx"); }

EH_EXPORT(NtCreateEvent) {
  auto& k = eh::EhKernel::instance();
  k.telemetry().syscalls_total.fetch_add(1, std::memory_order_relaxed);
  const uint32_t handle_out = eh::arg_u32(ctx, base, 0);
  const uint32_t event_type = eh::arg_u32(ctx, base, 2);
  const uint32_t initial = eh::arg_u32(ctx, base, 3);
  auto obj = std::make_shared<eh::EhObject>();
  obj->type = eh::EhObjType::Event;
  obj->manual_reset = (event_type == 0);
  obj->signaled = (initial != 0);
  uint32_t h = k.add_object(obj);
  if (handle_out) eh::g_st32(base, handle_out, h);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtSetEvent) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t prev_out = eh::arg_u32(ctx, base, 1);
  auto obj = eh::EhKernel::instance().get_object(h);
  if (!obj) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  uint32_t prev = 0;
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    prev = obj->signaled ? 1u : 0u;
    eh::sleep_trace_note_signal(obj.get());
    obj->signaled = true;
    eh::sync_guest_dispatcher_header(obj);
    if (obj->manual_reset) obj->cv.notify_all();
    else obj->cv.notify_one();
  }
  eh::notify_wait_all();
  if (prev_out) eh::g_st32(base, prev_out, prev);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtClearEvent) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  auto obj = eh::EhKernel::instance().get_object(h);
  if (!obj) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  std::lock_guard<std::mutex> lk(obj->mu);
  obj->signaled = false;
  obj->pulse_wake_credits = 0u;
  eh::sync_guest_dispatcher_header(obj);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtPulseEvent) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t prev_out = eh::arg_u32(ctx, base, 1);
  auto obj = eh::EhKernel::instance().get_object(h);
  if (!obj) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  uint32_t prev = 0;
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    prev = obj->signaled ? 1u : 0u;
    eh::sleep_trace_note_signal(obj.get());
    ++obj->pulse_gen;
    if (!obj->manual_reset) {
      obj->pulse_wake_credits = obj->active_waiters > 0u ? 1u : 0u;
    }
    obj->signaled = false;
    eh::sync_guest_dispatcher_header(obj);
    if (obj->manual_reset) obj->cv.notify_all();
    else obj->cv.notify_one();
  }
  eh::notify_wait_all();
  if (prev_out) eh::g_st32(base, prev_out, prev);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(KeSetEvent) {
  const uint32_t obj_va = eh::arg_u32(ctx, base, 0);
  auto obj = eh::EhKernel::instance().get_or_create_guest_sync_object(obj_va, eh::EhObjType::Event);
  uint32_t prev = 0;
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    eh::sync_from_guest_dispatcher_header(obj);
    prev = obj->signaled ? 1u : 0u;
    eh::sleep_trace_note_signal(obj.get());
    obj->signaled = true;
    eh::sync_guest_dispatcher_header(obj);
    if (obj->manual_reset) obj->cv.notify_all();
    else obj->cv.notify_one();
  }
  eh::notify_wait_all();
  eh::ret_u32(ctx, prev);
}

EH_EXPORT(KeResetEvent) {
  const uint32_t obj_va = eh::arg_u32(ctx, base, 0);
  auto obj = eh::EhKernel::instance().get_or_create_guest_sync_object(obj_va, eh::EhObjType::Event);
  uint32_t prev = 0;
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    eh::sync_from_guest_dispatcher_header(obj);
    prev = obj->signaled ? 1u : 0u;
    obj->signaled = false;
    eh::sync_guest_dispatcher_header(obj);
  }
  eh::ret_u32(ctx, prev);
}

EH_EXPORT(NtCreateMutant) {
  auto& k = eh::EhKernel::instance();
  const uint32_t handle_out = eh::arg_u32(ctx, base, 0);
  const uint32_t initial_owner = eh::arg_u32(ctx, base, 2);
  auto obj = std::make_shared<eh::EhObject>();
  obj->type = eh::EhObjType::Mutant;
  if (initial_owner) {
    obj->owner_thread_id = eh::current_thread().thread_id;
    obj->mutant_recursion = 1;
    obj->signaled = false;
  } else {
    obj->signaled = true;
  }
  uint32_t h = k.add_object(obj);
  if (handle_out) eh::g_st32(base, handle_out, h);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(KeInitializeMutant) {
  const uint32_t obj_va = eh::arg_u32(ctx, base, 0);
  const uint32_t initial_owner = eh::arg_u32(ctx, base, 1);
  auto obj = eh::EhKernel::instance().get_or_create_guest_sync_object(obj_va, eh::EhObjType::Mutant);
  std::lock_guard<std::mutex> lk(obj->mu);
  obj->type = eh::EhObjType::Mutant;
  if (initial_owner) {
    obj->owner_thread_id = eh::current_thread().thread_id;
    obj->mutant_recursion = 1;
    obj->signaled = false;
  } else {
    obj->owner_thread_id = 0;
    obj->mutant_recursion = 0;
    obj->signaled = true;
  }
  eh::sync_guest_dispatcher_header(obj);
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(NtReleaseMutant) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t prev_out = eh::arg_u32(ctx, base, 1);
  auto obj = eh::EhKernel::instance().get_object(h);
  if (!obj) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  int32_t prev = 0;
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    prev = -obj->mutant_recursion;
    if (obj->mutant_recursion > 0) --obj->mutant_recursion;
    if (obj->mutant_recursion == 0) {
      obj->owner_thread_id = 0;
      eh::sleep_trace_note_signal(obj.get());
      obj->signaled = true;
      eh::sync_guest_dispatcher_header(obj);
      obj->cv.notify_one();
    } else {
      eh::sync_guest_dispatcher_header(obj);
    }
  }
  eh::notify_wait_all();
  if (prev_out) eh::g_st32(base, prev_out, static_cast<uint32_t>(prev));
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(KeReleaseMutant) {
  const uint32_t obj_va = eh::arg_u32(ctx, base, 0);
  auto obj = eh::EhKernel::instance().get_or_create_guest_sync_object(obj_va, eh::EhObjType::Mutant);
  int32_t prev = 0;
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    prev = -obj->mutant_recursion;
    if (obj->mutant_recursion > 0) --obj->mutant_recursion;
    if (obj->mutant_recursion == 0) {
      obj->owner_thread_id = 0;
      eh::sleep_trace_note_signal(obj.get());
      obj->signaled = true;
      eh::sync_guest_dispatcher_header(obj);
      obj->cv.notify_one();
    }
  }
  eh::notify_wait_all();
  eh::ret_u32(ctx, static_cast<uint32_t>(prev));
}

EH_EXPORT(NtCreateSemaphore) {
  auto& k = eh::EhKernel::instance();
  const uint32_t handle_out = eh::arg_u32(ctx, base, 0);
  const int32_t initial = static_cast<int32_t>(eh::arg_u32(ctx, base, 2));
  const int32_t max_cnt = static_cast<int32_t>(eh::arg_u32(ctx, base, 3));
  auto obj = std::make_shared<eh::EhObject>();
  obj->type = eh::EhObjType::Semaphore;
  obj->sem_count = initial;
  obj->sem_max = std::max<int32_t>(max_cnt, 1);
  uint32_t h = k.add_object(obj);
  if (handle_out) eh::g_st32(base, handle_out, h);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtReleaseSemaphore) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const int32_t rel = static_cast<int32_t>(eh::arg_u32(ctx, base, 1));
  const uint32_t prev_out = eh::arg_u32(ctx, base, 2);
  auto obj = eh::EhKernel::instance().get_object(h);
  if (!obj) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  int32_t prev = 0;
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    eh::sync_from_guest_dispatcher_header(obj);
    prev = obj->sem_count;
    eh::sleep_trace_note_signal(obj.get());
    obj->sem_count = std::min(obj->sem_max, obj->sem_count + rel);
    eh::sync_guest_dispatcher_header(obj);
    obj->cv.notify_all();
  }
  eh::notify_wait_all();
  if (prev_out) eh::g_st32(base, prev_out, static_cast<uint32_t>(prev));
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtCreateTimer) {
  auto& k = eh::EhKernel::instance();
  const uint32_t handle_out = eh::arg_u32(ctx, base, 0);
  const uint32_t timer_type = eh::arg_u32(ctx, base, 2);
  auto obj = std::make_shared<eh::EhObject>();
  obj->type = eh::EhObjType::Timer;
  obj->manual_reset = (timer_type == 0);
  uint32_t h = k.add_object(obj);
  if (handle_out) eh::g_st32(base, handle_out, h);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtSetTimerEx) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t due_va = eh::arg_u32(ctx, base, 1);
  const uint32_t apc_routine = eh::arg_u32(ctx, base, 2);
  const uint32_t apc_arg = eh::arg_u32(ctx, base, 4);
  const uint32_t period_ms = eh::arg_u32(ctx, base, 6);
  auto obj = eh::EhKernel::instance().get_object(h);
  if (!obj) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  const int64_t due_raw = due_va ? static_cast<int64_t>(eh::g_ld64(base, due_va)) : 0;
  const uint64_t rel_ns = eh::nt_timeout_to_rel_ns(due_raw);
  const uint32_t tid = eh::current_thread().thread_id;
  if (rel_ns == 0) {
    if (period_ms > 0) {
      eh::arm_active_timer(obj, eh::steady_now_ns() + static_cast<uint64_t>(period_ms) * 1000000ull,
                           period_ms, false, tid, apc_routine, apc_arg, 0);
    } else {
      {
        std::lock_guard<std::mutex> lk(obj->mu);
        obj->timer_active = false;
        obj->timer_period_ms = 0;
      }
      eh::unregister_active_timer(obj.get());
    }
    eh::eh_signal_object(obj);
    if (apc_routine != 0 && tid != 0) {
      const uint64_t now_sys = rex::chrono::Clock::QueryGuestSystemTime();
      eh::eh_enqueue_user_apc(tid, apc_routine, apc_arg, static_cast<uint32_t>(now_sys & 0xFFFFFFFFull),
                              static_cast<uint32_t>(now_sys >> 32));
    }
  } else {
    eh::arm_active_timer(obj, eh::steady_now_ns() + rel_ns, period_ms, true, tid, apc_routine,
                         apc_arg, 0);
  }
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtCancelTimer) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t prev_out = eh::arg_u32(ctx, base, 1);
  auto obj = eh::EhKernel::instance().get_object(h);
  if (!obj) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  const uint32_t prev = eh::cancel_active_timer(obj, true );
  if (prev_out) eh::g_st32(base, prev_out, prev);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtWaitForSingleObjectEx) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const bool alertable = eh::arg_u32(ctx, base, 2) != 0;
  const uint32_t timeout_va = eh::arg_u32(ctx, base, 3);
  auto obj = eh::EhKernel::instance().get_object(h);
  int64_t timeout = 0;
  if (timeout_va) timeout = static_cast<int64_t>(eh::g_ld64(base, timeout_va));
  eh::ret_u32(ctx, eh::eh_wait_single_object_ex(obj, timeout_va ? &timeout : nullptr, alertable));
}

EH_EXPORT(KeWaitForSingleObject) {
  const uint32_t obj_va = eh::arg_u32(ctx, base, 0);
  const bool alertable = eh::arg_u32(ctx, base, 3) != 0;
  const uint32_t timeout_va = eh::arg_u32(ctx, base, 4);
  auto obj = eh::EhKernel::instance().get_or_create_guest_sync_object(obj_va, eh::EhObjType::Event);
  int64_t timeout = 0;
  if (timeout_va) timeout = static_cast<int64_t>(eh::g_ld64(base, timeout_va));
  eh::ret_u32(ctx, eh::eh_wait_single_object_ex(obj, timeout_va ? &timeout : nullptr, alertable));
}

namespace {
uint32_t wait_multiple_body(const std::vector<std::shared_ptr<eh::EhObject>>& objs, bool wait_all,
                            bool alertable, int64_t* timeout_100ns);
uint32_t wait_multiple_impl(const std::vector<std::shared_ptr<eh::EhObject>>& objs, bool wait_all,
                            bool alertable, int64_t* timeout_100ns) {
  if (!eh::audio_trace_in_pump()) return wait_multiple_body(objs, wait_all, alertable, timeout_100ns);
  const uint64_t t0 = eh::audio_trace_now_us();
  const uint32_t rc = wait_multiple_body(objs, wait_all, alertable, timeout_100ns);
  eh::audio_trace_add_pump_wait(eh::audio_trace_now_us() - t0);
  return rc;
}
uint32_t wait_multiple_body(const std::vector<std::shared_ptr<eh::EhObject>>& objs, bool wait_all,
                            bool alertable, int64_t* timeout_100ns) {
  const uint32_t tid = eh::current_thread().thread_id;
  auto check_once = [&](uint64_t* out_next_timer_ns, bool* out_timer_fired) -> int {
    if (!wait_all) {
      for (size_t i = 0; i < objs.size(); ++i) {
        if (!objs[i]) continue;
        std::lock_guard<std::mutex> lk(objs[i]->mu);
        if (eh::try_consume_locked(objs[i], tid, out_timer_fired)) return static_cast<int>(i);
        if (out_next_timer_ns && objs[i]->type == eh::EhObjType::Timer && objs[i]->timer_active) {
          if (objs[i]->timer_due_ns < *out_next_timer_ns) *out_next_timer_ns = objs[i]->timer_due_ns;
        }
      }
      return -1;
    }
    std::vector<eh::EhObject*> uniq;
    uniq.reserve(objs.size());
    for (const auto& o : objs) {
      if (!o) return -1;
      uniq.push_back(o.get());
    }
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(uniq.size());
    for (auto* p : uniq) locks.emplace_back(p->mu);

    for (const auto& o : objs) {
      if (!eh::is_object_ready_locked(o, tid, out_timer_fired)) {
        if (out_next_timer_ns && o->type == eh::EhObjType::Timer && o->timer_active) {
          if (o->timer_due_ns < *out_next_timer_ns) *out_next_timer_ns = o->timer_due_ns;
        }
        return -1;
      }
    }
    if (uniq.size() != objs.size()) {
      for (auto* p : uniq) {
        if (p->type == eh::EhObjType::Semaphore) {
          int32_t need = 0;
          for (const auto& o : objs) if (o.get() == p) ++need;
          if (p->sem_count < need) return -1;
        }
      }
    }
    for (const auto& o : objs) {
      eh::try_consume_locked(o, tid, out_timer_fired);
    }
    return 0;
  };

  bool fired_fast = false;
  int idx = check_once(nullptr, &fired_fast);
  if (fired_fast) eh::eh_poll_timers();
  if (idx >= 0) return static_cast<uint32_t>(idx);
  if (alertable && eh::has_pending_apc(tid)) {
    eh::eh_deliver_user_apcs();
    return eh::kStatusUserApc;
  }
  if (timeout_100ns && *timeout_100ns == 0) return eh::kStatusTimeout;

  auto deadline = std::chrono::steady_clock::time_point::max();
  int64_t trace_req_us = -1;
  if (timeout_100ns) {
    const int64_t t = *timeout_100ns;
    if (t > 0) eh::sleep_trace_note_abs(eh::kSlpTraceWaitMany);
    const uint64_t us = eh::nt_timeout_to_rel_us(t);
    trace_req_us = static_cast<int64_t>(us);
    if (us == 0) {
      bool fired_zero = false;
      idx = check_once(nullptr, &fired_zero);
      if (fired_zero) eh::eh_poll_timers();
      return (idx >= 0) ? static_cast<uint32_t>(idx) : eh::kStatusTimeout;
    }
    deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
  }
  const uint64_t trace_t0 = eh::audio_trace_now_us();

  std::unique_lock<std::mutex> lk(eh::g_wait_all_mu);
  while (!eh::EhKernel::instance().is_shutting_down()) {
    uint64_t next_timer_ns = ~0ull;
    bool fired_loop = false;
    idx = check_once(&next_timer_ns, &fired_loop);
    if (idx >= 0) {
      lk.unlock();
      if (fired_loop) eh::eh_poll_timers();
      eh::sleep_trace_note_wait(eh::kSlpTraceWaitMany, trace_t0, trace_req_us, static_cast<uint32_t>(idx),
                                wait_all ? nullptr : objs[static_cast<size_t>(idx)].get());
      return static_cast<uint32_t>(idx);
    }
    if (fired_loop) {
      lk.unlock();
      eh::eh_poll_timers();
      lk.lock();
    }
    if (alertable && eh::has_pending_apc(tid)) {
      lk.unlock();
      eh::eh_deliver_user_apcs();
      eh::sleep_trace_note_wait(eh::kSlpTraceWaitMany, trace_t0, trace_req_us, eh::kStatusUserApc, nullptr);
      return eh::kStatusUserApc;
    }
    const auto now_tp = std::chrono::steady_clock::now();
    if (deadline != std::chrono::steady_clock::time_point::max() && now_tp >= deadline) {
      lk.unlock();
      eh::sleep_trace_note_wait(eh::kSlpTraceWaitMany, trace_t0, trace_req_us, eh::kStatusTimeout, nullptr);
      return eh::kStatusTimeout;
    }
    auto wake_tp = deadline;
    if (next_timer_ns != ~0ull) {
      auto t_tp = std::chrono::steady_clock::time_point(std::chrono::nanoseconds(next_timer_ns));
      if (t_tp < wake_tp) wake_tp = t_tp;
    }
    if (wake_tp == std::chrono::steady_clock::time_point::max()) {
      eh::g_wait_all_cv.wait_for(lk, std::chrono::milliseconds(5));
    } else {
      const auto slice = now_tp + std::chrono::milliseconds(50);
      eh::g_wait_all_cv.wait_until(lk, wake_tp < slice ? wake_tp : slice);
    }
  }
  if (eh::EhKernel::instance().is_shutting_down()) {
    lk.unlock();
    pthread_exit(nullptr);
  }
  return eh::kStatusTimeout;
}
}

EH_EXPORT(NtWaitForMultipleObjectsEx) {
  const uint32_t count = eh::arg_u32(ctx, base, 0);
  const uint32_t handles_va = eh::arg_u32(ctx, base, 1);
  const uint32_t wait_type = eh::arg_u32(ctx, base, 2);
  const bool alertable = eh::arg_u32(ctx, base, 4) != 0;
  const uint32_t timeout_va = eh::arg_u32(ctx, base, 5);
  std::vector<std::shared_ptr<eh::EhObject>> objs;
  objs.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    objs.push_back(eh::EhKernel::instance().get_object(eh::g_ld32(base, handles_va + i * 4u)));
  }
  int64_t timeout = timeout_va ? static_cast<int64_t>(eh::g_ld64(base, timeout_va)) : 0;
  eh::ret_u32(ctx, wait_multiple_impl(objs, wait_type == 0, alertable, timeout_va ? &timeout : nullptr));
}

EH_EXPORT(KeWaitForMultipleObjects) {
  const uint32_t count = eh::arg_u32(ctx, base, 0);
  const uint32_t ptrs_va = eh::arg_u32(ctx, base, 1);
  const uint32_t wait_type = eh::arg_u32(ctx, base, 2);
  const bool alertable = eh::arg_u32(ctx, base, 5) != 0;
  const uint32_t timeout_va = eh::arg_u32(ctx, base, 6);
  std::vector<std::shared_ptr<eh::EhObject>> objs;
  objs.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t p = eh::g_ld32(base, ptrs_va + i * 4u);
    objs.push_back(eh::EhKernel::instance().get_or_create_guest_sync_object(p, eh::EhObjType::Event));
  }
  int64_t timeout = timeout_va ? static_cast<int64_t>(eh::g_ld64(base, timeout_va)) : 0;
  uint32_t res = wait_multiple_impl(objs, wait_type == 0, alertable, timeout_va ? &timeout : nullptr);
  eh::ret_u32(ctx, res);
}

EH_EXPORT(NtSignalAndWaitForSingleObjectEx) {
  const uint32_t sig_h = eh::arg_u32(ctx, base, 0);
  const uint32_t wait_h = eh::arg_u32(ctx, base, 1);
  const bool alertable = eh::arg_u32(ctx, base, 2) != 0;
  const uint32_t timeout_va = eh::arg_u32(ctx, base, 4);
  auto& k = eh::EhKernel::instance();
  auto sig_obj = k.get_object(sig_h);
  auto wait_obj = k.get_object(wait_h);
  if (!sig_obj || !wait_obj) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  eh::eh_signal_object(sig_obj);
  int64_t timeout = timeout_va ? static_cast<int64_t>(eh::g_ld64(base, timeout_va)) : 0;
  eh::ret_u32(ctx, eh::eh_wait_single_object_ex(wait_obj, timeout_va ? &timeout : nullptr, alertable));
}

namespace {
std::mutex g_spin_mu;
std::unordered_map<uint32_t, std::unique_ptr<std::mutex>> g_spinlocks;
std::mutex& get_spin(uint32_t va) {
  std::lock_guard<std::mutex> lk(g_spin_mu);
  auto& m = g_spinlocks[va];
  if (!m) m = std::make_unique<std::mutex>();
  return *m;
}
}

EH_EXPORT(KfAcquireSpinLock) {
  uint32_t va = eh::arg_u32(ctx, base, 0);
  if (va) get_spin(va).lock();
  eh::ret_u32(ctx, 0);
}
EH_EXPORT(KfReleaseSpinLock) {
  uint32_t va = eh::arg_u32(ctx, base, 0);
  if (va) get_spin(va).unlock();
  eh::ret_u32(ctx, 0);
}
EH_EXPORT(KeAcquireSpinLockAtRaisedIrql) {
  uint32_t va = eh::arg_u32(ctx, base, 0);
  if (va) get_spin(va).lock();
  eh::ret_u32(ctx, 0);
}
EH_EXPORT(KeReleaseSpinLockFromRaisedIrql) {
  uint32_t va = eh::arg_u32(ctx, base, 0);
  if (va) get_spin(va).unlock();
  eh::ret_u32(ctx, 0);
}

namespace {
inline uint64_t* slist_header(uint8_t* base, uint32_t hdr_va) noexcept {
  return reinterpret_cast<uint64_t*>(eh::guest_ptr(base, hdr_va & ~7u));
}
std::atomic<uint64_t> g_slist_pops{0}, g_slist_races{0};
}

namespace eh {
uint64_t slist_pops() noexcept { return g_slist_pops.load(std::memory_order_relaxed); }
uint64_t slist_races() noexcept { return g_slist_races.load(std::memory_order_relaxed); }
}

EH_EXPORT(InterlockedFlushSList) {
  uint64_t* hdr = slist_header(base, eh::arg_u32(ctx, base, 0));
  uint64_t raw = __atomic_load_n(hdr, __ATOMIC_ACQUIRE);
  for (;;) {
    const uint64_t old = __builtin_bswap64(raw);
    if ((old >> 32) == 0) {
      eh::ret_u32(ctx, 0);
      return;
    }
    if (__atomic_compare_exchange_n(hdr, &raw, __builtin_bswap64(old & 0xFFFFull), false,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      eh::ret_u32(ctx, static_cast<uint32_t>(old >> 32));
      return;
    }
    g_slist_races.fetch_add(1, std::memory_order_relaxed);
  }
}

EH_EXPORT(InterlockedPopEntrySList) {
  uint64_t* hdr = slist_header(base, eh::arg_u32(ctx, base, 0));
  uint64_t raw = __atomic_load_n(hdr, __ATOMIC_ACQUIRE);
  for (;;) {
    const uint64_t old = __builtin_bswap64(raw);
    const uint32_t head = static_cast<uint32_t>(old >> 32);
    if (head == 0) {
      eh::ret_u32(ctx, 0);
      return;
    }
    const uint32_t depth = static_cast<uint32_t>(old >> 16) & 0xFFFFu;
    const uint64_t next = (static_cast<uint64_t>(eh::g_ld32(base, head)) << 32) |
                          (static_cast<uint64_t>(depth ? depth - 1u : 0u) << 16) | (old & 0xFFFFull);
    if (__atomic_compare_exchange_n(hdr, &raw, __builtin_bswap64(next), false, __ATOMIC_ACQ_REL,
                                    __ATOMIC_ACQUIRE)) {
      g_slist_pops.fetch_add(1, std::memory_order_relaxed);
      eh::ret_u32(ctx, head);
      return;
    }
    g_slist_races.fetch_add(1, std::memory_order_relaxed);
  }
}

EH_EXPORT(KeInitializeDpc) {
  const uint32_t dpc_va = eh::arg_u32(ctx, base, 0);
  if (dpc_va) {
    std::memset(eh::guest_ptr(base, dpc_va), 0, 32);
    eh::g_st32(base, dpc_va + 12, eh::arg_u32(ctx, base, 1));
    eh::g_st32(base, dpc_va + 16, eh::arg_u32(ctx, base, 2));
  }
  eh::ret_u32(ctx, 0);
}
EH_EXPORT(KeInsertQueueDpc) {
  const uint32_t dpc_va = eh::arg_u32(ctx, base, 0);
  const uint32_t arg1 = eh::arg_u32(ctx, base, 1);
  const uint32_t arg2 = eh::arg_u32(ctx, base, 2);
  if (dpc_va) {
    eh::g_st32(base, dpc_va + 20, arg1);
    eh::g_st32(base, dpc_va + 24, arg2);
    const uint32_t routine = eh::g_ld32(base, dpc_va + 12);
    const uint32_t deferred_ctx = eh::g_ld32(base, dpc_va + 16);
    static std::atomic<uint32_t> dpc_cnt{0};
    uint32_t n = dpc_cnt.fetch_add(1, std::memory_order_relaxed);
    if (n < 8) {
      std::printf("[eh-dpc #%u] dpc=0x%08X fn=0x%08X ctx=0x%08X a1=0x%08X a2=0x%08X lr=0x%08X\n",
                  n, dpc_va, routine, deferred_ctx, arg1, arg2, static_cast<uint32_t>(ctx.lr));
      std::fflush(stdout);
    }
    if (auto* fn = eh::EhKernel::instance().lookup_guest_func(routine)) {
      PPCContext dpc_ctx{};
      dpc_ctx.r1.u64 = (ctx.r1.u32 - 0x100u) & ~0xFu;
      dpc_ctx.r13.u64 = ctx.r13.u64;
      dpc_ctx.r3.u64 = dpc_va;
      dpc_ctx.r4.u64 = deferred_ctx;
      dpc_ctx.r5.u64 = arg1;
      dpc_ctx.r6.u64 = arg2;
      fn(dpc_ctx, base);
    }
  }
  eh::ret_u32(ctx, 1);
}
EH_EXPORT(KiApcNormalRoutineNop) { eh::ret_u32(ctx, 0); }

namespace eh {
void on_file_handle_close(uint32_t handle);
}

EH_EXPORT(NtClose) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  eh::on_file_handle_close(h);
  bool ok = eh::EhKernel::instance().close_handle(h);
  eh::ret_u32(ctx, ok ? eh::kStatusSuccess : eh::kStatusInvalidHandle);
}

EH_EXPORT(NtDuplicateObject) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t out_va = eh::arg_u32(ctx, base, 1);
  uint32_t real_h = h;
  if (h == 0xFFFFFFFEu) {
    real_h = eh::current_thread().handle;
  }
  auto obj = eh::EhKernel::instance().get_object(real_h);
  if (!obj) {
    if (h == 0xFFFFFFFEu || h == 0xFFFFFFFFu) {
      auto synth = std::make_shared<eh::EhObject>();
      synth->type = eh::EhObjType::Thread;
      synth->manual_reset = true;
      uint32_t nh = eh::EhKernel::instance().add_object(synth);
      if (h == 0xFFFFFFFEu) eh::current_thread().handle = nh;
      if (out_va) eh::g_st32(base, out_va, nh);
      eh::ret_u32(ctx, eh::kStatusSuccess);
      return;
    }
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  uint32_t nh = eh::EhKernel::instance().add_object(obj);
  if (out_va) eh::g_st32(base, out_va, nh);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(ObCreateObject) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(ObReferenceObject) { eh::ret_u32(ctx, 0); }
EH_EXPORT(ObDereferenceObject) { eh::ret_u32(ctx, 0); }
EH_EXPORT(ObIsTitleObject) { eh::ret_u32(ctx, 1); }
EH_EXPORT(ObOpenObjectByPointer) {
  const uint32_t obj_va = eh::arg_u32(ctx, base, 0);
  const uint32_t out_va = eh::arg_u32(ctx, base, 1);
  auto obj = eh::EhKernel::instance().get_or_create_guest_sync_object(obj_va, eh::EhObjType::Event);
  uint32_t h = eh::EhKernel::instance().add_object(obj);
  if (out_va) eh::g_st32(base, out_va, h);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}
EH_EXPORT(ObReferenceObjectByHandle) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t out_va = eh::arg_u32(ctx, base, 2);
  if (h == 0xFFFFFFFEu) {
    if (out_va) eh::g_st32(base, out_va, eh::current_thread().kthread_va);
    eh::ret_u32(ctx, eh::kStatusSuccess);
    return;
  }
  auto obj = eh::EhKernel::instance().get_object(h);
  if (!obj) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  uint32_t out_ptr = 0;
  if (auto t = std::dynamic_pointer_cast<eh::EhThreadObj>(obj)) {
    if (t->kthread_va) {
      t->guest_obj_ptr = t->kthread_va;
      out_ptr = eh::EhKernel::instance().ensure_guest_kobject(t);
    }
  }
  if (out_ptr == 0) {
    out_ptr = eh::EhKernel::instance().ensure_guest_kobject(obj);
  }
  if (out_va) eh::g_st32(base, out_va, out_ptr);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}
EH_EXPORT(ObCreateSymbolicLink) {
  std::string link = eh::g_read_ansi_string(base, eh::arg_u32(ctx, base, 0));
  std::string target = eh::g_read_ansi_string(base, eh::arg_u32(ctx, base, 1));
  eh::EhKernel::instance().set_symlink(link, target);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}
EH_EXPORT(ObDeleteSymbolicLink) { eh::ret_u32(ctx, eh::kStatusSuccess); }

EH_EXPORT(XexCheckExecutablePrivilege) { eh::ret_u32(ctx, 1); }

EH_EXPORT(XexGetModuleHandle) {
  const uint32_t name_va = eh::arg_u32(ctx, base, 0);
  const uint32_t out_va = eh::arg_u32(ctx, base, 1);
  auto& k = eh::EhKernel::instance();
  uint32_t h = k.xex_module_handle_addr.load();
  if (name_va) {
    std::string name = eh::g_read_cstr(base, name_va);
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower.find("xam") != std::string::npos) {
      h = eh::EhKernel::kXamModuleHandle;
    } else if (lower.find("xboxkrnl") != std::string::npos) {
      h = eh::EhKernel::kXboxKrnlModuleHandle;
    } else if (auto* um = k.find_user_module_by_name(name)) {
      h = um->handle_va;
    } else if (lower.find("default.xex") == std::string::npos && !lower.empty()) {
      if (out_va) eh::g_st32(base, out_va, 0);
      eh::ret_u32(ctx, eh::kStatusObjectNameNotFound);
      return;
    }
  }
  if (out_va) eh::g_st32(base, out_va, h);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(XexGetModuleSection) {
  const uint32_t hmod = eh::arg_u32(ctx, base, 0);
  const uint32_t name_va = eh::arg_u32(ctx, base, 1);
  const uint32_t data_out = eh::arg_u32(ctx, base, 2);
  const uint32_t size_out = eh::arg_u32(ctx, base, 3);
  std::string sec_name = eh::g_read_cstr(base, name_va);
  auto& k = eh::EhKernel::instance();
  const auto* um = k.find_user_module_by_handle(hmod);
  const auto& secs = um ? um->xex.pe_sections : k.xex().pe_sections;
  for (const auto& sec : secs) {
    if (sec_name == sec.name) {
      if (data_out) eh::g_st32(base, data_out, sec.guest_addr);
      if (size_out) eh::g_st32(base, size_out, sec.virtual_size);
      eh::ret_u32(ctx, eh::kStatusSuccess);
      return;
    }
  }
  std::printf("[eh-xex] XexGetModuleSection miss: h=0x%08X '%s'\n", hmod, sec_name.c_str());
  eh::ret_u32(ctx, eh::kStatusObjectNameNotFound);
}

EH_EXPORT(XexGetProcedureAddress) {
  const uint32_t hmod = eh::arg_u32(ctx, base, 0);
  const uint32_t ord_or_name = eh::arg_u32(ctx, base, 1);
  const uint32_t out_va = eh::arg_u32(ctx, base, 2);
  auto& k = eh::EhKernel::instance();

  const bool is_name = (ord_or_name & 0xFFFF0000u) != 0;
  std::string pname = is_name ? eh::g_read_cstr(base, ord_or_name) : "";

  const eh::EhLoadedXex* target_xex = nullptr;
  if (hmod == 0 || hmod == k.xex_module_handle_addr.load()) {
    target_xex = &k.xex();
  } else if (auto* um = k.find_user_module_by_handle(hmod)) {
    target_xex = &um->xex;
  }

  if (target_xex) {
    uint32_t addr = 0;
    if (is_name) {
      auto it = target_xex->exports_by_name.find(pname);
      if (it != target_xex->exports_by_name.end()) addr = it->second;
    } else {
      auto it = target_xex->exports_by_ordinal.find(ord_or_name);
      if (it != target_xex->exports_by_ordinal.end()) addr = it->second;
    }
    if (addr != 0) {
      if (out_va) eh::g_st32(base, out_va, addr);
      eh::ret_u32(ctx, eh::kStatusSuccess);
      return;
    }
  }

  k.note_stubbed_syscall("XexGetProcedureAddress");
  std::printf("[eh-xex] XexGetProcedureAddress miss h=0x%08X ord=%u name='%s' lr=0x%08X\n",
              hmod, is_name ? 0u : ord_or_name, pname.c_str(), static_cast<uint32_t>(ctx.lr));
  if (out_va) eh::g_st32(base, out_va, 0);
  eh::ret_u32(ctx, 0xC0000263u );
}

EH_EXPORT(XexLoadImage) {
  std::string name = eh::g_read_cstr(base, eh::arg_u32(ctx, base, 0));
  const uint32_t out_va = eh::arg_u32(ctx, base, 3);
  std::string lower = name;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (lower.find("xam.xex") != std::string::npos || lower == "xam") {
    if (out_va) eh::g_st32(base, out_va, eh::EhKernel::kXamModuleHandle);
    eh::ret_u32(ctx, eh::kStatusSuccess);
    return;
  }
  if (lower.find("xboxkrnl") != std::string::npos) {
    if (out_va) eh::g_st32(base, out_va, eh::EhKernel::kXboxKrnlModuleHandle);
    eh::ret_u32(ctx, eh::kStatusSuccess);
    return;
  }
  uint32_t hmod = 0;
  uint32_t st = eh::EhKernel::instance().load_user_module(name, &hmod);
  if (st == eh::kStatusSuccess) {
    if (out_va) eh::g_st32(base, out_va, hmod);
    eh::ret_u32(ctx, eh::kStatusSuccess);
    return;
  }
  std::printf("[eh-xex] XexLoadImage miss '%s' lr=0x%08X\n", name.c_str(),
              static_cast<uint32_t>(ctx.lr));
  eh::EhKernel::instance().note_stubbed_syscall("XexLoadImage");
  if (out_va) eh::g_st32(base, out_va, 0);
  eh::ret_u32(ctx, eh::kStatusNoSuchFile);
}

EH_EXPORT(XexLoadImageHeaders) {
  eh::EhKernel::instance().note_stubbed_syscall("XexLoadImageHeaders");
  eh::ret_u32(ctx, eh::kStatusNoSuchFile);
}

EH_EXPORT(XexUnloadImage) { eh::ret_u32(ctx, eh::kStatusSuccess); }

EH_EXPORT(KeInitializeSemaphore) {
  const uint32_t ptr = eh::arg_u32(ctx, base, 0);
  const int32_t count = static_cast<int32_t>(eh::arg_u32(ctx, base, 1));
  const int32_t limit = static_cast<int32_t>(eh::arg_u32(ctx, base, 2));
  auto obj = eh::EhKernel::instance().get_or_create_guest_sync_object(ptr, eh::EhObjType::Semaphore);
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    obj->type = eh::EhObjType::Semaphore;
    obj->sem_count = count;
    obj->sem_max = std::max(limit, 1);
    eh::g_st8(base, ptr + 0, 5u);
    eh::sync_guest_dispatcher_header(obj);
  }
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(KeReleaseSemaphore) {
  const uint32_t ptr = eh::arg_u32(ctx, base, 0);
  const int32_t adj = static_cast<int32_t>(eh::arg_u32(ctx, base, 2));
  auto obj = eh::EhKernel::instance().get_or_create_guest_sync_object(ptr, eh::EhObjType::Semaphore);
  int32_t prev = 0;
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    eh::sync_from_guest_dispatcher_header(obj);
    prev = obj->sem_count;
    obj->sem_count = std::min(obj->sem_max, obj->sem_count + std::max(adj, 1));
    eh::sync_guest_dispatcher_header(obj);
  }
  obj->cv.notify_all();
  eh::notify_wait_all();
  eh::ret_u32(ctx, static_cast<uint32_t>(prev));
}

EH_EXPORT(KeInitializeTimerEx) {
  const uint32_t ptr = eh::arg_u32(ctx, base, 0);
  const uint32_t type = eh::arg_u32(ctx, base, 1);
  auto obj = eh::EhKernel::instance().get_or_create_guest_sync_object(ptr, eh::EhObjType::Timer);
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    obj->type = eh::EhObjType::Timer;
    obj->manual_reset = (type == 0);
    obj->signaled = false;
    eh::g_st8(base, ptr + 0, (type == 0) ? 8u : 9u);
    eh::sync_guest_dispatcher_header(obj);
  }
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(KeSetTimer) {
  const uint32_t ptr = eh::arg_u32(ctx, base, 0);
  const int64_t due_raw = static_cast<int64_t>(eh::arg_u64(ctx, base, 1));
  const uint32_t dpc_va = eh::arg_u32(ctx, base, 2);
  auto obj = eh::EhKernel::instance().get_or_create_guest_sync_object(ptr, eh::EhObjType::Timer);
  const uint64_t rel_ns = eh::nt_timeout_to_rel_ns(due_raw);
  uint32_t was_active = 0;
  if (rel_ns == 0) {
    was_active = eh::cancel_active_timer(obj, false);
    eh::eh_signal_object(obj);
    if (dpc_va != 0) {
      const uint64_t now_sys = rex::chrono::Clock::QueryGuestSystemTime();
      eh::dispatch_guest_dpc(dpc_va, static_cast<uint32_t>(now_sys & 0xFFFFFFFFull),
                             static_cast<uint32_t>(now_sys >> 32));
    }
  } else {
    was_active = eh::arm_active_timer(obj, eh::steady_now_ns() + rel_ns, 0, true, 0, 0, 0, dpc_va);
  }
  eh::ret_u32(ctx, was_active);
}

EH_EXPORT(KeCancelTimer) {
  const uint32_t ptr = eh::arg_u32(ctx, base, 0);
  auto obj = eh::EhKernel::instance().get_or_create_guest_sync_object(ptr, eh::EhObjType::Timer);
  const uint32_t was_active = eh::cancel_active_timer(obj, false);
  eh::ret_u32(ctx, was_active);
}

EH_EXPORT(KeEnableFpuExceptions) { eh::ret_u32(ctx, 0); }

EH_EXPORT(NtSuspendThread) {
  const uint32_t handle = eh::arg_u32(ctx, base, 0);
  const uint32_t prev_out = eh::arg_u32(ctx, base, 1);
  auto& k = eh::EhKernel::instance();
  const uint32_t self_h = eh::current_thread().handle;
  const uint32_t resolved_h = (handle == 0xFFFFFFFEu) ? self_h : handle;
  auto obj = k.get_object(resolved_h);
  uint32_t prev = 0;
  if (auto t = std::dynamic_pointer_cast<eh::EhThreadObj>(obj)) {
    const bool is_self = (resolved_h == self_h) || (handle == 0xFFFFFFFEu);
    std::unique_lock<std::mutex> lk(t->start_mu);
    prev = t->suspend_count++;
    t->suspended = true;
    if (prev_out) eh::g_st32(base, prev_out, prev);
    if (is_self) {
      while (t->suspend_count > 0u && !k.is_shutting_down()) {
        t->start_cv.wait_for(lk, std::chrono::milliseconds(50));
      }
      if (k.is_shutting_down()) {
        lk.unlock();
        pthread_exit(nullptr);
      }
    }
    eh::ret_u32(ctx, eh::kStatusSuccess);
    return;
  }
  if (prev_out) eh::g_st32(base, prev_out, 0);
  eh::ret_u32(ctx, eh::kStatusInvalidHandle);
}

EH_EXPORT(NtOpenSymbolicLinkObject) {
  const uint32_t handle_out = eh::arg_u32(ctx, base, 0);
  auto obj = std::make_shared<eh::EhObject>();
  obj->type = eh::EhObjType::Unknown;
  uint32_t h = eh::EhKernel::instance().add_object(obj);
  if (handle_out) eh::g_st32(base, handle_out, h);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtQuerySymbolicLinkObject) {
  const uint32_t out_str_va = eh::arg_u32(ctx, base, 1);
  const uint32_t out_len_va = eh::arg_u32(ctx, base, 2);
  const char* target = "\\Device\\CdRom0";
  const uint16_t len = static_cast<uint16_t>(std::strlen(target));
  if (out_str_va) {
    uint16_t max_len = eh::g_ld16(base, out_str_va + 2);
    uint32_t buf_va = eh::g_ld32(base, out_str_va + 4);
    uint16_t n = std::min(len, max_len);
    if (buf_va && n) std::memcpy(eh::guest_ptr(base, buf_va), target, n);
    eh::g_st16(base, out_str_va + 0, n);
  }
  if (out_len_va) eh::g_st32(base, out_len_va, len);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}
