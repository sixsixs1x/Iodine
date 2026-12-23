#include <eh_kernel.hpp>
#include <eh_lzx.hpp>
#include <eh_tier_b_keys.h>
#include <rex/chrono/clock.h>
#include <rex/image_info.h>
#include <rex/logging.h>
#include <rex/ppc/context.h>
#include <rex/system/mmio_handler.h>
#include <rex/thread/mutex.h>

extern "C" {
int32_t eh_host_vfs_open(const char* guest_path, uint32_t create_disp, uint64_t* out_size,
                         int32_t* out_is_dir);
int32_t eh_host_vfs_pread(const char* guest_path, uint64_t offset, uint8_t* dst, uint32_t len);
void eh_host_vfs_close(int32_t fd);
}

#include "crypto/TinySHA1.hpp"
#include "crypto/rijndael-alg-fst.h"
#include "crypto/sha256.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sstream>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

namespace eh {
std::string audio_trace_telemetry_json(bool reset_max);
uint64_t audio_trace_now_us() noexcept;
void audio_trace_note_kick(uint64_t t0, uint32_t cid, uint32_t tid) noexcept;
void sleep_trace_add_block(uint32_t kind, uint64_t us) noexcept;
void eh_poll_timers();
void eh_dump_locked_cs();
}

namespace eh {
alignas(64) std::atomic<uint8_t> g_phys_dirty_4k[kPhysPageCount]{};
EhThreadWatch g_thread_watch[kMaxWatchThreads]{};
static std::atomic<uint32_t> g_thread_watch_next{0};

uint32_t eh_register_thread_watch(uint32_t tid, uint32_t entry_va) noexcept {
  uint32_t slot = g_thread_watch_next.fetch_add(1, std::memory_order_relaxed);
  if (slot >= kMaxWatchThreads) return 0xFFFFFFFFu;
  g_thread_watch[slot].tid.store(tid, std::memory_order_relaxed);
  g_thread_watch[slot].entry_va.store(entry_va, std::memory_order_relaxed);
  g_thread_watch[slot].exited.store(0u, std::memory_order_relaxed);
  return slot;
}

void eh_dump_thread_watch() {
  auto& k = EhKernel::instance();
  std::printf("[eh-watch] GPU rb_rptr=0x%X rb_wptr=0x%X wb=0x%08X cb=0x%08X cnt=%u swaps=%llu\n",
              k.gpu_rb_rptr.load(std::memory_order_relaxed),
              k.gpu_rb_wptr.load(std::memory_order_relaxed),
              k.gpu_rb_rptr_wb_addr.load(std::memory_order_relaxed),
              k.gpu_interrupt_cb.load(std::memory_order_relaxed),
              k.gpu_event_counter.load(std::memory_order_relaxed),
              static_cast<unsigned long long>(k.telemetry().vd_swaps.load(std::memory_order_relaxed)));
  uint32_t n = std::min<uint32_t>(g_thread_watch_next.load(std::memory_order_relaxed), kMaxWatchThreads);
  std::printf("[eh-watch] Dumping %u guest threads:\n", n);
  for (uint32_t i = 0; i < n; ++i) {
    const auto& w = g_thread_watch[i];
    const char* sc = w.last_sc.load(std::memory_order_relaxed);
    std::printf("  [T%02u] tid=0x%08X entry=0x%08X sc=%llu last=%s lr=0x%08X r3=0x%08X%s\n",
                i, w.tid.load(std::memory_order_relaxed), w.entry_va.load(std::memory_order_relaxed),
                static_cast<unsigned long long>(w.sc_count.load(std::memory_order_relaxed)),
                sc ? sc : "(none)", w.last_lr.load(std::memory_order_relaxed),
                w.last_r3.load(std::memory_order_relaxed),
                w.exited.load(std::memory_order_relaxed) ? " [EXITED]" : "");
  }
  eh_dump_locked_cs();
  std::fflush(stdout);
}

namespace log {
void Fatal(const char* msg) noexcept {
  EhKernel::instance().telemetry().fatal_errors.fetch_add(1, std::memory_order_relaxed);
  std::fprintf(stderr, "[EH-FATAL] %s\n", msg ? msg : "unknown");
  std::fflush(stderr);
  std::abort();
}
}
}

namespace rex::ppc {
std::atomic<bool> g_fixed_fp_mode{true};
std::atomic<int> g_db16cyc_hint{0};
void VerifyHostFpControl(const char*) noexcept {}
void Db16cycHint(int mode) noexcept {
  if (mode == 2) {
    sched_yield();
  }
}
}

namespace rex::chrono {
uint64_t Clock::QueryGuestTickCount() noexcept {
  using namespace std::chrono;
  static const auto t0 = steady_clock::now();
  const auto ns = duration_cast<nanoseconds>(steady_clock::now() - t0).count();
  return static_cast<uint64_t>((static_cast<unsigned __int128>(ns) * 49875000ull) / 1000000000ull);
}

uint64_t Clock::QueryGuestSystemTime() noexcept {
  using namespace std::chrono;
  const auto us = duration_cast<microseconds>(system_clock::now().time_since_epoch()).count();
  return (static_cast<uint64_t>(us) + 11644473600000000ull) * 10ull;
}

uint64_t Clock::QueryHostUptimeMillis() noexcept {
  using namespace std::chrono;
  static const auto t0 = steady_clock::now();
  return static_cast<uint64_t>(duration_cast<milliseconds>(steady_clock::now() - t0).count());
}
}

namespace rex::thread {
namespace {
std::recursive_mutex g_global_crit_mutex;
thread_local uint32_t g_global_crit_depth = 0;
}

std::recursive_mutex& global_critical_region::mutex() noexcept { return g_global_crit_mutex; }

uint32_t global_critical_region::GuestCheck() noexcept { return g_global_crit_depth == 0 ? 0x8000u : 0u; }

void global_critical_region::GuestEnter() noexcept {
  g_global_crit_mutex.lock();
  ++g_global_crit_depth;
}

void global_critical_region::GuestEnterReservation() noexcept { GuestEnter(); }

void global_critical_region::GuestLeave() noexcept {
  if (g_global_crit_depth > 0) {
    --g_global_crit_depth;
    g_global_crit_mutex.unlock();
  }
}
}

namespace rex::runtime {

static void eh_unregistered_indirect_trap(PPCContext& ctx, uint8_t* base) {
  (void)base;
  if (eh::EhKernel::instance().is_shutting_down()) {
    pthread_exit(nullptr);
  }
  auto& tel = eh::EhKernel::instance().telemetry();
  tel.fatal_errors.fetch_add(1, std::memory_order_relaxed);
  tel.unresolved_indirect_calls.fetch_add(1, std::memory_order_relaxed);
  tel.last_unresolved_indirect_target.store(ctx.last_indirect_target, std::memory_order_relaxed);
  tel.last_unresolved_indirect_lr.store(static_cast<uint32_t>(ctx.lr), std::memory_order_relaxed);
  std::fprintf(stderr,
               "[EH-INDIRECT] Unregistered guest target 0x%08X (LR=0x%08X r1=0x%08X r3=0x%08X r4=0x%08X r5=0x%08X tid=0x%08X)\n",
               ctx.last_indirect_target, static_cast<uint32_t>(ctx.lr),
               ctx.r1.u32, ctx.r3.u32, ctx.r4.u32, ctx.r5.u32,
               eh::current_thread().thread_id);
  std::fflush(stderr);
  std::abort();
}

PPCFunc* ResolveIndirectFunction(uint32_t guest_address) {
  PPCFunc* fn = eh::EhKernel::instance().lookup_guest_func(guest_address);
  if (fn) return fn;
  return &eh_unregistered_indirect_trap;
}

MMIOHandler* MMIOHandler::global_handler() noexcept {
  static MMIOHandler instance;
  return &instance;
}

bool MMIOHandler::CheckLoad(uint32_t addr, uint32_t* out_value) noexcept {
  auto& k = eh::EhKernel::instance();
  uint32_t val = 0;
  if ((addr & 0xFFFF0000u) == 0x7FC80000u) {
    const uint32_t reg = (addr & 0xFFFFu) >> 2;
    switch (reg) {
      case 0x01C4:
        val = k.gpu_rb_rptr.load(std::memory_order_acquire);
        break;
      case 0x01C5:
        val = k.gpu_rb_wptr.load(std::memory_order_acquire);
        break;
      case 0x05DF:
        val = 0;
        break;
      case 0x0F00:
        val = 0x08100748u;
        break;
      case 0x0F01:
        val = 0x0000200Eu;
        break;
      case 0x194C:
        val = 720u;
        break;
      case 0x1951:
        val = 1u;
        break;
      case 0x1961:
        val = (1280u << 16) | 720u;
        break;
      default:
        val = k.gpu_reg_read(reg);
        break;
    }
  } else if ((addr & 0xFFFF0000u) == 0x7FEA0000u) {
    const uint32_t reg = (addr & 0xFFFFu) >> 2;
    val = k.xma_reg_read(reg);
  }
  if (out_value) *out_value = val;
  return true;
}

bool MMIOHandler::CheckStore(uint32_t addr, uint32_t value) noexcept {
  auto& k = eh::EhKernel::instance();
  k.telemetry().gpu_mmio_writes.fetch_add(1, std::memory_order_relaxed);
  if ((addr & 0xFFFF0000u) == 0x7FC80000u) {
    const uint32_t reg = (addr & 0xFFFFu) >> 2;
    k.gpu_reg_write(reg, value);
    if (addr == 0x7FC80714u) {
      k.gpu_rb_wptr.store(value, std::memory_order_release);
      eh::eh_gpu_on_wptr_write(value);
    }
  } else if ((addr & 0xFFFF0000u) == 0x7FEA0000u) {
    const uint32_t reg = (addr & 0xFFFFu) >> 2;
    k.xma_reg_write(reg, value);
  }
  return true;
}

}

namespace eh {

static inline uint32_t align_up(uint32_t v, uint32_t a) noexcept {
  if (a <= 1) return v;
  return (v + a - 1u) & ~(a - 1u);
}

static inline void freelist_insert_coalesce(std::vector<std::pair<uint32_t, uint32_t>>& fl,
                                            uint32_t base, uint32_t size) {
  if (size == 0) return;
  uint32_t end = base + size;
  for (size_t i = 0; i < fl.size();) {
    uint32_t f_base = fl[i].first;
    uint32_t f_end = f_base + fl[i].second;
    if (f_end == base) {
      base = f_base;
      fl.erase(fl.begin() + static_cast<ptrdiff_t>(i));
    } else if (end == f_base) {
      end = f_end;
      fl.erase(fl.begin() + static_cast<ptrdiff_t>(i));
    } else {
      ++i;
    }
  }
  fl.push_back({base, end - base});
}

void EhMemoryManager::init() {
  std::lock_guard<std::mutex> lk(mu_);
  virt4k_cursor_ = kGuestVirt4kHeapStart + 0x00100000u;
  virt_cursor_ = kGuestVirtHeapStart + 0x00100000u;
  stack_cursor_ = kGuestStackBase + 0x00100000u;
  scratch_cursor_ = kGuestKernelScratch + 0x00010000u;
  phys_cursor_ = kGuestPhysStart + 0x00100000u;
  regions_.clear();
  free_virt4k_.clear();
  free_virt_.clear();
  free_phys_.clear();
  virt_committed_.assign(((kGuestVirtHeapEnd - kGuestVirt4kHeapStart) >> 12) / 8u + 1u, 0u);
  phys_used_bytes_ = 0;
  virt_used_bytes_ = 0;
}

uint32_t EhMemoryManager::query_page_size(uint32_t addr) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto exact = regions_.find(addr);
  if (exact != regions_.end() && !exact->second.is_physical) return exact->second.page_size;
  for (const auto& kv : regions_) {
    const auto& r = kv.second;
    uint32_t span = r.slot_size ? r.slot_size : r.size;
    if (!r.is_physical && addr >= r.base && addr < r.base + span) {
      return r.page_size;
    }
  }
  return (addr >= kGuestVirtHeapStart && addr < kGuestVirtHeapEnd) ? 0x10000u : 0x1000u;
}

bool EhMemoryManager::query_virtual(uint32_t addr, EhMemRegion* out_region) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto exact = regions_.find(addr);
  if (exact != regions_.end() && !exact->second.is_physical) {
    if (out_region) *out_region = exact->second;
    return true;
  }
  for (const auto& kv : regions_) {
    const auto& r = kv.second;
    uint32_t span = r.slot_size ? r.slot_size : r.size;
    if (!r.is_physical && addr >= r.base && addr < r.base + span) {
      if (out_region) *out_region = r;
      return true;
    }
  }
  return false;
}

uint32_t EhMemoryManager::alloc_virtual(uint32_t req_addr, uint32_t size, uint32_t align,
                                        uint32_t protect, uint32_t alloc_type,
                                        uint32_t* out_actual_size) {
  std::lock_guard<std::mutex> lk(mu_);
  const bool is_commit = (alloc_type & 0x1000u) != 0;
  const bool no_zero = (alloc_type & 0x00800000u) != 0;
  const bool large_pages = (alloc_type & 0x20000000u) != 0;

  uint32_t page_size = large_pages ? 0x10000u : 0x1000u;
  EhMemRegion* enclosing = nullptr;
  if (req_addr != 0) {
    if (req_addr < 0x02000000u) {
      std::fprintf(stderr, "[EH-LOW-MEM] alloc_virtual req_addr=0x%08X size=0x%X type=0x%X tid=0x%08X\n",
                   req_addr, size, alloc_type, current_thread().thread_id);
      std::fflush(stderr);
    }
    auto exact = regions_.find(req_addr);
    if (exact != regions_.end() && !exact->second.is_physical) {
      enclosing = &exact->second;
      page_size = enclosing->page_size;
    } else {
      for (auto& kv : regions_) {
        auto& r = kv.second;
        uint32_t span = r.slot_size ? r.slot_size : r.size;
        if (!r.is_physical && req_addr >= r.base && req_addr < r.base + span) {
          enclosing = &r;
          page_size = r.page_size;
          break;
        }
      }
      if (!enclosing) {
        page_size = (req_addr >= kGuestVirtHeapStart && req_addr < kGuestVirtHeapEnd) ? 0x10000u : 0x1000u;
      }
    }
  }
  if (align < page_size) align = page_size;

  auto mark_decommitted = [&](uint32_t page_va, bool dirty) {
    if (page_va < kGuestVirt4kHeapStart || page_va >= kGuestVirtHeapEnd) return;
    const uint32_t p = (page_va - kGuestVirt4kHeapStart) >> 12;
    const uint32_t byte_idx = p >> 3;
    const uint8_t mask = static_cast<uint8_t>(1u << (p & 7u));
    if (dirty) virt_committed_[byte_idx] |= mask;
    else virt_committed_[byte_idx] &= static_cast<uint8_t>(~mask);
  };
  auto was_decommitted = [&](uint32_t page_va) -> bool {
    if (page_va < kGuestVirt4kHeapStart || page_va >= kGuestVirtHeapEnd) return false;
    const uint32_t p = (page_va - kGuestVirt4kHeapStart) >> 12;
    return (virt_committed_[p >> 3] & static_cast<uint8_t>(1u << (p & 7u))) != 0;
  };

  uint32_t addr = 0;
  if (req_addr != 0) {
    if (req_addr >= kGuestPhysStart) {
      std::fprintf(stderr, "[eh-mem] rejected alloc_virtual overlapping phys req=0x%08X sz=0x%X\n",
                   req_addr, size);
      return 0;
    }
    const uint32_t base_aligned = req_addr & ~(page_size - 1u);
    const uint32_t sz_aligned = align_up(std::max<uint32_t>(size, 1u), page_size);
    const uint32_t end_aligned = base_aligned + sz_aligned;
    if (end_aligned < base_aligned || end_aligned > kGuestPhysStart) {
      return 0;
    }
    addr = base_aligned;
    if (is_commit) {
      for (uint32_t pva = base_aligned; pva < end_aligned; pva += 0x1000u) {
        if (was_decommitted(pva)) {
          if (!no_zero) {
            std::memset(reinterpret_cast<void*>(static_cast<uintptr_t>(pva)), 0, 0x1000u);
          }
          mark_decommitted(pva, false);
        }
      }
      if (enclosing) {
        enclosing->is_committed = true;
        uint32_t span = enclosing->slot_size ? enclosing->slot_size : enclosing->size;
        if (end_aligned > enclosing->base + enclosing->size && end_aligned <= enclosing->base + span) {
          enclosing->size = end_aligned - enclosing->base;
        }
      }
    }
    if (!enclosing && regions_.find(addr) == regions_.end()) {
      const uint32_t slot_sz = align_up(sz_aligned, 0x10000u);
      regions_[addr] = {addr, sz_aligned, slot_sz, protect, page_size, false, is_commit};
    }
    if (out_actual_size) *out_actual_size = sz_aligned;
    return addr;
  }

  const uint32_t fresh_align = std::max<uint32_t>(align, 0x10000u);
  const uint32_t sz = align_up(std::max<uint32_t>(size, 1u), is_commit ? page_size : 0x10000u);
  const uint32_t slot_sz = align_up(sz, 0x10000u);

  auto& freelist = large_pages ? free_virt_ : free_virt4k_;
  uint32_t& cursor = large_pages ? virt_cursor_ : virt4k_cursor_;
  const uint32_t heap_end = large_pages ? kGuestVirtHeapEnd : kGuestVirt4kHeapEnd;

  for (auto it = freelist.begin(); it != freelist.end(); ++it) {
    uint32_t cand = align_up(it->first, fresh_align);
    uint32_t end = it->first + it->second;
    if (cand >= it->first && cand + slot_sz <= end) {
      addr = cand;
      uint32_t prefix = cand - it->first;
      uint32_t suffix = end - (cand + slot_sz);
      freelist.erase(it);
      if (prefix >= 0x10000u) freelist.push_back({cand - prefix, prefix});
      if (suffix >= 0x10000u) freelist.push_back({cand + slot_sz, suffix});
      break;
    }
  }
  if (addr == 0) {
    addr = align_up(cursor, fresh_align);
    if (addr + slot_sz > heap_end) {
      std::fprintf(stderr, "[eh-mem] alloc_virtual OOM (%s) sz=0x%X slot=0x%X cursor=0x%08X\n",
                   large_pages ? "64K" : "4K", sz, slot_sz, cursor);
      return 0;
    }
    cursor = addr + slot_sz;
  }
  regions_[addr] = {addr, sz, slot_sz, protect, page_size, false, is_commit};
  virt_used_bytes_ += slot_sz;
  if (is_commit) {
    if (!no_zero) {
      std::memset(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), 0, sz);
    }
    for (uint32_t pva = addr; pva < addr + sz; pva += 0x1000u) {
      mark_decommitted(pva, false);
    }
    for (uint32_t pva = addr + sz; pva < addr + slot_sz; pva += 0x1000u) {
      mark_decommitted(pva, true);
    }
  } else {
    for (uint32_t pva = addr; pva < addr + slot_sz; pva += 0x1000u) {
      mark_decommitted(pva, true);
    }
  }
  if (out_actual_size) *out_actual_size = sz;
  return addr;
}

uint32_t EhMemoryManager::decommit_virtual(uint32_t addr, uint32_t size, uint32_t* out_base) {
  std::lock_guard<std::mutex> lk(mu_);
  if (addr == 0 || size == 0) return 0;
  uint32_t page_size = (addr >= kGuestVirtHeapStart && addr < kGuestVirtHeapEnd) ? 0x10000u : 0x1000u;
  for (const auto& kv : regions_) {
    const auto& r = kv.second;
    uint32_t span = r.slot_size ? r.slot_size : r.size;
    if (!r.is_physical && addr >= r.base && addr < r.base + span) {
      page_size = r.page_size;
      break;
    }
  }
  const uint32_t base_aligned = addr & ~(page_size - 1u);
  const uint32_t sz_aligned = align_up(size, page_size);
  const uint32_t end_aligned = base_aligned + sz_aligned;
  for (uint32_t pva = base_aligned; pva < end_aligned; pva += 0x1000u) {
    if (pva < kGuestVirt4kHeapStart || pva >= kGuestVirtHeapEnd) continue;
    const uint32_t p = (pva - kGuestVirt4kHeapStart) >> 12;
    virt_committed_[p >> 3] |= static_cast<uint8_t>(1u << (p & 7u));
  }
  if (out_base) *out_base = base_aligned;
  return sz_aligned;
}

bool EhMemoryManager::free_virtual(uint32_t addr, uint32_t* out_size) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = regions_.find(addr);
  if (it == regions_.end() || it->second.is_physical) return false;
  uint32_t sz = it->second.size;
  uint32_t slot_sz = it->second.slot_size ? it->second.slot_size : align_up(sz, 0x10000u);
  if (out_size) *out_size = sz;
  for (uint32_t pva = addr; pva < addr + slot_sz; pva += 0x1000u) {
    if (pva < kGuestVirt4kHeapStart || pva >= kGuestVirtHeapEnd) continue;
    const uint32_t p = (pva - kGuestVirt4kHeapStart) >> 12;
    virt_committed_[p >> 3] &= static_cast<uint8_t>(~(1u << (p & 7u)));
  }
  virt_used_bytes_ = (virt_used_bytes_ >= slot_sz) ? (virt_used_bytes_ - slot_sz) : 0;
  if (addr >= kGuestVirt4kHeapStart && addr < kGuestVirt4kHeapEnd) {
    freelist_insert_coalesce(free_virt4k_, addr, slot_sz);
  } else if (addr >= kGuestVirtHeapStart && addr < kGuestVirtHeapEnd) {
    freelist_insert_coalesce(free_virt_, addr, slot_sz);
  }
  regions_.erase(it);
  return true;
}

uint32_t EhMemoryManager::alloc_physical(uint32_t size, uint32_t align, uint32_t protect,
                                         uint32_t max_addr) {
  std::lock_guard<std::mutex> lk(mu_);
  uint32_t page_size = 0x1000u;
  if (protect & 0x40000000u) page_size = 0x1000000u;
  else if (protect & 0x20000000u) page_size = 0x10000u;
  if (align < page_size) align = page_size;
  const uint32_t sz = align_up(std::max<uint32_t>(size, page_size), page_size);
  if (sz < size || sz == 0u) return 0;
  const uint32_t phys_limit =
      (max_addr != 0u && max_addr < 0x1FFFFFFFu)
          ? std::min<uint32_t>(kGuestPhysEnd, kGuestPhysStart + max_addr + 1u)
          : kGuestPhysEnd;

  uint32_t addr = 0;
  for (auto it = free_phys_.begin(); it != free_phys_.end(); ++it) {
    uint32_t cand = align_up(it->first, align);
    uint32_t end = it->first + it->second;
    if (cand >= it->first && cand + sz >= cand && cand + sz <= end && cand + sz <= phys_limit) {
      addr = cand;
      uint32_t prefix = cand - it->first;
      uint32_t suffix = end - (cand + sz);
      free_phys_.erase(it);
      if (prefix >= 0x1000u) freelist_insert_coalesce(free_phys_, cand - prefix, prefix);
      if (suffix >= 0x1000u) freelist_insert_coalesce(free_phys_, cand + sz, suffix);
      break;
    }
  }
  if (addr == 0) {
    addr = align_up(phys_cursor_, align);
    if (addr < phys_cursor_ || addr + sz < addr || addr + sz > phys_limit) {
      std::fprintf(stderr, "[eh-mem] alloc_physical OOM sz=0x%X align=0x%X cursor=0x%08X used=%u MiB\n",
                   sz, align, phys_cursor_, static_cast<uint32_t>(phys_used_bytes_ >> 20));
      return 0;
    }
    if (addr > phys_cursor_) {
      freelist_insert_coalesce(free_phys_, phys_cursor_, addr - phys_cursor_);
    }
    phys_cursor_ = addr + sz;
  }

  regions_[addr] = {addr, sz, sz, protect, page_size, true, true};
  phys_used_bytes_ += sz;
  std::memset(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), 0, sz);
  eh_mark_phys_dirty_range(addr, sz);
  return addr;
}

bool EhMemoryManager::free_physical(uint32_t addr) {
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t folded = eh_fold_ea(addr);
  auto it = regions_.find(folded);
  if (it == regions_.end() || !it->second.is_physical) return false;
  const uint32_t sz = it->second.size;
  phys_used_bytes_ = (phys_used_bytes_ >= sz) ? (phys_used_bytes_ - sz) : 0;
  freelist_insert_coalesce(free_phys_, folded, sz);
  regions_.erase(it);
  return true;
}

uint32_t EhMemoryManager::alloc_stack(uint32_t size) {
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t sz = align_up(std::max<uint32_t>(size, 0x10000u), 0x10000u);
  const uint32_t addr = align_up(stack_cursor_, 0x10000u);
  if (addr + sz + 0x10000u > kGuestStackEnd) return 0;
  stack_cursor_ = addr + sz + 0x10000u;
  std::memset(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), 0, sz);
  return addr;
}

void EhMemoryManager::free_stack(uint32_t , uint32_t ) {}

uint32_t EhMemoryManager::alloc_kernel_scratch(uint32_t size, uint32_t align) {
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t addr = align_up(scratch_cursor_, align);
  if (addr + size > kGuestKernelEnd) return 0;
  scratch_cursor_ = addr + size;
  std::memset(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), 0, size);
  return addr;
}

uint32_t EhMemoryManager::query_size(uint32_t addr) const {
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t folded = eh_fold_ea(addr);
  auto it = regions_.find(folded);
  if (it != regions_.end()) return it->second.size;
  it = regions_.find(addr);
  if (it != regions_.end()) return it->second.size;
  for (const auto& kv : regions_) {
    const auto& r = kv.second;
    if ((folded >= r.base && folded < r.base + r.size) || (addr >= r.base && addr < r.base + r.size)) {
      return r.size;
    }
  }
  return 0u;
}

uint32_t EhMemoryManager::query_protect(uint32_t addr) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = regions_.find(eh_fold_ea(addr));
  if (it != regions_.end()) return it->second.protect;
  return 0x04u;
}

bool EhMemoryManager::set_protect(uint32_t addr, uint32_t , uint32_t protect,
                                  uint32_t* old_protect) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = regions_.find(eh_fold_ea(addr));
  if (old_protect) *old_protect = (it != regions_.end()) ? it->second.protect : 0x04u;
  if (it != regions_.end()) it->second.protect = protect;
  return true;
}

void EhMemoryManager::get_stats(uint32_t* total_phys_pages, uint32_t* avail_phys_pages,
                                uint32_t* virt_alloc_bytes) const {
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t total = kPhysSize >> 12;
  const uint32_t used = static_cast<uint32_t>(phys_used_bytes_ >> 12);
  if (total_phys_pages) *total_phys_pages = total;
  if (avail_phys_pages) *avail_phys_pages = (total > used) ? (total - used) : 0u;
  if (virt_alloc_bytes) *virt_alloc_bytes = static_cast<uint32_t>(virt_used_bytes_);
}

EhKernel& EhKernel::instance() noexcept {
  static EhKernel k;
  return k;
}

void xma_publish_guest_memory(uint8_t* membase, uint32_t context_array_va) noexcept;

void EhKernel::init(const EhLoadedXex& xex, uint8_t* base) {
  xex_ = xex;
  membase_ = base;
  shutting_down_.store(false, std::memory_order_release);
  mem_.init();
  set_symlink("\\??\\d:", "game:");
  set_symlink("d:", "game:");
  set_symlink("game:", "game:");
  set_symlink("update:", "update:");
  set_symlink("cache:", "cache:");
  set_symlink("save:", "save:");
  init_kernel_vars(base);

  xma_context_array_va_ = mem_.alloc_physical(320u * 64u, 256u, 0x04u);
  xma_regs_[0x0600u].store(xma_context_array_va_ & 0x1FFFFFFFu, std::memory_order_release);
  xma_publish_guest_memory(base, xma_context_array_va_);
}

uint32_t EhKernel::xma_alloc_context() noexcept {
  if (xma_context_array_va_ == 0) return 0u;
  for (uint32_t w = 0; w < 10u; ++w) {
    uint32_t cur = xma_ctx_bitmap_[w].load(std::memory_order_acquire);
    while (cur != 0xFFFFFFFFu) {
      uint32_t bit = static_cast<uint32_t>(__builtin_ctz(~cur));
      if (xma_ctx_bitmap_[w].compare_exchange_weak(cur, cur | (1u << bit),
                                                   std::memory_order_acq_rel)) {
        const uint32_t cid = w * 32u + bit;
        const uint32_t va = xma_context_array_va_ + cid * 64u;
        xma_engine_.reset_context(cid);
        std::memset(guest_ptr(membase_, va), 0, 64u);
        return va;
      }
    }
  }
  return 0u;
}

void EhKernel::xma_free_context(uint32_t va) noexcept {
  const uint32_t folded = eh_fold_ea(va);
  if (xma_context_array_va_ == 0 || folded < xma_context_array_va_) return;
  const uint32_t diff = folded - xma_context_array_va_;
  if ((diff & 63u) != 0) return;
  const uint32_t cid = diff >> 6;
  if (cid >= 320u) return;
  xma_engine_.reset_context(cid);
  std::memset(guest_ptr(membase_, xma_context_array_va_ + cid * 64u), 0, 64u);
  xma_ctx_bitmap_[cid >> 5].fetch_and(~(1u << (cid & 31u)), std::memory_order_release);
}

uint32_t EhKernel::xma_reg_read(uint32_t reg) noexcept {
  uint32_t host_val = 0u;
  if (reg == 0x0606u) {
    uint32_t cur = xma_next_ctx_idx_.fetch_add(1, std::memory_order_relaxed) % 320u;
    xma_regs_[0x0606u].store(cur, std::memory_order_relaxed);
    xma_regs_[0x0607u].store((cur + 1u) % 320u, std::memory_order_relaxed);
    host_val = cur;
  } else if (reg < 0x700u) {
    host_val = xma_regs_[reg].load(std::memory_order_relaxed);
  }
  return __builtin_bswap32(host_val);
}

void EhKernel::xma_reg_write(uint32_t reg, uint32_t val) noexcept {
  val = __builtin_bswap32(val);
  if (reg < 0x700u) xma_regs_[reg].store(val, std::memory_order_relaxed);
  if (reg >= 0x0650u && reg <= 0x0659u) {
    telemetry_.xma_kicks.fetch_add(1, std::memory_order_relaxed);
    if (xma_context_array_va_ != 0) {
      const uint32_t base_id = (reg - 0x0650u) * 32u;
      for (uint32_t bit = 0; val && bit < 32u; ++bit, val >>= 1) {
        if ((val & 1u) == 0) continue;
        const uint32_t cid = base_id + bit;
        if (cid >= 320u) break;
        const uint64_t kick_t0 = audio_trace_now_us();
        xma_engine_.kick_context(membase_, xma_context_array_va_, cid);
        audio_trace_note_kick(kick_t0, cid, current_thread().thread_id);
      }
    }
  } else if (reg >= 0x0690u && reg <= 0x0699u) {
    const uint32_t base_id = (reg - 0x0690u) * 32u;
    for (uint32_t bit = 0; val && bit < 32u; ++bit, val >>= 1) {
      if ((val & 1u) == 0) continue;
      const uint32_t cid = base_id + bit;
      if (cid >= 320u) break;
      xma_engine_.lock_context(cid);
    }
  } else if (reg >= 0x06A0u && reg <= 0x06A9u) {
    const uint32_t base_id = (reg - 0x06A0u) * 32u;
    for (uint32_t bit = 0; val && bit < 32u; ++bit, val >>= 1) {
      if ((val & 1u) == 0) continue;
      const uint32_t cid = base_id + bit;
      if (cid >= 320u) break;
      xma_engine_.reset_context(cid);
    }
  }
}

void EhKernel::shutdown() { shutting_down_.store(true, std::memory_order_release); }

void EhKernel::gpu_reg_write(uint32_t reg, uint32_t val) noexcept {
  if (reg >= kGpuRegCount) return;
  gpu_regs_[reg].store(val, std::memory_order_relaxed);
  if (reg >= 0x0578u && reg <= 0x057Fu) {
    const uint32_t idx = reg - 0x0578u;
    const uint32_t umsk = gpu_regs_[0x01DCu].load(std::memory_order_relaxed);
    if ((umsk >> idx) & 1u) {
      const uint32_t scratch_addr = gpu_regs_[0x01DDu].load(std::memory_order_relaxed);
      if (scratch_addr != 0) {
        const uint32_t phys_va = kGuestPhysStart | ((scratch_addr + idx * 4u) & 0x1FFFFFFFu);
        g_st32(membase_, phys_va, val);
      }
    }
  }
}

void EhKernel::init_kernel_vars(uint8_t* base) {
  krnl_var_addrs_.clear();

  uint32_t region_va = mem_.alloc_kernel_scratch(16);
  g_st32(base, region_va, 0x00FF00FFu);
  krnl_var_addrs_[0x000Cu] = region_va;

  const uint16_t obj_type_ords[] = {0x000Eu, 0x0012u, 0x0017u, 0x001Bu, 0x001Cu,
                                    0x0036u, 0x003Au, 0x003Eu, 0x0106u, 0x0112u};
  for (uint16_t ord : obj_type_ords) {
    uint32_t va = mem_.alloc_kernel_scratch(16);
    g_st32(base, va, 0x54595000u | ord);
    krnl_var_addrs_[ord] = va;
  }

  tsb_va_ = mem_.alloc_kernel_scratch(32);
  krnl_var_addrs_[0x00ADu] = tsb_va_;
  update_timestamp_bundle();
  static std::atomic<bool> s_tsb_timer_started{false};
  if (!s_tsb_timer_started.exchange(true)) {
    std::thread([] {
      auto& kern = EhKernel::instance();
      while (!kern.is_shutting_down()) {
        kern.update_timestamp_bundle();
        eh::eh_poll_timers();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }).detach();
  }

  uint32_t hw_va = mem_.alloc_kernel_scratch(32);
  g_st32(base, hw_va + 0, 0x00000000u);
  g_st8(base, hw_va + 4, 6u);
  g_st8(base, hw_va + 5, 0u);
  krnl_var_addrs_[0x0156u] = hw_va;

  uint32_t ver_va = mem_.alloc_kernel_scratch(16);
  g_st16(base, ver_va + 0, 2);
  g_st16(base, ver_va + 2, 0);
  g_st16(base, ver_va + 4, 17559);
  g_st16(base, ver_va + 6, 0x8000);
  krnl_var_addrs_[0x0157u] = ver_va;
  krnl_var_addrs_[0x0158u] = ver_va;

  uint32_t mod_entry_va = mem_.alloc_kernel_scratch(0x100);
  uint32_t hdr_copy_va = mem_.alloc_kernel_scratch(static_cast<uint32_t>(xex_.patched_header.size()) + 64u);
  if (!xex_.patched_header.empty()) {
    std::memcpy(guest_ptr(base, hdr_copy_va), xex_.patched_header.data(), xex_.patched_header.size());
  }
  g_st32(base, mod_entry_va + 0x58, hdr_copy_va);
  g_st32(base, mod_entry_va + 0x18, xex_.base_address);
  g_st32(base, mod_entry_va + 0x1C, xex_.entry_point);
  g_st32(base, mod_entry_va + 0x20, xex_.image_size);
  uint32_t mod_handle_slot = mem_.alloc_kernel_scratch(16);
  g_st32(base, mod_handle_slot, mod_entry_va);
  xex_module_handle_addr.store(mod_entry_va, std::memory_order_release);
  krnl_var_addrs_[0x0193u] = mod_handle_slot;

  uint32_t cmd_va = mem_.alloc_kernel_scratch(64);
  std::strcpy(reinterpret_cast<char*>(guest_ptr(base, cmd_va)), "default.xex");
  krnl_var_addrs_[0x01AEu] = cmd_va;
  krnl_var_addrs_[0x01AFu] = cmd_va;

  uint32_t vd_dev = mem_.alloc_kernel_scratch(16);
  uint32_t vd_xam = mem_.alloc_kernel_scratch(16);
  uint32_t vd_clk = mem_.alloc_kernel_scratch(16);
  uint32_t vd_lock = mem_.alloc_kernel_scratch(64);
  g_st32(base, vd_clk, 500u);
  vd_global_device_slot.store(vd_dev, std::memory_order_release);
  krnl_var_addrs_[0x01BEu] = vd_dev;
  krnl_var_addrs_[0x01BFu] = vd_xam;
  krnl_var_addrs_[0x01C0u] = vd_clk;
  krnl_var_addrs_[0x01C1u] = vd_lock;

  const uint16_t misc_ords[] = {0x0059u, 0x00B5u, 0x00CBu, 0x025Cu, 0x0266u,
                                0x026Bu, 0x026Du, 0x026Eu, 0x02ABu, 0x02DBu,
                                0x02DCu, 0x02F1u, 0x0345u};
  for (uint16_t ord : misc_ords) {
    krnl_var_addrs_[ord] = mem_.alloc_kernel_scratch(64);
  }
}

uint32_t EhKernel::get_kernel_var_addr(const std::string& lib, uint16_t ordinal) const {
  if (lib.find("xboxkrnl") == std::string::npos) return 0;
  auto it = krnl_var_addrs_.find(ordinal);
  return (it != krnl_var_addrs_.end()) ? it->second : 0u;
}

void EhKernel::update_timestamp_bundle() noexcept {
  if (!tsb_va_) return;
  const uint64_t up_ms = rex::chrono::Clock::QueryHostUptimeMillis();
  const uint64_t sys_time = rex::chrono::Clock::QueryGuestSystemTime();
  const uint32_t tick_ms = static_cast<uint32_t>(1000ull + up_ms);
  g_st64(membase_, tsb_va_ + 0u, up_ms * 10000ull);
  g_st64(membase_, tsb_va_ + 8u, sys_time);
  g_st32(membase_, tsb_va_ + 16u, tick_ms);
  g_st32(membase_, tsb_va_ + 20u, 0u);
}

uint32_t EhKernel::add_object(const std::shared_ptr<EhObject>& obj) {
  std::lock_guard<std::mutex> lk(obj_mu_);
  uint32_t h = next_handle_;
  next_handle_ += 4u;
  obj->handle = h;
  handles_[h] = obj;
  return h;
}

std::shared_ptr<EhObject> EhKernel::get_object(uint32_t handle) {
  std::lock_guard<std::mutex> lk(obj_mu_);
  auto it = handles_.find(handle);
  return (it != handles_.end()) ? it->second : nullptr;
}

bool EhKernel::close_handle(uint32_t handle) {
  std::lock_guard<std::mutex> lk(obj_mu_);
  return handles_.erase(handle) > 0;
}

uint32_t EhKernel::ensure_guest_kobject(const std::shared_ptr<EhObject>& obj) {
  if (!obj) return 0u;
  std::lock_guard<std::mutex> lk(obj_mu_);
  if (obj->guest_obj_ptr == 0) {
    uint32_t va = mem_.alloc_kernel_scratch(64u, 64u);
    obj->guest_obj_ptr = va;
    uint8_t hdr_type = 0;
    int32_t sig = 0;
    if (obj->type == EhObjType::Event) {
      hdr_type = obj->manual_reset ? 0u : 1u;
      sig = obj->signaled ? 1 : 0;
    } else if (obj->type == EhObjType::Mutant) {
      hdr_type = 2u;
      sig = (obj->owner_thread_id == 0) ? 1 : -obj->mutant_recursion;
    } else if (obj->type == EhObjType::Semaphore) {
      hdr_type = 5u;
      sig = obj->sem_count;
    } else if (obj->type == EhObjType::Thread) {
      hdr_type = 6u;
      sig = obj->signaled ? 1 : 0;
    } else if (obj->type == EhObjType::Timer) {
      hdr_type = obj->manual_reset ? 8u : 9u;
      sig = obj->signaled ? 1 : 0;
    }
    g_st8(membase_, va + 0, hdr_type);
    g_st32(membase_, va + 4, static_cast<uint32_t>(sig));
  }
  guest_sync_objs_[obj->guest_obj_ptr] = obj;
  return obj->guest_obj_ptr;
}

std::shared_ptr<EhObject> EhKernel::get_or_create_guest_sync_object(uint32_t guest_obj_ptr,
                                                                    EhObjType type) {
  std::lock_guard<std::mutex> lk(obj_mu_);
  auto it = guest_sync_objs_.find(guest_obj_ptr);
  if (it != guest_sync_objs_.end()) return it->second;
  auto hit = handles_.find(guest_obj_ptr);
  if (hit != handles_.end()) return hit->second;
  auto obj = std::make_shared<EhObject>();
  obj->type = type;
  obj->guest_obj_ptr = guest_obj_ptr;
  if (guest_obj_ptr != 0) {
    uint8_t hdr_type = g_ld8(membase_, guest_obj_ptr);
    int32_t sig = static_cast<int32_t>(g_ld32(membase_, guest_obj_ptr + 4));
    if (hdr_type == 0) {
      obj->type = EhObjType::Event;
      obj->manual_reset = true;
      obj->signaled = (sig > 0);
    } else if (hdr_type == 1) {
      obj->type = EhObjType::Event;
      obj->manual_reset = false;
      obj->signaled = (sig > 0);
    } else if (hdr_type == 2) {
      obj->type = EhObjType::Mutant;
      obj->signaled = (sig > 0);
    } else if (hdr_type == 5) {
      obj->type = EhObjType::Semaphore;
      obj->sem_count = sig;
      obj->sem_max = 0x7FFFFFFF;
    }
  }
  guest_sync_objs_[guest_obj_ptr] = obj;
  return obj;
}

void EhKernel::set_symlink(const std::string& link, const std::string& target) {
  std::lock_guard<std::mutex> lk(sym_mu_);
  std::string k = link;
  std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) { return std::tolower(c); });
  if (target.empty()) {
    symlinks_.erase(k);
  } else {
    symlinks_[k] = target;
  }
}

std::string EhKernel::resolve_guest_path(const std::string& raw) {
  std::string s = raw;
  for (char& c : s) {
    if (c == '/') c = '\\';
  }
  std::string lower = s;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return std::tolower(c); });

  if (lower.rfind("\\??\\", 0) == 0) {
    s = s.substr(4);
    lower = lower.substr(4);
  }
  if (lower.rfind("\\device\\cdrom0\\", 0) == 0) {
    s = "game:\\" + s.substr(15);
    lower = "game:\\" + lower.substr(15);
  } else if (lower.rfind("\\device\\harddisk0\\partition1\\", 0) == 0) {
    s = "cache:\\" + s.substr(29);
    lower = "cache:\\" + lower.substr(29);
  }

  std::lock_guard<std::mutex> lk(sym_mu_);
  for (const auto& [prefix, target] : symlinks_) {
    if (lower.rfind(prefix, 0) == 0) {
      std::string rest = s.substr(prefix.size());
      if (!rest.empty() && rest[0] != '\\' && !target.empty() &&
          target.back() != ':' && target.back() != '\\') {
        return target + "\\" + rest;
      }
      return target + rest;
    }
  }
  return s;
}

uint32_t EhKernel::tls_alloc() {
  std::lock_guard<std::mutex> lk(tls_mu_);
  for (size_t i = 0; i < tls_used_.size(); ++i) {
    if (!tls_used_[i]) {
      tls_used_[i] = true;
      return static_cast<uint32_t>(i + 1);
    }
  }
  tls_used_.push_back(true);
  return static_cast<uint32_t>(tls_used_.size());
}

bool EhKernel::tls_free(uint32_t slot) {
  std::lock_guard<std::mutex> lk(tls_mu_);
  if (slot == 0 || slot > tls_used_.size()) return false;
  tls_used_[slot - 1] = false;
  return true;
}

void EhKernel::patch_xex_var_imports(const EhLoadedXex& xex, uint8_t* base) {
  for (const auto& vi : xex.var_imports) {
    uint32_t addr = get_kernel_var_addr(vi.library, vi.ordinal);
    if (addr != 0) {
      g_st32(base, vi.slot_guest_addr, addr);
    }
  }
}

void EhKernel::register_module_functions(const PPCFuncMapping* mappings, uint32_t image_base,
                                         uint32_t image_size, uint32_t code_base,
                                         uint32_t code_size) {
  const uint32_t table_base = image_base + image_size;
  const uint32_t table_bytes = code_size + 0x200000u;
  std::memset(folded_ptr(membase_, table_base), 0, table_bytes);

  size_t count = 0;
  for (size_t i = 0; mappings[i].guest != 0; ++i) {
    const uint32_t ga = static_cast<uint32_t>(mappings[i].guest);
    if (ga >= code_base && ga < code_base + code_size + 0x200000u) {
      auto* slot = reinterpret_cast<PPCFunc**>(folded_ptr(membase_, table_base + (ga - code_base)));
      *slot = mappings[i].host;
      ++count;
    }
  }
  size_t idx = module_count_.load(std::memory_order_relaxed);
  if (idx < kMaxModules) {
    modules_[idx] = {image_base, image_size, code_base, code_size};
    module_count_.store(idx + 1, std::memory_order_release);
  }
  std::printf("[eh-kernel] Registered %zu indirect functions at table 0x%08X (%u KiB)\n", count,
              table_base, table_bytes / 1024u);
}

PPCFunc* EhKernel::lookup_guest_func(uint32_t guest_addr) const noexcept {
  const size_t n = module_count_.load(std::memory_order_acquire);
  for (size_t i = 0; i < n; ++i) {
    const auto& m = modules_[i];
    if (guest_addr >= m.code_base && guest_addr < m.code_base + m.code_size + 0x200000u) {
      const uint32_t table_base = m.image_base + m.image_size;
      return *reinterpret_cast<PPCFunc* const*>(
          folded_ptr(membase_, table_base + (guest_addr - m.code_base)));
    }
  }
  return nullptr;
}

static bool vfs_read_whole_small_file(const std::string& guest_path, std::vector<uint8_t>& out) {
  uint64_t sz = 0;
  int32_t is_dir = 0;
  int32_t fd = eh_host_vfs_open(guest_path.c_str(), 1u, &sz, &is_dir);
  if (fd < 0 || is_dir || sz == 0 || sz > 64u * 1024u * 1024u) {
    if (fd >= 0) eh_host_vfs_close(fd);
    return false;
  }
  out.resize(static_cast<size_t>(sz));
  size_t off = 0;
  while (off < out.size()) {
    uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(out.size() - off, 1024u * 1024u));
    int32_t got = eh_host_vfs_pread(guest_path.c_str(), off, out.data() + off, chunk);
    if (got <= 0) break;
    off += static_cast<size_t>(got);
  }
  eh_host_vfs_close(fd);
  return off == out.size();
}

void EhKernel::register_dynamic_module(const char* name, const char* xex_vfs_path,
                                       const char* xexp_vfs_path,
                                       const rex::PPCImageInfo* img_cfg) {
  if (!name || !xex_vfs_path || !img_cfg) return;
  std::string lower = name;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  std::string stem = lower;
  if (stem.size() > 4 && stem.compare(stem.size() - 4, 4, ".xex") == 0) {
    stem.resize(stem.size() - 4);
  }
  std::lock_guard<std::mutex> lk(user_mod_mu_);
  for (auto& existing : dynamic_module_specs_) {
    if (existing.name_lower == lower) {
      existing.xex_vfs_path = xex_vfs_path;
      existing.xexp_vfs_path = xexp_vfs_path ? xexp_vfs_path : "";
      existing.img_cfg = img_cfg;
      return;
    }
  }
  dynamic_module_specs_.push_back(
      EhDynamicModuleDesc{std::move(lower), std::move(stem), xex_vfs_path,
                          xexp_vfs_path ? xexp_vfs_path : "", img_cfg});
}

uint32_t EhKernel::load_user_module(const std::string& guest_name, uint32_t* out_handle_va) {
  std::string lower = guest_name;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  size_t slash = lower.find_last_of("\\/:");
  std::string base_name = (slash != std::string::npos) ? lower.substr(slash + 1) : lower;

  const rex::PPCImageInfo* img_cfg = nullptr;
  std::string xex_vfs_path;
  std::string xexp_vfs_path;
  {
    std::lock_guard<std::mutex> lk(user_mod_mu_);
    for (const auto& m : user_modules_) {
      if (m->name_lower == base_name) {
        if (out_handle_va) *out_handle_va = m->handle_va;
        return kStatusSuccess;
      }
    }
    for (const auto& spec : dynamic_module_specs_) {
      if (base_name == spec.name_lower || base_name == spec.stem_lower) {
        img_cfg = spec.img_cfg;
        xex_vfs_path = spec.xex_vfs_path;
        xexp_vfs_path = spec.xexp_vfs_path;
        break;
      }
    }
  }

  if (!img_cfg || xex_vfs_path.empty()) {
    return kStatusNoSuchFile;
  }

  std::vector<uint8_t> xex_bytes;
  if (!vfs_read_whole_small_file(xex_vfs_path, xex_bytes)) {
    std::fprintf(stderr, "[eh-xex] Failed to read '%s' from VFS\n", xex_vfs_path.c_str());
    return kStatusNoSuchFile;
  }
  std::vector<uint8_t> xexp_bytes;
  vfs_read_whole_small_file(xexp_vfs_path, xexp_bytes);

  EhLoadedXex loaded{};
  int rc = eh_load_xex2_with_patch(
      xex_bytes.data(), xex_bytes.size(),
      xexp_bytes.empty() ? nullptr : xexp_bytes.data(), xexp_bytes.size(),
      kEhTierBRetailKey, membase_, nullptr, &loaded);
  if (rc != 0) {
    std::fprintf(stderr, "[eh-xex] eh_load_xex2_with_patch('%s') failed rc=%d\n",
                 base_name.c_str(), rc);
    return kStatusUnsuccessful;
  }

  patch_xex_var_imports(loaded, membase_);
  register_module_functions(
      img_cfg->func_mappings,
      static_cast<uint32_t>(img_cfg->image_base),
      static_cast<uint32_t>(img_cfg->image_size),
      static_cast<uint32_t>(img_cfg->code_base),
      static_cast<uint32_t>(img_cfg->code_size));

  uint32_t entry_va = mem_.alloc_kernel_scratch(0x100u);
  uint32_t hdr_va = mem_.alloc_kernel_scratch(static_cast<uint32_t>(loaded.patched_header.size()) + 64u);
  if (!loaded.patched_header.empty()) {
    std::memcpy(guest_ptr(membase_, hdr_va), loaded.patched_header.data(),
                loaded.patched_header.size());
  }
  g_st32(membase_, entry_va + 0x18, loaded.base_address);
  g_st32(membase_, entry_va + 0x1C, loaded.entry_point);
  g_st32(membase_, entry_va + 0x20, loaded.image_size);
  g_st32(membase_, entry_va + 0x58, hdr_va);

  uint32_t ep = loaded.entry_point;
  size_t exp_ord = loaded.exports_by_ordinal.size();
  size_t exp_nm = loaded.exports_by_name.size();

  auto mod = std::make_unique<EhUserModule>();
  mod->name_lower = base_name;
  mod->handle_va = entry_va;
  mod->xex = std::move(loaded);
  {
    std::lock_guard<std::mutex> lk(user_mod_mu_);
    user_modules_.push_back(std::move(mod));
  }

  std::printf("[eh-xex] Loaded user DLL '%s' at 0x%08X (entry=0x%08X, exports=%zu/%zu, h=0x%08X)\n",
              base_name.c_str(), static_cast<uint32_t>(img_cfg->image_base), ep, exp_ord, exp_nm,
              entry_va);

  if (ep != 0) {
    eh_run_guest_callback(ep, entry_va, 1u, 0u, 0u);
  }
  if (out_handle_va) *out_handle_va = entry_va;
  return kStatusSuccess;
}

const EhKernel::EhUserModule* EhKernel::find_user_module_by_handle(uint32_t handle_va) const {
  std::lock_guard<std::mutex> lk(user_mod_mu_);
  for (const auto& m : user_modules_) {
    if (m->handle_va == handle_va) return m.get();
  }
  return nullptr;
}

const EhKernel::EhUserModule* EhKernel::find_user_module_by_name(const std::string& name) const {
  std::string lower = name;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  size_t slash = lower.find_last_of("\\/:");
  std::string base_name = (slash != std::string::npos) ? lower.substr(slash + 1) : lower;
  std::lock_guard<std::mutex> lk(user_mod_mu_);
  for (const auto& m : user_modules_) {
    if (m->name_lower == base_name) return m.get();
  }
  return nullptr;
}

void EhKernel::note_stubbed_syscall(const char* name) {
  telemetry_.syscalls_stubbed.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> lk(stub_mu_);
  stub_counts_[name]++;
}

uint32_t audio_nonzero_frames() noexcept;
uint32_t audio_peak_milli() noexcept;
uint64_t audio_pump_callbacks() noexcept;
uint64_t audio_pump_refill_callbacks() noexcept;
uint32_t audio_take_pump_cb_max_us() noexcept;
uint32_t audio_peek_pump_cb_max_us() noexcept;
uint64_t audio_pump_clock_resets() noexcept;
uint64_t audio_ring_dropped_frames() noexcept;
int32_t audio_ring_buffered() noexcept;
int32_t audio_ring_quanta() noexcept;
uint64_t xma_error_status_sets(uint32_t reason) noexcept;
uint64_t xma_kicks_output_full() noexcept;
uint64_t xma_kicks_starved() noexcept;
uint64_t xma_loop_wraps() noexcept;
uint64_t slist_pops() noexcept;
uint64_t slist_races() noexcept;
uint64_t xma_decoder_creates() noexcept;
uint32_t xma_take_active_contexts() noexcept;
uint32_t xma_peek_active_contexts() noexcept;
std::string xmsg_counts_json();

namespace {
thread_local bool t_telemetry_peek_mode = false;
}

std::string eh_peek_telemetry_json() {
  struct PeekGuard {
    bool prev;
    ~PeekGuard() { t_telemetry_peek_mode = prev; }
  } guard{t_telemetry_peek_mode};
  t_telemetry_peek_mode = true;
  return EhKernel::instance().format_telemetry_json();
}

std::string EhKernel::format_telemetry_json() {
  const bool reset_max = !t_telemetry_peek_mode;
  uint64_t total_sc = telemetry_.syscalls_total.load(std::memory_order_relaxed);
  for (uint32_t i = 0; i < kMaxWatchThreads; ++i) {
    total_sc += g_thread_watch[i].sc_count.load(std::memory_order_relaxed);
  }
  std::ostringstream os;
  os << "{"
     << "\"bootStage\":" << telemetry_.boot_stage.load() << ","
     << "\"syscallsTotal\":" << total_sc << ","
     << "\"syscallsStubbed\":" << telemetry_.syscalls_stubbed.load() << ","
     << "\"fatalErrors\":" << telemetry_.fatal_errors.load() << ","
     << "\"unresolvedIndirectCalls\":" << telemetry_.unresolved_indirect_calls.load() << ","
     << "\"lastUnresolvedIndirectTarget\":" << telemetry_.last_unresolved_indirect_target.load() << ","
     << "\"lastUnresolvedIndirectLr\":" << telemetry_.last_unresolved_indirect_lr.load() << ","
     << "\"threadsCreated\":" << telemetry_.threads_created.load() << ","
     << "\"threadsActive\":" << telemetry_.threads_active.load() << ","
     << "\"fibersSwitched\":" << telemetry_.fibers_switched.load() << ","
     << "\"vfsOpens\":" << telemetry_.vfs_opens.load() << ","
     << "\"vfsReads\":" << telemetry_.vfs_reads.load() << ","
     << "\"vfsBytesRead\":" << telemetry_.vfs_bytes_read.load() << ","
     << "\"gpuMmioWrites\":" << telemetry_.gpu_mmio_writes.load() << ","
     << "\"gpuRingKicks\":" << telemetry_.gpu_ring_kicks.load() << ","
     << "\"gpuPm4Packets\":" << telemetry_.gpu_pm4_packets.load() << ","
     << "\"gpuBinMaskPackets\":" << telemetry_.gpu_bin_mask_packets.load() << ","
     << "\"gpuBinSelectPackets\":" << telemetry_.gpu_bin_select_packets.load() << ","
     << "\"vdSwaps\":" << telemetry_.vd_swaps.load() << ","
     << "\"vdSwapsWithInputPoll\":" << telemetry_.vd_swaps_with_input_poll.load() << ","
     << "\"audioFramesSubmitted\":" << telemetry_.audio_frames_submitted.load() << ","
     << "\"audioNonZeroFrames\":" << audio_nonzero_frames() << ","
     << "\"audioPeakMilli\":" << audio_peak_milli() << ","
     << "\"xmaKicks\":" << telemetry_.xma_kicks.load() << ","
     << "\"xmaFramesDecoded\":" << xma_engine_.frames_decoded() << ","
     << "\"xmaDecodeErrors\":" << xma_engine_.decode_errors() << ","
     << "\"xmaErrNoPacket\":" << xma_error_status_sets(0) << ","
     << "\"xmaErrFrameSize\":" << xma_error_status_sets(1) << ","
     << "\"xmaErrAssemble\":" << xma_error_status_sets(2) << ","
     << "\"xmaErrNextPacket\":" << xma_error_status_sets(3) << ","
     << "\"xmaErrOffsetRange\":" << xma_error_status_sets(4) << ","
     << "\"xmaKicksOutputFull\":" << xma_kicks_output_full() << ","
     << "\"xmaKicksStarved\":" << xma_kicks_starved() << ","
     << "\"xmaLoopWraps\":" << xma_loop_wraps() << ","
     << "\"slistPops\":" << slist_pops() << ","
     << "\"slistRaces\":" << slist_races() << ","
     << "\"xmaDecoderCreates\":" << xma_decoder_creates() << ","
     << "\"xmaActiveContexts\":" << (reset_max ? xma_take_active_contexts() : xma_peek_active_contexts()) << ","
     << "\"audioPumpCallbacks\":" << audio_pump_callbacks() << ","
     << "\"audioPumpRefillCallbacks\":" << audio_pump_refill_callbacks() << ","
     << "\"audioPumpCbMaxUs\":" << (reset_max ? audio_take_pump_cb_max_us() : audio_peek_pump_cb_max_us()) << ","
     << "\"audioPumpClockResets\":" << audio_pump_clock_resets() << ","
     << "\"audioRingDroppedFrames\":" << audio_ring_dropped_frames() << ","
     << "\"audioRingBuffered\":" << audio_ring_buffered() << ","
     << "\"audioRingQuanta\":" << audio_ring_quanta() << ","
     << audio_trace_telemetry_json(reset_max) << ","
     << "\"inputPolls\":" << telemetry_.input_polls.load() << ","
     << "\"inputPollsPort0\":" << telemetry_.input_polls_port0.load() << ","
     << "\"driveMaxSwapsWithoutInputPoll\":" << telemetry_.drive_max_swaps_without_input_poll.load() << ","
     << "\"xmsgCounts\":{" << xmsg_counts_json() << "},"
     << "\"topStubs\":{";
  {
    std::lock_guard<std::mutex> lk(stub_mu_);
    bool first = true;
    for (const auto& [k, v] : stub_counts_) {
      if (!first) os << ",";
      first = false;
      os << "\"" << k << "\":" << v;
    }
  }
  os << "}}";
  return os.str();
}

}

extern "C" void rexcrt_memcpy(PPCContext& __restrict ctx, uint8_t* base) {
  const uint32_t dst_va = ctx.r3.u32;
  const uint32_t src_va = ctx.r4.u32;
  const uint32_t len = ctx.r5.u32;
  if (len > 0 && dst_va < 0x10000u) {
    static std::atomic<uint32_t> low_cnt{0};
    if (low_cnt.fetch_add(1) < 10u) {
      std::fprintf(stderr, "[eh-mem] blocked null/low memcpy dst=0x%08X src=0x%08X len=%u lr=0x%08X tid=0x%08X\n",
                   dst_va, src_va, len, static_cast<uint32_t>(ctx.lr), eh::current_thread().thread_id);
      std::fflush(stderr);
    }
    ctx.r3.u64 = dst_va;
    return;
  }
  if (len > 0 && src_va >= 0x10000u) {
    const uint32_t fd = eh::eh_fold_ea(dst_va);
    const uint32_t fs = eh::eh_fold_ea(src_va);
    std::memcpy(eh::folded_ptr(base, fd), eh::folded_ptr(base, fs), len);
    eh::eh_mark_phys_dirty_range(fd, len);
  }
  ctx.r3.u64 = dst_va;
}

extern "C" void rexcrt_memmove(PPCContext& __restrict ctx, uint8_t* base) {
  const uint32_t dst_va = ctx.r3.u32;
  const uint32_t src_va = ctx.r4.u32;
  const uint32_t len = ctx.r5.u32;
  if (len > 0 && dst_va < 0x10000u) {
    static std::atomic<uint32_t> low_cnt{0};
    if (low_cnt.fetch_add(1) < 10u) {
      std::fprintf(stderr, "[eh-mem] blocked null/low memmove dst=0x%08X src=0x%08X len=%u lr=0x%08X tid=0x%08X\n",
                   dst_va, src_va, len, static_cast<uint32_t>(ctx.lr), eh::current_thread().thread_id);
      std::fflush(stderr);
    }
    ctx.r3.u64 = dst_va;
    return;
  }
  if (len > 0 && src_va >= 0x10000u) {
    const uint32_t fd = eh::eh_fold_ea(dst_va);
    const uint32_t fs = eh::eh_fold_ea(src_va);
    std::memmove(eh::folded_ptr(base, fd), eh::folded_ptr(base, fs), len);
    eh::eh_mark_phys_dirty_range(fd, len);
  }
  ctx.r3.u64 = dst_va;
}

extern "C" void rexcrt_memset(PPCContext& __restrict ctx, uint8_t* base) {
  const uint32_t dst_va = ctx.r3.u32;
  const int val = static_cast<int>(ctx.r4.u32 & 0xFFu);
  const uint32_t len = ctx.r5.u32;
  if (len > 0 && dst_va < 0x10000u) {
    static std::atomic<uint32_t> low_cnt{0};
    if (low_cnt.fetch_add(1) < 10u) {
      std::fprintf(stderr, "[eh-mem] blocked null/low memset dst=0x%08X val=0x%02X len=%u lr=0x%08X tid=0x%08X\n",
                   dst_va, val, len, static_cast<uint32_t>(ctx.lr), eh::current_thread().thread_id);
      std::fflush(stderr);
    }
    ctx.r3.u64 = dst_va;
    return;
  }
  if (len > 0) {
    const uint32_t fd = eh::eh_fold_ea(dst_va);
    std::memset(eh::folded_ptr(base, fd), val, len);
    eh::eh_mark_phys_dirty_range(fd, len);
  }
  ctx.r3.u64 = dst_va;
}

EH_EXPORT(NtAllocateVirtualMemory) {
  auto& k = eh::EhKernel::instance();
  k.telemetry().syscalls_total.fetch_add(1, std::memory_order_relaxed);
  const uint32_t base_ptr_va = eh::arg_u32(ctx, base, 0);
  const uint32_t size_ptr_va = eh::arg_u32(ctx, base, 1);
  const uint32_t alloc_type = eh::arg_u32(ctx, base, 2);
  const uint32_t protect = eh::arg_u32(ctx, base, 3);
  const uint32_t req_addr = base_ptr_va ? eh::g_ld32(base, base_ptr_va) : 0;
  uint32_t req_size = size_ptr_va ? eh::g_ld32(base, size_ptr_va) : 0;
  if (static_cast<int32_t>(req_size) < 0) req_size = static_cast<uint32_t>(-static_cast<int32_t>(req_size));
  uint32_t align = (alloc_type & 0x20000000u) ? 0x10000u : 0x1000u;
  uint32_t actual = 0;
  uint32_t addr = k.mem().alloc_virtual(req_addr, req_size, align, protect, alloc_type, &actual);
  if (!addr) {
    std::fprintf(stderr, "[eh-vm] NtAllocateVirtualMemory FAILED req=0x%08X sz=0x%X type=0x%X prot=0x%X lr=0x%08X tid=0x%08X\n",
                 req_addr, req_size, alloc_type, protect, static_cast<uint32_t>(ctx.lr),
                 eh::current_thread().thread_id);
    std::fflush(stderr);
    eh::ret_u32(ctx, eh::kStatusInsufficientResources);
    return;
  }
  if (base_ptr_va) eh::g_st32(base, base_ptr_va, addr);
  if (size_ptr_va) eh::g_st32(base, size_ptr_va, actual);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtFreeVirtualMemory) {
  auto& k = eh::EhKernel::instance();
  k.telemetry().syscalls_total.fetch_add(1, std::memory_order_relaxed);
  const uint32_t base_ptr_va = eh::arg_u32(ctx, base, 0);
  const uint32_t size_ptr_va = eh::arg_u32(ctx, base, 1);
  const uint32_t free_type = eh::arg_u32(ctx, base, 2);
  const uint32_t addr = base_ptr_va ? eh::g_ld32(base, base_ptr_va) : 0;
  const uint32_t req_size = size_ptr_va ? eh::g_ld32(base, size_ptr_va) : 0;
  uint32_t freed = 0;
  if ((free_type & 0x8000u) && addr) {
    k.mem().free_virtual(addr, &freed);
    if (size_ptr_va) eh::g_st32(base, size_ptr_va, freed);
  } else if ((free_type & 0x4000u) && addr && req_size) {
    uint32_t decommit_base = addr;
    uint32_t decommit_sz = k.mem().decommit_virtual(addr, req_size, &decommit_base);
    if (base_ptr_va) eh::g_st32(base, base_ptr_va, decommit_base);
    if (size_ptr_va) eh::g_st32(base, size_ptr_va, decommit_sz);
  }
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtQueryVirtualMemory) {
  auto& k = eh::EhKernel::instance();
  k.telemetry().syscalls_total.fetch_add(1, std::memory_order_relaxed);
  const uint32_t addr = eh::arg_u32(ctx, base, 0);
  const uint32_t info_va = eh::arg_u32(ctx, base, 1);
  eh::EhMemRegion r{};
  const bool found = k.mem().query_virtual(addr, &r);
  if (!found) {
    if (info_va) {
      eh::g_st32(base, info_va + 0, addr & ~0xFFFu);
      eh::g_st32(base, info_va + 4, 0u);
      eh::g_st32(base, info_va + 8, 0u);
      eh::g_st32(base, info_va + 12, 0x1000u);
      eh::g_st32(base, info_va + 16, 0x10000u);
      eh::g_st32(base, info_va + 20, 0x01u);
      eh::g_st32(base, info_va + 24, 0u);
    }
    eh::ret_u32(ctx, eh::kStatusSuccess);
    return;
  }
  if (info_va) {
    const uint32_t ps = r.page_size ? r.page_size : 0x1000u;
    const uint32_t base_aligned = addr & ~(ps - 1u);
    const uint32_t end_va = r.base + r.size;
    const uint32_t rem = (end_va > base_aligned) ? (end_va - base_aligned) : ps;
    eh::g_st32(base, info_va + 0, base_aligned);
    eh::g_st32(base, info_va + 4, r.base);
    eh::g_st32(base, info_va + 8, r.protect);
    eh::g_st32(base, info_va + 12, rem);
    eh::g_st32(base, info_va + 16, r.is_committed ? 0x1000u : 0x2000u);
    eh::g_st32(base, info_va + 20, r.protect);
    eh::g_st32(base, info_va + 24, 0x20000u);
  }
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(MmAllocatePhysicalMemoryEx) {
  auto& k = eh::EhKernel::instance();
  k.telemetry().syscalls_total.fetch_add(1, std::memory_order_relaxed);
  const uint32_t size = eh::arg_u32(ctx, base, 1);
  const uint32_t protect = eh::arg_u32(ctx, base, 2);
  const uint32_t max_addr = eh::arg_u32(ctx, base, 4);
  const uint32_t align = eh::arg_u32(ctx, base, 5);
  uint32_t phys_va = k.mem().alloc_physical(size, align ? align : 0x1000u, protect, max_addr);
  eh::ret_u32(ctx, phys_va);
}

EH_EXPORT(MmFreePhysicalMemory) {
  auto& k = eh::EhKernel::instance();
  k.telemetry().syscalls_total.fetch_add(1, std::memory_order_relaxed);
  const uint32_t addr = eh::arg_u32(ctx, base, 1);
  k.mem().free_physical(addr);
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(MmGetPhysicalAddress) {
  const uint32_t va = eh::arg_u32(ctx, base, 0);
  const uint32_t folded = eh::eh_fold_ea(va);
  eh::ret_u32(ctx, folded & 0x1FFFFFFFu);
}

EH_EXPORT(MmMapIoSpace) {
  const uint32_t phys = eh::arg_u32(ctx, base, 1);
  eh::ret_u32(ctx, phys);
}

EH_EXPORT(MmQueryAddressProtect) {
  eh::ret_u32(ctx, eh::EhKernel::instance().mem().query_protect(eh::arg_u32(ctx, base, 0)));
}

EH_EXPORT(MmSetAddressProtect) {
  eh::EhKernel::instance().mem().set_protect(eh::arg_u32(ctx, base, 0), eh::arg_u32(ctx, base, 1),
                                             eh::arg_u32(ctx, base, 2));
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(MmQueryAllocationSize) {
  eh::ret_u32(ctx, eh::EhKernel::instance().mem().query_size(eh::arg_u32(ctx, base, 0)));
}

EH_EXPORT(MmQueryStatistics) {
  const uint32_t stats_va = eh::arg_u32(ctx, base, 0);
  if (stats_va) {
    uint32_t total = 0, avail = 0, virt = 0;
    eh::EhKernel::instance().mem().get_stats(&total, &avail, &virt);
    std::memset(eh::guest_ptr(base, stats_va), 0, 104);
    eh::g_st32(base, stats_va + 0, 104u);
    eh::g_st32(base, stats_va + 4, total);
    eh::g_st32(base, stats_va + 8, total - avail);
    eh::g_st32(base, stats_va + 12, avail);
    eh::g_st32(base, stats_va + 24, virt >> 12);
  }
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(MmCreateKernelStack) {
  const uint32_t sz = eh::arg_u32(ctx, base, 0);
  uint32_t sb = eh::EhKernel::instance().mem().alloc_stack(sz);
  eh::ret_u32(ctx, sb ? (sb + (sz < 0x10000u ? 0x10000u : ((sz + 0xFFFFu) & ~0xFFFFu))) : 0u);
}

EH_EXPORT(MmDeleteKernelStack) { eh::ret_u32(ctx, 0); }

EH_EXPORT(ExAllocatePool) {
  const uint32_t sz = eh::arg_u32(ctx, base, 0);
  eh::ret_u32(ctx, eh::EhKernel::instance().mem().alloc_virtual(0, sz, 0x1000u, 0x04u));
}

EH_EXPORT(ExAllocatePoolTypeWithTag) {
  const uint32_t sz = eh::arg_u32(ctx, base, 0);
  eh::ret_u32(ctx, eh::EhKernel::instance().mem().alloc_virtual(0, sz, 0x1000u, 0x04u));
}

EH_EXPORT(ExFreePool) {
  eh::EhKernel::instance().mem().free_virtual(eh::arg_u32(ctx, base, 0));
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(XamAlloc) {
  const uint32_t sz = eh::arg_u32(ctx, base, 1);
  const uint32_t out_va = eh::arg_u32(ctx, base, 2);
  uint32_t addr = eh::EhKernel::instance().mem().alloc_virtual(0, sz, 0x1000u, 0x04u);
  if (out_va) eh::g_st32(base, out_va, addr);
  eh::ret_u32(ctx, addr ? 0u : eh::kErrorNotEnoughMemory);
}

EH_EXPORT(XamFree) {
  eh::EhKernel::instance().mem().free_virtual(eh::arg_u32(ctx, base, 0));
  eh::ret_u32(ctx, 0);
}

namespace {
struct alignas(64) EhCsEntry {
  std::mutex mu;
  std::atomic<uint32_t> owner_tid{0};
  std::atomic<uint32_t> owner_lr{0};
  std::atomic<int32_t> depth{0};
};
std::mutex g_cs_table_mu;
std::unordered_map<uint32_t, std::unique_ptr<EhCsEntry>> g_cs_map;

EhCsEntry& get_cs_entry(uint32_t cs_va) {
  struct CachedEntry { uint32_t va; EhCsEntry* entry; };
  static thread_local CachedEntry recent[256]{};
  auto& hit = recent[((cs_va >> 2) ^ (cs_va >> 10)) & 255u];
  if (hit.va == cs_va && hit.entry) return *hit.entry;

  std::unique_lock<std::mutex> lk(g_cs_table_mu, std::try_to_lock);
  if (!lk.owns_lock()) {
    const uint64_t t0 = eh::audio_trace_now_us();
    lk.lock();
    eh::sleep_trace_add_block(1u, eh::audio_trace_now_us() - t0);
  }
  auto& ptr = g_cs_map[cs_va];
  if (!ptr) ptr = std::make_unique<EhCsEntry>();
  hit = {cs_va, ptr.get()};
  return *ptr;
}
}

namespace eh {
void eh_dump_locked_cs() {
  std::lock_guard<std::mutex> lk(g_cs_table_mu);
  for (const auto& [va, entry] : g_cs_map) {
    int32_t d = entry->depth.load(std::memory_order_acquire);
    if (d > 0) {
      std::printf("[eh-watch] LOCKED CS 0x%08X depth=%d owner_tid=0x%08X owner_lr=0x%08X\n",
                  va, d, entry->owner_tid.load(std::memory_order_relaxed),
                  entry->owner_lr.load(std::memory_order_relaxed));
    }
  }
  std::fflush(stdout);
}
}

EH_EXPORT(RtlInitializeCriticalSection) {
  const uint32_t cs_va = eh::arg_u32(ctx, base, 0);
  if (cs_va) {
    std::memset(eh::guest_ptr(base, cs_va), 0, 28);
    eh::g_st32(base, cs_va + 16, static_cast<uint32_t>(-1));
    (void)get_cs_entry(cs_va);
  }
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(RtlInitializeCriticalSectionAndSpinCount) {
  const uint32_t cs_va = eh::arg_u32(ctx, base, 0);
  if (cs_va) {
    std::memset(eh::guest_ptr(base, cs_va), 0, 28);
    eh::g_st32(base, cs_va + 16, static_cast<uint32_t>(-1));
    (void)get_cs_entry(cs_va);
  }
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(RtlEnterCriticalSection) {
  const uint32_t cs_va = eh::arg_u32(ctx, base, 0);
  if (cs_va) {
    EhCsEntry& e = get_cs_entry(cs_va);
    auto& tl = eh::current_thread();
    const uint32_t my_tid = tl.thread_id;
    if (my_tid != 0 && e.owner_tid.load(std::memory_order_acquire) == my_tid) {
      const int32_t d = e.depth.load(std::memory_order_relaxed) + 1;
      e.depth.store(d, std::memory_order_relaxed);
      eh::g_st32_nodirty(base, cs_va + 20, static_cast<uint32_t>(d));
    } else {
      if (!e.mu.try_lock()) {
        const uint64_t t0 = eh::audio_trace_now_us();
        e.mu.lock();
        eh::sleep_trace_add_block(0u, eh::audio_trace_now_us() - t0);
      }
      e.owner_tid.store(my_tid, std::memory_order_release);
      e.owner_lr.store(static_cast<uint32_t>(ctx.lr), std::memory_order_relaxed);
      e.depth.store(1, std::memory_order_release);
      eh::g_st32_nodirty(base, cs_va + 20, 1u);
      eh::g_st32_nodirty(base, cs_va + 24, tl.kthread_va);
    }
  }
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(RtlTryEnterCriticalSection) {
  const uint32_t cs_va = eh::arg_u32(ctx, base, 0);
  if (!cs_va) {
    eh::ret_u32(ctx, 0);
    return;
  }
  EhCsEntry& e = get_cs_entry(cs_va);
  auto& tl = eh::current_thread();
  const uint32_t my_tid = tl.thread_id;
  if (my_tid != 0 && e.owner_tid.load(std::memory_order_acquire) == my_tid) {
    const int32_t d = e.depth.load(std::memory_order_relaxed) + 1;
    e.depth.store(d, std::memory_order_relaxed);
    eh::g_st32_nodirty(base, cs_va + 20, static_cast<uint32_t>(d));
    eh::ret_u32(ctx, 1u);
    return;
  }
  if (e.mu.try_lock()) {
    e.owner_tid.store(my_tid, std::memory_order_release);
    e.owner_lr.store(static_cast<uint32_t>(ctx.lr), std::memory_order_relaxed);
    e.depth.store(1, std::memory_order_release);
    eh::g_st32_nodirty(base, cs_va + 20, 1u);
    eh::g_st32_nodirty(base, cs_va + 24, tl.kthread_va);
    eh::ret_u32(ctx, 1u);
  } else {
    eh::ret_u32(ctx, 0u);
  }
}

EH_EXPORT(RtlLeaveCriticalSection) {
  const uint32_t cs_va = eh::arg_u32(ctx, base, 0);
  if (cs_va) {
    EhCsEntry& e = get_cs_entry(cs_va);
    const int32_t d = e.depth.load(std::memory_order_relaxed) - 1;
    if (d > 0) {
      e.depth.store(d, std::memory_order_relaxed);
      eh::g_st32_nodirty(base, cs_va + 20, static_cast<uint32_t>(d));
    } else if (d == 0) {
      eh::g_st32_nodirty(base, cs_va + 20, 0u);
      eh::g_st32_nodirty(base, cs_va + 24, 0u);
      e.depth.store(0, std::memory_order_release);
      e.owner_tid.store(0, std::memory_order_release);
      e.mu.unlock();
    }
  }
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(RtlCompareMemory) {
  const uint8_t* a = eh::guest_ptr(base, eh::arg_u32(ctx, base, 0));
  const uint8_t* b = eh::guest_ptr(base, eh::arg_u32(ctx, base, 1));
  const uint32_t len = eh::arg_u32(ctx, base, 2);
  uint32_t i = 0;
  while (i < len && a[i] == b[i]) ++i;
  eh::ret_u32(ctx, i);
}

EH_EXPORT(RtlCompareMemoryUlong) {
  const uint32_t va = eh::arg_u32(ctx, base, 0);
  const uint32_t len = eh::arg_u32(ctx, base, 1);
  const uint32_t pat = eh::arg_u32(ctx, base, 2);
  uint32_t i = 0;
  while (i + 4 <= len && eh::g_ld32(base, va + i) == pat) i += 4;
  eh::ret_u32(ctx, i);
}

EH_EXPORT(RtlFillMemoryUlong) {
  const uint32_t va = eh::arg_u32(ctx, base, 0);
  const uint32_t len = eh::arg_u32(ctx, base, 1);
  const uint32_t pat = eh::arg_u32(ctx, base, 2);
  for (uint32_t i = 0; i + 4 <= len; i += 4) eh::g_st32(base, va + i, pat);
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(RtlCompareStringN) {
  const char* s1 = reinterpret_cast<const char*>(eh::guest_ptr(base, eh::arg_u32(ctx, base, 0)));
  const uint32_t l1 = eh::arg_u32(ctx, base, 1);
  const char* s2 = reinterpret_cast<const char*>(eh::guest_ptr(base, eh::arg_u32(ctx, base, 2)));
  const uint32_t l2 = eh::arg_u32(ctx, base, 3);
  const bool ci = eh::arg_u32(ctx, base, 4) != 0;
  const uint32_t m = std::min(l1, l2);
  for (uint32_t i = 0; i < m; ++i) {
    int c1 = ci ? std::tolower(static_cast<unsigned char>(s1[i])) : static_cast<unsigned char>(s1[i]);
    int c2 = ci ? std::tolower(static_cast<unsigned char>(s2[i])) : static_cast<unsigned char>(s2[i]);
    if (c1 != c2) {
      eh::ret_u32(ctx, static_cast<uint32_t>(c1 - c2));
      return;
    }
  }
  eh::ret_u32(ctx, static_cast<uint32_t>(static_cast<int32_t>(l1) - static_cast<int32_t>(l2)));
}

EH_EXPORT(RtlInitAnsiString) {
  const uint32_t dst = eh::arg_u32(ctx, base, 0);
  const uint32_t src = eh::arg_u32(ctx, base, 1);
  uint16_t len = src ? static_cast<uint16_t>(std::strlen(reinterpret_cast<const char*>(eh::guest_ptr(base, src)))) : 0;
  eh::g_st16(base, dst + 0, len);
  eh::g_st16(base, dst + 2, src ? static_cast<uint16_t>(len + 1) : 0);
  eh::g_st32(base, dst + 4, src);
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(RtlInitUnicodeString) {
  const uint32_t dst = eh::arg_u32(ctx, base, 0);
  const uint32_t src = eh::arg_u32(ctx, base, 1);
  uint16_t len = 0;
  if (src) {
    while (eh::g_ld16(base, src + len * 2u) != 0 && len < 16384) ++len;
  }
  eh::g_st16(base, dst + 0, static_cast<uint16_t>(len * 2u));
  eh::g_st16(base, dst + 2, src ? static_cast<uint16_t>((len + 1) * 2u) : 0);
  eh::g_st32(base, dst + 4, src);
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(RtlFreeAnsiString) {
  const uint32_t str_va = eh::arg_u32(ctx, base, 0);
  if (str_va) {
    uint32_t buf = eh::g_ld32(base, str_va + 4);
    if (buf) eh::EhKernel::instance().mem().free_virtual(buf);
    eh::g_st16(base, str_va + 0, 0);
    eh::g_st16(base, str_va + 2, 0);
    eh::g_st32(base, str_va + 4, 0);
  }
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(RtlMultiByteToUnicodeN) {
  const uint32_t dst_va = eh::arg_u32(ctx, base, 0);
  const uint32_t max_bytes = eh::arg_u32(ctx, base, 1);
  const uint32_t written_va = eh::arg_u32(ctx, base, 2);
  const uint32_t src_va = eh::arg_u32(ctx, base, 3);
  const uint32_t src_len = eh::arg_u32(ctx, base, 4);
  const uint32_t count = std::min(src_len, max_bytes / 2u);
  const uint8_t* src = eh::guest_ptr(base, src_va);
  for (uint32_t i = 0; i < count; ++i) eh::g_st16(base, dst_va + i * 2u, src[i]);
  if (written_va) eh::g_st32(base, written_va, count * 2u);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(RtlUnicodeToMultiByteN) {
  const uint32_t dst_va = eh::arg_u32(ctx, base, 0);
  const uint32_t max_bytes = eh::arg_u32(ctx, base, 1);
  const uint32_t written_va = eh::arg_u32(ctx, base, 2);
  const uint32_t src_va = eh::arg_u32(ctx, base, 3);
  const uint32_t src_bytes = eh::arg_u32(ctx, base, 4);
  const uint32_t count = std::min(src_bytes / 2u, max_bytes);
  for (uint32_t i = 0; i < count; ++i) {
    uint16_t ch = eh::g_ld16(base, src_va + i * 2u);
    eh::g_st8(base, dst_va + i, ch < 256u ? static_cast<uint8_t>(ch) : static_cast<uint8_t>('?'));
  }
  if (written_va) eh::g_st32(base, written_va, count);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(RtlUnicodeStringToAnsiString) {
  const uint32_t dst_va = eh::arg_u32(ctx, base, 0);
  const uint32_t src_va = eh::arg_u32(ctx, base, 1);
  const bool alloc = eh::arg_u32(ctx, base, 2) != 0;
  uint16_t src_bytes = eh::g_ld16(base, src_va + 0);
  uint32_t src_buf = eh::g_ld32(base, src_va + 4);
  uint16_t chars = src_bytes / 2u;
  uint32_t dst_buf = eh::g_ld32(base, dst_va + 4);
  if (alloc) {
    dst_buf = eh::EhKernel::instance().mem().alloc_virtual(0, chars + 1u, 0x1000u, 0x04u);
    eh::g_st16(base, dst_va + 2, static_cast<uint16_t>(chars + 1u));
    eh::g_st32(base, dst_va + 4, dst_buf);
  }
  for (uint16_t i = 0; i < chars; ++i) {
    uint16_t ch = eh::g_ld16(base, src_buf + i * 2u);
    eh::g_st8(base, dst_buf + i, ch < 256u ? static_cast<uint8_t>(ch) : static_cast<uint8_t>('?'));
  }
  eh::g_st8(base, dst_buf + chars, 0);
  eh::g_st16(base, dst_va + 0, chars);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(RtlUpcaseUnicodeChar) {
  uint16_t c = static_cast<uint16_t>(eh::arg_u32(ctx, base, 0));
  if (c >= 'a' && c <= 'z') c = static_cast<uint16_t>(c - 'a' + 'A');
  eh::ret_u32(ctx, c);
}

EH_EXPORT(RtlNtStatusToDosError) {
  uint32_t st = eh::arg_u32(ctx, base, 0);
  switch (st) {
    case eh::kStatusSuccess: eh::ret_u32(ctx, 0u); break;
    case eh::kStatusPending: eh::ret_u32(ctx, eh::kErrorIoPending); break;
    case eh::kStatusTimeout: eh::ret_u32(ctx, 258u ); break;
    case eh::kStatusNoSuchFile:
    case eh::kStatusObjectNameNotFound: eh::ret_u32(ctx, eh::kErrorFileNotFound); break;
    case eh::kStatusObjectPathNotFound: eh::ret_u32(ctx, 3u ); break;
    case eh::kStatusAccessDenied: eh::ret_u32(ctx, eh::kErrorAccessDenied); break;
    case eh::kStatusInvalidHandle: eh::ret_u32(ctx, eh::kErrorInvalidHandle); break;
    case eh::kStatusInvalidParameter: eh::ret_u32(ctx, 87u ); break;
    case eh::kStatusNoMoreFiles: eh::ret_u32(ctx, eh::kErrorNoMoreFiles); break;
    case eh::kStatusEndOfFile: eh::ret_u32(ctx, 38u ); break;
    case eh::kStatusBufferTooSmall: eh::ret_u32(ctx, 122u ); break;
    case 0x80000005u : eh::ret_u32(ctx, 234u ); break;
    case 0xC0000035u : eh::ret_u32(ctx, 183u ); break;
    case 0xC0000043u : eh::ret_u32(ctx, 32u ); break;
    case 0xC0000120u : eh::ret_u32(ctx, 995u ); break;
    case 0xC0000017u :
    case eh::kStatusInsufficientResources: eh::ret_u32(ctx, 8u ); break;
    case eh::kStatusNotImplemented:
    case 0xC00000BBu : eh::ret_u32(ctx, 50u ); break;
    case 0xC0000101u : eh::ret_u32(ctx, 145u ); break;
    default: eh::ret_u32(ctx, eh::kErrorFunctionFailed); break;
  }
}

EH_EXPORT(RtlTimeToTimeFields) {
  const uint32_t time_va = eh::arg_u32(ctx, base, 0);
  const uint32_t fields_va = eh::arg_u32(ctx, base, 1);
  if (time_va && fields_va) {
    uint64_t ft = eh::g_ld64(base, time_va);
    time_t secs = static_cast<time_t>((ft / 10000000ull) - 11644473600ull);
    struct tm t{};
    gmtime_r(&secs, &t);
    eh::g_st16(base, fields_va + 0, static_cast<uint16_t>(t.tm_year + 1900));
    eh::g_st16(base, fields_va + 2, static_cast<uint16_t>(t.tm_mon + 1));
    eh::g_st16(base, fields_va + 4, static_cast<uint16_t>(t.tm_mday));
    eh::g_st16(base, fields_va + 6, static_cast<uint16_t>(t.tm_hour));
    eh::g_st16(base, fields_va + 8, static_cast<uint16_t>(t.tm_min));
    eh::g_st16(base, fields_va + 10, static_cast<uint16_t>(t.tm_sec));
    eh::g_st16(base, fields_va + 12, static_cast<uint16_t>((ft / 10000ull) % 1000ull));
    eh::g_st16(base, fields_va + 14, static_cast<uint16_t>(t.tm_wday));
  }
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(RtlTimeFieldsToTime) {
  const uint32_t fields_va = eh::arg_u32(ctx, base, 0);
  const uint32_t time_va = eh::arg_u32(ctx, base, 1);
  if (fields_va && time_va) {
    struct tm t{};
    t.tm_year = eh::g_ld16(base, fields_va + 0) - 1900;
    t.tm_mon = eh::g_ld16(base, fields_va + 2) - 1;
    t.tm_mday = eh::g_ld16(base, fields_va + 4);
    t.tm_hour = eh::g_ld16(base, fields_va + 6);
    t.tm_min = eh::g_ld16(base, fields_va + 8);
    t.tm_sec = eh::g_ld16(base, fields_va + 10);
    time_t secs = timegm(&t);
    uint64_t ms = eh::g_ld16(base, fields_va + 12);
    uint64_t ft = (static_cast<uint64_t>(secs) + 11644473600ull) * 10000000ull + ms * 10000ull;
    eh::g_st64(base, time_va, ft);
  }
  eh::ret_u32(ctx, 1);
}

EH_EXPORT(RtlImageXexHeaderField) {
  const uint32_t hdr_va = eh::arg_u32(ctx, base, 0);
  const uint32_t key = eh::arg_u32(ctx, base, 1);
  auto& k = eh::EhKernel::instance();
  uint32_t val = 0;
  if (eh::eh_xex_find_opt_header(k.xex().patched_header, key, &val)) {
    uint32_t ret = 0;
    if ((key & 0xFFu) == 0x00u) {
      ret = val;
    } else if ((key & 0xFFu) == 0x01u) {
      uint32_t hdr_base = eh::g_ld32(base, k.xex_module_handle_addr.load() + 0x58);
      uint32_t base_use = hdr_va ? hdr_va : hdr_base;
      uint32_t count = eh::g_ld32(base, base_use + 20);
      for (uint32_t i = 0; i < count; ++i) {
        if (eh::g_ld32(base, base_use + 24 + i * 8) == key) {
          ret = base_use + 28 + i * 8;
          break;
        }
      }
    } else {
      uint32_t hdr_base = eh::g_ld32(base, k.xex_module_handle_addr.load() + 0x58);
      ret = (hdr_va ? hdr_va : hdr_base) + val;
    }
    eh::ret_u32(ctx, ret);
    return;
  }
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(RtlCaptureContext) { eh::EhKernel::instance().note_stubbed_syscall("RtlCaptureContext"); eh::ret_u32(ctx, 0); }
EH_EXPORT(RtlUnwind) { eh::EhKernel::instance().note_stubbed_syscall("RtlUnwind"); eh::ret_u32(ctx, 0); }
EH_EXPORT(RtlRaiseException) {
  const uint32_t rec_va = eh::arg_u32(ctx, base, 0);
  const uint32_t code = rec_va ? eh::g_ld32(base, rec_va + 0) : 0u;
  const uint32_t flags = rec_va ? eh::g_ld32(base, rec_va + 4) : 0u;
  const uint32_t addr = rec_va ? eh::g_ld32(base, rec_va + 12) : 0u;
  const uint32_t nparams = rec_va ? eh::g_ld32(base, rec_va + 16) : 0u;
  if (code == 0x406D1388u) {
    eh::ret_u32(ctx, 0);
    return;
  }
  eh::EhKernel::instance().note_stubbed_syscall("RtlRaiseException");
  std::fprintf(stderr,
               "[EH-EXN] RtlRaiseException code=0x%08X flags=0x%08X addr=0x%08X nparams=%u LR=0x%08X rec=0x%08X tid=0x%08X\n",
               code, flags, addr, nparams, static_cast<uint32_t>(ctx.lr), rec_va,
               eh::current_thread().thread_id);
  eh::ret_u32(ctx, 0);
}
EH_EXPORT(__C_specific_handler) { eh::ret_u32(ctx, 1); }

namespace {
int eh_format_ppc_vsnprintf(uint8_t* base, char* out, size_t cap, const char* fmt,
                            const PPCContext& ctx, int first_var_reg, uint32_t va_list_va,
                            bool use_va_list) {
  if (!out || cap == 0 || !fmt) return 0;
  size_t pos = 0;
  int arg_idx = 0;
  auto next_u32 = [&]() -> uint32_t {
    if (use_va_list) {
      uint32_t v = eh::g_ld32(base, va_list_va + static_cast<uint32_t>(arg_idx) * 8u + 4u);
      ++arg_idx;
      return v;
    }
    return eh::arg_u32(ctx, base, first_var_reg + arg_idx++);
  };
  auto push_str = [&](const char* s) {
    if (!s) s = "(null)";
    while (*s && pos + 1 < cap) out[pos++] = *s++;
  };
  for (const char* p = fmt; *p && pos + 1 < cap; ++p) {
    if (*p != '%') {
      out[pos++] = *p;
      continue;
    }
    ++p;
    while (*p == '-' || *p == '+' || *p == ' ' || *p == '#' || *p == '0') ++p;
    while (*p >= '0' && *p <= '9') ++p;
    if (*p == '.') {
      ++p;
      while (*p >= '0' && *p <= '9') ++p;
    }
    while (*p == 'l' || *p == 'h' || *p == 'z' || *p == 'I') ++p;
    char tmp[64];
    switch (*p) {
      case '%': out[pos++] = '%'; break;
      case 's': {
        uint32_t s_va = next_u32();
        push_str(s_va ? reinterpret_cast<const char*>(eh::guest_ptr(base, s_va)) : "(null)");
        break;
      }
      case 'd':
      case 'i': std::snprintf(tmp, sizeof(tmp), "%d", static_cast<int32_t>(next_u32())); push_str(tmp); break;
      case 'u': std::snprintf(tmp, sizeof(tmp), "%u", next_u32()); push_str(tmp); break;
      case 'x': std::snprintf(tmp, sizeof(tmp), "%x", next_u32()); push_str(tmp); break;
      case 'X':
      case 'p': std::snprintf(tmp, sizeof(tmp), "%X", next_u32()); push_str(tmp); break;
      case 'c': out[pos++] = static_cast<char>(next_u32() & 0xFFu); break;
      default: out[pos++] = *p; break;
    }
  }
  out[pos] = '\0';
  return static_cast<int>(pos);
}
}

EH_EXPORT(_snprintf) {
  char* dst = reinterpret_cast<char*>(eh::guest_ptr(base, eh::arg_u32(ctx, base, 0)));
  uint32_t cap = eh::arg_u32(ctx, base, 1);
  const char* fmt = reinterpret_cast<const char*>(eh::guest_ptr(base, eh::arg_u32(ctx, base, 2)));
  eh::ret_u32(ctx, static_cast<uint32_t>(eh_format_ppc_vsnprintf(base, dst, cap, fmt, ctx, 3, 0, false)));
}
EH_EXPORT(_vsnprintf) {
  char* dst = reinterpret_cast<char*>(eh::guest_ptr(base, eh::arg_u32(ctx, base, 0)));
  uint32_t cap = eh::arg_u32(ctx, base, 1);
  const char* fmt = reinterpret_cast<const char*>(eh::guest_ptr(base, eh::arg_u32(ctx, base, 2)));
  uint32_t vl = eh::arg_u32(ctx, base, 3);
  eh::ret_u32(ctx, static_cast<uint32_t>(eh_format_ppc_vsnprintf(base, dst, cap, fmt, ctx, 0, vl, true)));
}
EH_EXPORT(sprintf) {
  char* dst = reinterpret_cast<char*>(eh::guest_ptr(base, eh::arg_u32(ctx, base, 0)));
  const char* fmt = reinterpret_cast<const char*>(eh::guest_ptr(base, eh::arg_u32(ctx, base, 1)));
  eh::ret_u32(ctx, static_cast<uint32_t>(eh_format_ppc_vsnprintf(base, dst, 4096, fmt, ctx, 2, 0, false)));
}
EH_EXPORT(vsprintf) {
  char* dst = reinterpret_cast<char*>(eh::guest_ptr(base, eh::arg_u32(ctx, base, 0)));
  const char* fmt = reinterpret_cast<const char*>(eh::guest_ptr(base, eh::arg_u32(ctx, base, 1)));
  uint32_t vl = eh::arg_u32(ctx, base, 2);
  eh::ret_u32(ctx, static_cast<uint32_t>(eh_format_ppc_vsnprintf(base, dst, 4096, fmt, ctx, 0, vl, true)));
}
EH_EXPORT(vswprintf) {
  eh::EhKernel::instance().note_stubbed_syscall("vswprintf");
  uint32_t dst = eh::arg_u32(ctx, base, 0);
  if (dst) eh::g_st16(base, dst, 0);
  eh::ret_u32(ctx, 0);
}

namespace {
std::mutex g_sha_mu;
std::unordered_map<uint32_t, sha1::SHA1> g_sha1_states;
std::unordered_map<uint32_t, sha256::SHA256> g_sha256_states;
}

EH_EXPORT(XeCryptShaInit) {
  const uint32_t state_va = eh::arg_u32(ctx, base, 0);
  std::lock_guard<std::mutex> lk(g_sha_mu);
  g_sha1_states[state_va].reset();
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(XeCryptShaUpdate) {
  const uint32_t state_va = eh::arg_u32(ctx, base, 0);
  const uint32_t in_va = eh::arg_u32(ctx, base, 1);
  const uint32_t len = eh::arg_u32(ctx, base, 2);
  std::lock_guard<std::mutex> lk(g_sha_mu);
  if (in_va && len) g_sha1_states[state_va].processBytes(eh::guest_ptr(base, in_va), len);
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(XeCryptShaFinal) {
  const uint32_t state_va = eh::arg_u32(ctx, base, 0);
  const uint32_t out_va = eh::arg_u32(ctx, base, 1);
  const uint32_t out_len = eh::arg_u32(ctx, base, 2);
  std::lock_guard<std::mutex> lk(g_sha_mu);
  uint8_t digest[20]{};
  g_sha1_states[state_va].finalize(digest);
  g_sha1_states.erase(state_va);
  if (out_va) {
    uint32_t n = std::min<uint32_t>(out_len ? out_len : 20u, 20u);
    std::memcpy(eh::guest_ptr(base, out_va), digest, n);
  }
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(XeCryptSha) {
  sha1::SHA1 s;
  for (int p = 0; p < 6; p += 2) {
    uint32_t ptr = eh::arg_u32(ctx, base, p);
    uint32_t len = eh::arg_u32(ctx, base, p + 1);
    if (ptr && len) s.processBytes(eh::guest_ptr(base, ptr), len);
  }
  uint8_t digest[20]{};
  s.finalize(digest);
  uint32_t out_va = eh::arg_u32(ctx, base, 6);
  uint32_t out_len = eh::arg_u32(ctx, base, 7);
  if (out_va) {
    std::memcpy(eh::guest_ptr(base, out_va), digest, std::min<uint32_t>(out_len ? out_len : 20u, 20u));
  }
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(XeCryptSha256Init) {
  const uint32_t state_va = eh::arg_u32(ctx, base, 0);
  std::lock_guard<std::mutex> lk(g_sha_mu);
  g_sha256_states[state_va].reset();
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(XeCryptSha256Update) {
  const uint32_t state_va = eh::arg_u32(ctx, base, 0);
  const uint32_t in_va = eh::arg_u32(ctx, base, 1);
  const uint32_t len = eh::arg_u32(ctx, base, 2);
  std::lock_guard<std::mutex> lk(g_sha_mu);
  if (in_va && len) g_sha256_states[state_va].add(eh::guest_ptr(base, in_va), len);
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(XeCryptSha256Final) {
  const uint32_t state_va = eh::arg_u32(ctx, base, 0);
  const uint32_t out_va = eh::arg_u32(ctx, base, 1);
  const uint32_t out_len = eh::arg_u32(ctx, base, 2);
  std::lock_guard<std::mutex> lk(g_sha_mu);
  uint8_t digest[32]{};
  g_sha256_states[state_va].getHash(digest);
  g_sha256_states.erase(state_va);
  if (out_va) {
    std::memcpy(eh::guest_ptr(base, out_va), digest, std::min<uint32_t>(out_len ? out_len : 32u, 32u));
  }
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(XeCryptSha384Init) { eh::EhKernel::instance().note_stubbed_syscall("XeCryptSha384Init"); eh::ret_u32(ctx, 0); }
EH_EXPORT(XeCryptSha384Update) { eh::ret_u32(ctx, 0); }
EH_EXPORT(XeCryptSha384Final) { eh::ret_u32(ctx, 0); }
EH_EXPORT(XeCryptSha512Init) { eh::EhKernel::instance().note_stubbed_syscall("XeCryptSha512Init"); eh::ret_u32(ctx, 0); }
EH_EXPORT(XeCryptSha512Update) { eh::ret_u32(ctx, 0); }
EH_EXPORT(XeCryptSha512Final) { eh::ret_u32(ctx, 0); }

EH_EXPORT(XeKeysGetConsoleID) {
  uint32_t raw_va = eh::arg_u32(ctx, base, 0);
  uint32_t str_va = eh::arg_u32(ctx, base, 1);
  static const uint8_t kId[5] = {0x45, 0x48, 0x33, 0x36, 0x30};
  if (raw_va) std::memcpy(eh::guest_ptr(base, raw_va), kId, 5);
  if (str_va) std::strcpy(reinterpret_cast<char*>(eh::guest_ptr(base, str_va)), "4548333630");
  eh::ret_u32(ctx, 0);
}
EH_EXPORT(XeKeysObscureKey) {
  uint32_t in_va = eh::arg_u32(ctx, base, 0);
  uint32_t out_va = eh::arg_u32(ctx, base, 1);
  if (in_va && out_va) std::memcpy(eh::guest_ptr(base, out_va), eh::guest_ptr(base, in_va), 16);
  eh::ret_u32(ctx, 0);
}
EH_EXPORT(XeKeysAesCbcUsingKey) {
  uint32_t in_va = eh::arg_u32(ctx, base, 1);
  uint32_t len = eh::arg_u32(ctx, base, 2);
  uint32_t out_va = eh::arg_u32(ctx, base, 3);
  if (in_va && out_va && len) std::memcpy(eh::guest_ptr(base, out_va), eh::guest_ptr(base, in_va), len);
  eh::ret_u32(ctx, 0);
}
EH_EXPORT(XeKeysConsolePrivateKeySign) { eh::ret_u32(ctx, 1); }
EH_EXPORT(XeKeysConsoleSignatureVerification) { eh::ret_u32(ctx, 1); }

namespace {
std::mutex g_ldi_mu;
uint32_t g_next_ldi_handle = 0x1000u;
std::unordered_map<uint32_t, std::unique_ptr<eh::EhLzxStream>> g_ldi_streams;
}

EH_EXPORT(LDICreateDecompression) {
  const uint32_t cfg_va = eh::arg_u32(ctx, base, 1);
  const uint32_t handle_out_va = eh::arg_u32(ctx, base, 5);
  uint32_t win_size = cfg_va ? eh::g_ld32(base, cfg_va + 0) : 0x20000u;
  if (win_size < 0x8000u || win_size > 0x200000u) win_size = 0x20000u;

  auto s = std::make_unique<eh::EhLzxStream>();
  if (!s->init(win_size)) {
    eh::ret_u32(ctx, 1u);
    return;
  }
  std::lock_guard<std::mutex> lk(g_ldi_mu);
  uint32_t h = g_next_ldi_handle++;
  g_ldi_streams[h] = std::move(s);
  if (handle_out_va) eh::g_st32(base, handle_out_va, h);
  eh::ret_u32(ctx, 0u);
}

EH_EXPORT(LDIDecompress) {
  const uint32_t handle = eh::arg_u32(ctx, base, 0);
  const uint32_t src_va = eh::arg_u32(ctx, base, 1);
  const uint32_t src_len = eh::arg_u32(ctx, base, 2);
  const uint32_t dst_va = eh::arg_u32(ctx, base, 3);
  const uint32_t dst_len_va = eh::arg_u32(ctx, base, 4);
  const uint32_t dst_len = dst_len_va ? eh::g_ld32(base, dst_len_va) : 0;

  eh::EhLzxStream* stream = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_ldi_mu);
    auto it = g_ldi_streams.find(handle);
    if (it != g_ldi_streams.end()) stream = it->second.get();
  }
  if (!stream || !src_va || !dst_va || dst_len == 0) {
    eh::ret_u32(ctx, 1u);
    return;
  }
  int rc = stream->decompress_chunk(eh::guest_ptr(base, src_va), src_len,
                                    eh::guest_ptr(base, dst_va), dst_len);
  eh::eh_mark_phys_dirty_range(eh::eh_fold_ea(dst_va), dst_len);
  eh::ret_u32(ctx, rc == 0 ? 0u : 1u);
}

EH_EXPORT(LDIDestroyDecompression) {
  const uint32_t handle = eh::arg_u32(ctx, base, 0);
  std::lock_guard<std::mutex> lk(g_ldi_mu);
  g_ldi_streams.erase(handle);
  eh::ret_u32(ctx, 0u);
}

EH_EXPORT(DbgBreakPoint) {
  eh::EhKernel::instance().note_stubbed_syscall("DbgBreakPoint");
}
EH_EXPORT(DbgPrint) {
  eh::ret_u32(ctx, 0);
}
EH_EXPORT(EtxProducerRegister) { eh::ret_u32(ctx, 0); }
EH_EXPORT(EtxProducerUnregister) { eh::ret_u32(ctx, 0); }
EH_EXPORT(EtxProducerLog) { eh::ret_u32(ctx, 0); }
EH_EXPORT(HalReturnToFirmware) {
  eh::EhKernel::instance().shutdown();
  eh::ret_u32(ctx, 0);
}
EH_EXPORT(PsCamDeviceRequest) { eh::ret_u32(ctx, eh::kStatusUnsuccessful); }
EH_EXPORT(ExRegisterTitleTerminateNotification) { eh::ret_u32(ctx, 0); }

EH_EXPORT(ExGetXConfigSetting) {
  const uint16_t category = static_cast<uint16_t>(eh::arg_u32(ctx, base, 0));
  const uint16_t setting = static_cast<uint16_t>(eh::arg_u32(ctx, base, 1));
  const uint32_t buf_va = eh::arg_u32(ctx, base, 2);
  const uint16_t buf_sz = static_cast<uint16_t>(eh::arg_u32(ctx, base, 3));
  const uint32_t req_va = eh::arg_u32(ctx, base, 4);

  uint32_t val = 0;
  uint16_t sz = 4;
  if (category == 3 && setting == 9) {
    val = 1;
  } else if (category == 3 && setting == 14) {
    val = 103;
  } else if (category == 3 && setting == 1) {
    val = 0;
  } else if (category == 3 && setting == 15) {
    val = 0;
  } else if (category == 1 && setting == 1) {
    val = 0x00001000u;
  }
  if (req_va) eh::g_st16(base, req_va, sz);
  if (buf_va && buf_sz >= 4) {
    eh::g_st32(base, buf_va, val);
  } else if (buf_va && buf_sz > 0) {
    std::memset(eh::guest_ptr(base, buf_va), 0, buf_sz);
  }
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(_snwprintf) {
  const uint32_t dst_va = eh::arg_u32(ctx, base, 0);
  const uint32_t cap = eh::arg_u32(ctx, base, 1);
  if (dst_va && cap > 0) eh::g_st16(base, dst_va, 0);
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(RtlCopyString) {
  const uint32_t dst_va = eh::arg_u32(ctx, base, 0);
  const uint32_t src_va = eh::arg_u32(ctx, base, 1);
  if (dst_va) {
    if (!src_va) {
      eh::g_st16(base, dst_va + 0, 0);
    } else {
      uint16_t src_len = eh::g_ld16(base, src_va + 0);
      uint32_t src_buf = eh::g_ld32(base, src_va + 4);
      uint16_t dst_max = eh::g_ld16(base, dst_va + 2);
      uint32_t dst_buf = eh::g_ld32(base, dst_va + 4);
      uint16_t n = std::min(src_len, dst_max);
      if (n && src_buf && dst_buf) {
        std::memcpy(eh::guest_ptr(base, dst_buf), eh::guest_ptr(base, src_buf), n);
      }
      eh::g_st16(base, dst_va + 0, n);
    }
  }
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(RtlDowncaseUnicodeChar) {
  uint16_t c = static_cast<uint16_t>(eh::arg_u32(ctx, base, 0));
  if (c >= 'A' && c <= 'Z') c = static_cast<uint16_t>(c + ('a' - 'A'));
  eh::ret_u32(ctx, c);
}

EH_EXPORT(XeCryptRandom) {
  const uint32_t buf_va = eh::arg_u32(ctx, base, 0);
  const uint32_t len = eh::arg_u32(ctx, base, 1);
  static uint32_t rng = 0x2468ACE1u;
  for (uint32_t i = 0; i < len; ++i) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    eh::g_st8(base, buf_va + i, static_cast<uint8_t>(rng & 0xFFu));
  }
  eh::ret_u32(ctx, 0);
}
