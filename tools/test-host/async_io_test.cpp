#include <eh_gpu_frontend.hpp>
#include <eh_kernel.hpp>
#include <eh_xma_decoder.hpp>
#include <rex/chrono/clock.h>
#include <rex/ppc/context.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

extern "C" {
void __imp__NtOpenFile(PPCContext& ctx, uint8_t* base);
void __imp__NtReadFile(PPCContext& ctx, uint8_t* base);
void __imp__NtReadFileScatter(PPCContext& ctx, uint8_t* base);
void __imp__NtCancelIoFile(PPCContext& ctx, uint8_t* base);
void __imp__NtSetInformationFile(PPCContext& ctx, uint8_t* base);
void __imp__NtCreateIoCompletion(PPCContext& ctx, uint8_t* base);
void __imp__NtRemoveIoCompletion(PPCContext& ctx, uint8_t* base);
void __imp__NtCreateEvent(PPCContext& ctx, uint8_t* base);
void __imp__NtSetEvent(PPCContext& ctx, uint8_t* base);
void __imp__NtClearEvent(PPCContext& ctx, uint8_t* base);
void __imp__NtCreateTimer(PPCContext& ctx, uint8_t* base);
void __imp__NtSetTimerEx(PPCContext& ctx, uint8_t* base);
void __imp__NtCancelTimer(PPCContext& ctx, uint8_t* base);
void __imp__KeInitializeDpc(PPCContext& ctx, uint8_t* base);
void __imp__KeSetTimer(PPCContext& ctx, uint8_t* base);
void __imp__KeCancelTimer(PPCContext& ctx, uint8_t* base);
void __imp__NtWaitForSingleObjectEx(PPCContext& ctx, uint8_t* base);
void __imp__NtWaitForMultipleObjectsEx(PPCContext& ctx, uint8_t* base);
void __imp__KeDelayExecutionThread(PPCContext& ctx, uint8_t* base);
void __imp__NtClose(PPCContext& ctx, uint8_t* base);
void __imp__RtlNtStatusToDosError(PPCContext& ctx, uint8_t* base);
void __imp__InterlockedPopEntrySList(PPCContext& ctx, uint8_t* base);
void __imp__InterlockedFlushSList(PPCContext& ctx, uint8_t* base);
}

namespace eh {
void eh_poll_timers();
int eh_load_xex2_with_patch(const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t[16],
                            uint8_t*, uint8_t*, EhLoadedXex*) {
  return -1;
}
std::string xmsg_counts_json() { return ""; }

EhXmaEngine::~EhXmaEngine() = default;
void EhXmaEngine::reset_context(uint32_t) noexcept {}
void EhXmaEngine::lock_context(uint32_t) noexcept {}
void EhXmaEngine::kick_context(uint8_t*, uint32_t, uint32_t) noexcept {}
uint64_t xma_error_status_sets(uint32_t) noexcept { return 0; }
uint64_t xma_kicks_output_full() noexcept { return 0; }
uint64_t xma_kicks_starved() noexcept { return 0; }
uint64_t xma_loop_wraps() noexcept { return 0; }
uint64_t xma_decoder_creates() noexcept { return 0; }
uint32_t xma_take_active_contexts() noexcept { return 0; }
uint32_t xma_peek_active_contexts() noexcept { return 0; }
void xma_publish_guest_memory(uint8_t*, uint32_t) noexcept {}
}

namespace mock_vfs {

struct Gate {
  std::mutex mu;
  std::condition_variable cv;
  bool blocked = false;
  uint32_t entered = 0;

  void arm() {
    std::lock_guard<std::mutex> lk(mu);
    blocked = true;
    entered = 0;
  }
  void release() {
    {
      std::lock_guard<std::mutex> lk(mu);
      blocked = false;
    }
    cv.notify_all();
  }
  void wait_until_entered(uint32_t count) {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait_for(lk, std::chrono::seconds(2), [&] { return entered >= count; });
  }
  void pass() {
    std::unique_lock<std::mutex> lk(mu);
    ++entered;
    cv.notify_all();
    cv.wait(lk, [&] { return !blocked; });
  }
};

Gate g_gate;
std::atomic<uint32_t> g_max_chunk{0xFFFFFFFFu};
std::atomic<uint32_t> g_pread_calls{0};
constexpr uint64_t kMockFileSize = 65536ull;

inline uint8_t pattern_byte(uint64_t offset) noexcept {
  return static_cast<uint8_t>(((offset * 37ull) ^ (offset >> 4) ^ 0xA5ull) & 0xFFull);
}

}

extern "C" {
int32_t eh_host_vfs_open(const char* , uint32_t , uint64_t* out_size, int32_t* out_is_dir) {
  if (out_size) *out_size = mock_vfs::kMockFileSize;
  if (out_is_dir) *out_is_dir = 0;
  return 1;
}
int32_t eh_host_vfs_stat(const char* , uint64_t* out_size, int32_t* out_is_dir) {
  if (out_size) *out_size = mock_vfs::kMockFileSize;
  if (out_is_dir) *out_is_dir = 0;
  return 0;
}
int32_t eh_host_vfs_pread(const char* path, uint64_t offset, uint8_t* dst, uint32_t len) {
  mock_vfs::g_pread_calls.fetch_add(1, std::memory_order_relaxed);
  if (path && std::strstr(path, "gated") != nullptr) {
    mock_vfs::g_gate.pass();
  }
  if (offset >= mock_vfs::kMockFileSize) return 0;
  uint32_t avail = static_cast<uint32_t>(std::min<uint64_t>(len, mock_vfs::kMockFileSize - offset));
  const uint32_t cap = mock_vfs::g_max_chunk.load(std::memory_order_acquire);
  if (avail > cap) avail = cap;
  for (uint32_t i = 0; i < avail; ++i) {
    dst[i] = mock_vfs::pattern_byte(offset + i);
  }
  return static_cast<int32_t>(avail);
}
int32_t eh_host_vfs_pwrite(const char*, uint64_t, const uint8_t*, uint32_t len) {
  return static_cast<int32_t>(len);
}
int32_t eh_host_vfs_readdir(const char*, const char*, char*, uint32_t) { return 0; }
void eh_host_vfs_close(int32_t) {}
int32_t eh_host_vfs_flush(const char*) { return 0; }
int32_t eh_host_vfs_truncate(const char*, uint64_t) { return 0; }
int32_t eh_host_vfs_delete(const char*, int32_t) { return 0; }
int32_t eh_host_vfs_rename(const char*, const char*, int32_t) { return 0; }
void eh_host_gpu_on_pm4_batch(const uint32_t*, uint32_t) {}
void eh_host_gpu_on_swap(uint32_t, uint32_t, uint32_t, uint64_t) {}
void eh_host_audio_submit_frame(const uint8_t*, uint32_t) {}
void eh_host_input_poll(uint32_t, uint16_t*, uint8_t*, uint8_t*, int16_t*, int16_t*, int16_t*, int16_t*) {}
}

namespace {

constexpr uint32_t kGuestCodeBase = 0x82000000u;
constexpr uint32_t kApcRoutineVa = 0x82001000u;
constexpr uint32_t kTimerApcRoutineVa = 0x82001100u;
constexpr uint32_t kTimerDpcRoutineVa = 0x82001200u;

std::atomic<uint32_t> g_apc_calls{0};
std::atomic<uint32_t> g_apc_tid{0};
std::atomic<uint32_t> g_apc_arg1{0};
std::atomic<uint32_t> g_apc_arg2{0};
std::atomic<uint32_t> g_apc_seen_iosb_status{0xDEADBEEFu};
std::atomic<uint32_t> g_apc_seen_iosb_info{0};

std::atomic<uint32_t> g_timer_apc_calls{0};
std::atomic<uint32_t> g_timer_apc_tid{0};
std::atomic<uint32_t> g_timer_apc_arg{0};

std::atomic<uint32_t> g_timer_dpc_calls{0};
std::atomic<uint32_t> g_timer_dpc_va{0};
std::atomic<uint32_t> g_timer_dpc_ctx{0};

void synthetic_apc_guest_fn(PPCContext& ctx, uint8_t* base) {
  g_apc_tid.store(eh::current_thread().thread_id, std::memory_order_relaxed);
  g_apc_arg1.store(ctx.r3.u32, std::memory_order_relaxed);
  g_apc_arg2.store(ctx.r4.u32, std::memory_order_relaxed);
  if (ctx.r4.u32 >= 0x10000u) {
    g_apc_seen_iosb_status.store(eh::g_ld32(base, ctx.r4.u32 + 0u), std::memory_order_relaxed);
    g_apc_seen_iosb_info.store(eh::g_ld32(base, ctx.r4.u32 + 4u), std::memory_order_relaxed);
  }
  g_apc_calls.fetch_add(1, std::memory_order_release);
}

void synthetic_timer_apc_fn(PPCContext& ctx, uint8_t*) {
  g_timer_apc_tid.store(eh::current_thread().thread_id, std::memory_order_relaxed);
  g_timer_apc_arg.store(ctx.r3.u32, std::memory_order_relaxed);
  g_timer_apc_calls.fetch_add(1, std::memory_order_release);
}

void synthetic_timer_dpc_fn(PPCContext& ctx, uint8_t*) {
  g_timer_dpc_va.store(ctx.r3.u32, std::memory_order_relaxed);
  g_timer_dpc_ctx.store(ctx.r4.u32, std::memory_order_relaxed);
  g_timer_dpc_calls.fetch_add(1, std::memory_order_release);
}

const PPCFuncMapping kTestMappings[] = {
    {kApcRoutineVa, &synthetic_apc_guest_fn},
    {kTimerApcRoutineVa, &synthetic_timer_apc_fn},
    {kTimerDpcRoutineVa, &synthetic_timer_dpc_fn},
    {0, nullptr},
};

uint32_t call_sys(void (*fn)(PPCContext&, uint8_t*), uint32_t r3 = 0, uint32_t r4 = 0,
                  uint32_t r5 = 0, uint32_t r6 = 0, uint32_t r7 = 0, uint32_t r8 = 0,
                  uint32_t r9 = 0, uint32_t r10 = 0) {
  PPCContext ctx{};
  ctx.r3.u64 = r3;
  ctx.r4.u64 = r4;
  ctx.r5.u64 = r5;
  ctx.r6.u64 = r6;
  ctx.r7.u64 = r7;
  ctx.r8.u64 = r8;
  ctx.r9.u64 = r9;
  ctx.r10.u64 = r10;
  fn(ctx, nullptr);
  return ctx.r3.u32;
}

uint32_t make_oa(uint32_t scratch, const char* path) {
  const uint32_t str_va = scratch + 0x40u;
  const uint32_t ansi_va = scratch + 0x20u;
  const uint32_t oa_va = scratch;
  const uint16_t len = static_cast<uint16_t>(std::strlen(path));
  std::memcpy(eh::guest_ptr(nullptr, str_va), path, len + 1);
  eh::g_st16(nullptr, ansi_va + 0u, len);
  eh::g_st16(nullptr, ansi_va + 2u, len + 1);
  eh::g_st32(nullptr, ansi_va + 4u, str_va);
  eh::g_st32(nullptr, oa_va + 0u, 0u);
  eh::g_st32(nullptr, oa_va + 4u, ansi_va);
  eh::g_st32(nullptr, oa_va + 8u, 0u);
  return oa_va;
}

uint32_t open_file(uint32_t scratch, const char* path, uint32_t open_opts) {
  const uint32_t oa_va = make_oa(scratch, path);
  const uint32_t h_out = scratch + 0x100u;
  const uint32_t iosb_va = scratch + 0x110u;
  eh::g_st32(nullptr, h_out, 0u);
  const uint32_t st = call_sys(&__imp__NtOpenFile, h_out, 0x80000000u, oa_va, iosb_va, 7u, open_opts);
  return st == eh::kStatusSuccess ? eh::g_ld32(nullptr, h_out) : 0u;
}

uint32_t create_event(uint32_t scratch, uint32_t event_type, uint32_t initial_state) {
  const uint32_t h_out = scratch;
  eh::g_st32(nullptr, h_out, 0u);
  call_sys(&__imp__NtCreateEvent, h_out, 0u, event_type, initial_state);
  return eh::g_ld32(nullptr, h_out);
}

uint32_t create_timer(uint32_t scratch, uint32_t timer_type) {
  const uint32_t h_out = scratch;
  eh::g_st32(nullptr, h_out, 0u);
  call_sys(&__imp__NtCreateTimer, h_out, 0u, timer_type);
  return eh::g_ld32(nullptr, h_out);
}

bool check_pattern(uint32_t buf_va, uint64_t offset, uint32_t len) {
  const uint8_t* p = eh::guest_ptr(nullptr, buf_va);
  for (uint32_t i = 0; i < len; ++i) {
    if (p[i] != mock_vfs::pattern_byte(offset + i)) return false;
  }
  return true;
}

}

int main() {
  auto& k = eh::EhKernel::instance();
  eh::EhLoadedXex fake_xex{};
  fake_xex.base_address = kGuestCodeBase;
  fake_xex.image_size = 0x10000u;
  fake_xex.entry_point = kApcRoutineVa;
  k.init(fake_xex, nullptr);
  k.register_module_functions(kTestMappings, kGuestCodeBase, 0x10000u, kGuestCodeBase, 0x10000u);

  const uint32_t stack_va = k.mem().alloc_stack(0x40000u);
  eh::init_guest_thread_structures(stack_va, 0x40000u, 0xF8001000u);
  const uint32_t main_tid = eh::current_thread().thread_id;

  const uint32_t mem_va = k.mem().alloc_virtual(0, 0x100000u, 0x1000u, 0x04u);
  const uint32_t scratch = mem_va;
  const uint32_t iosb_va = mem_va + 0x1000u;
  const uint32_t off_va = mem_va + 0x1020u;
  const uint32_t to_va = mem_va + 0x1040u;
  const uint32_t buf_va = mem_va + 0x10000u;

  bool all_ok = true;
  auto check = [&](const char* name, bool cond) {
    std::printf("  [%s] %s\n", cond ? "PASS" : "FAIL", name);
    if (!cond) all_ok = false;
  };

  {
    const uint32_t fh_async = open_file(scratch, "game:\\gated_async.bin", 0x48u );
    const uint32_t fh_sync = open_file(scratch, "game:\\plain_sync.bin", 0x20u );
    const uint32_t ev_h = create_event(scratch + 0x200u, 0u , 1u );
    check("case1_handles_valid", fh_async != 0 && fh_sync != 0 && ev_h != 0);

    eh::g_st64(nullptr, off_va, 128ull);
    std::memset(eh::guest_ptr(nullptr, buf_va), 0xCC, 2048u);
    const uint32_t st_sync = call_sys(&__imp__NtReadFile, fh_sync, 0u, 0u, 0u, iosb_va, buf_va, 2048u, off_va);
    check("case1_sync_returns_success",
          st_sync == eh::kStatusSuccess && eh::g_ld32(nullptr, iosb_va + 0u) == eh::kStatusSuccess &&
              eh::g_ld32(nullptr, iosb_va + 4u) == 2048u && check_pattern(buf_va, 128ull, 2048u));

    mock_vfs::g_gate.arm();
    eh::g_st64(nullptr, off_va, 512ull);
    std::memset(eh::guest_ptr(nullptr, buf_va), 0xDD, 4096u);
    const uint32_t st_async = call_sys(&__imp__NtReadFile, fh_async, ev_h, 0u, 0u, iosb_va, buf_va, 4096u, off_va);
    eh::g_st64(nullptr, to_va, 0ull);
    const uint32_t w_ev_before = call_sys(&__imp__NtWaitForSingleObjectEx, ev_h, 0u, 0u, to_va);
    const uint32_t w_fh_before = call_sys(&__imp__NtWaitForSingleObjectEx, fh_async, 0u, 0u, to_va);
    const uint32_t iosb_st_before = eh::g_ld32(nullptr, iosb_va + 0u);
    const uint32_t iosb_info_before = eh::g_ld32(nullptr, iosb_va + 4u);

    check("case1_async_returns_pending", st_async == eh::kStatusPending);
    check("case1_iosb_pending_before_complete",
          iosb_st_before == eh::kStatusPending && iosb_info_before == 0u);
    check("case1_event_and_file_reset_before_complete",
          w_ev_before == eh::kStatusTimeout && w_fh_before == eh::kStatusTimeout);

    std::thread releaser([] {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      mock_vfs::g_gate.release();
    });
    eh::g_st64(nullptr, to_va, static_cast<uint64_t>(-5000000ll));
    const uint32_t w_ev_after = call_sys(&__imp__NtWaitForSingleObjectEx, ev_h, 0u, 0u, to_va);
    const uint32_t iosb_st_after = eh::g_ld32(nullptr, iosb_va + 0u);
    const uint32_t iosb_info_after = eh::g_ld32(nullptr, iosb_va + 4u);
    eh::g_st64(nullptr, to_va, 0ull);
    const uint32_t w_fh_after = call_sys(&__imp__NtWaitForSingleObjectEx, fh_async, 0u, 0u, to_va);
    releaser.join();

    check("case1_event_wait_woke_with_iosb_and_data",
          w_ev_after == eh::kStatusSuccess && iosb_st_after == eh::kStatusSuccess &&
              iosb_info_after == 4096u && check_pattern(buf_va, 512ull, 4096u));
    check("case1_file_handle_signaled_on_complete", w_fh_after == eh::kStatusSuccess);

    mock_vfs::g_gate.arm();
    eh::g_st64(nullptr, off_va, 2048ull);
    std::memset(eh::guest_ptr(nullptr, buf_va), 0xEE, 1024u);
    const uint32_t st_fwait = call_sys(&__imp__NtReadFile, fh_async, 0u, 0u, 0u, iosb_va, buf_va, 1024u, off_va);
    std::thread releaser2([] {
      std::this_thread::sleep_for(std::chrono::milliseconds(12));
      mock_vfs::g_gate.release();
    });
    eh::g_st64(nullptr, to_va, static_cast<uint64_t>(-5000000ll));
    const uint32_t w_fh_direct = call_sys(&__imp__NtWaitForSingleObjectEx, fh_async, 0u, 0u, to_va);
    releaser2.join();
    check("case1_direct_file_handle_wait",
          st_fwait == eh::kStatusPending && w_fh_direct == eh::kStatusSuccess &&
              eh::g_ld32(nullptr, iosb_va + 4u) == 1024u && check_pattern(buf_va, 2048ull, 1024u));

    call_sys(&__imp__NtClose, fh_async);
    call_sys(&__imp__NtClose, fh_sync);
    call_sys(&__imp__NtClose, ev_h);
  }

  {
    g_apc_calls.store(0);
    g_apc_tid.store(0);
    g_apc_arg1.store(0);
    g_apc_arg2.store(0);
    g_apc_seen_iosb_status.store(0xDEADBEEFu);
    g_apc_seen_iosb_info.store(0);

    const uint32_t fh = open_file(scratch, "game:\\gated_apc.bin", 0x48u);
    mock_vfs::g_gate.arm();
    eh::g_st64(nullptr, off_va, 4096ull);
    std::memset(eh::guest_ptr(nullptr, buf_va), 0x11, 1024u);
    const uint32_t st =
        call_sys(&__imp__NtReadFile, fh, 0u, kApcRoutineVa, 0xCAFEBABEu, iosb_va, buf_va, 1024u, off_va);
    check("case2_not_run_inline", st == eh::kStatusPending && g_apc_calls.load() == 0u);

    mock_vfs::g_gate.release();
    eh::g_st64(nullptr, to_va, static_cast<uint64_t>(-5000000ll));
    const uint32_t w_non_alert = call_sys(&__imp__NtWaitForSingleObjectEx, fh, 0u, 0u , to_va);
    check("case2_not_run_on_worker_or_nonalertable",
          w_non_alert == eh::kStatusSuccess && g_apc_calls.load() == 0u);

    eh::g_st64(nullptr, to_va, static_cast<uint64_t>(-500000ll));
    const uint32_t st_alert = call_sys(&__imp__KeDelayExecutionThread, 0u, 1u , to_va);
    check("case2_apc_delivered_on_issuing_thread",
          st_alert == eh::kStatusUserApc && g_apc_calls.load() == 1u && g_apc_tid.load() == main_tid &&
              g_apc_arg1.load() == 0xCAFEBABEu && g_apc_arg2.load() == iosb_va &&
              g_apc_seen_iosb_status.load() == eh::kStatusSuccess && g_apc_seen_iosb_info.load() == 1024u);

    call_sys(&__imp__NtClose, fh);
  }

  {
    const uint32_t iocp_out = scratch + 0x220u;
    call_sys(&__imp__NtCreateIoCompletion, iocp_out, 0u, 0u, 1u);
    const uint32_t iocp_h = eh::g_ld32(nullptr, iocp_out);
    const uint32_t fh = open_file(scratch, "game:\\gated_iocp.bin", 0x48u);

    const uint32_t comp_info_va = scratch + 0x240u;
    eh::g_st32(nullptr, comp_info_va + 0u, iocp_h);
    eh::g_st32(nullptr, comp_info_va + 4u, 0x77770001u);
    call_sys(&__imp__NtSetInformationFile, fh, iosb_va, comp_info_va, 8u, 30u );

    const uint32_t key_out = scratch + 0x260u;
    const uint32_t apc_out = scratch + 0x264u;
    const uint32_t rem_iosb = scratch + 0x270u;
    const uint64_t abs_to = rex::chrono::Clock::QueryGuestSystemTime() + 200000ull;
    eh::g_st64(nullptr, to_va, abs_to);
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t st_to = call_sys(&__imp__NtRemoveIoCompletion, iocp_h, key_out, apc_out, rem_iosb, to_va);
    const auto dt_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check("case3_iocp_abs_timeout_waits", st_to == eh::kStatusTimeout && dt_ms >= 14);

    mock_vfs::g_gate.arm();
    eh::g_st64(nullptr, off_va, 8192ull);
    const uint32_t st_rd = call_sys(&__imp__NtReadFile, fh, 0u, 0u, 0x12345678u, iosb_va, buf_va, 2048u, off_va);
    std::thread releaser([] {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      mock_vfs::g_gate.release();
    });
    const uint64_t abs_to2 = rex::chrono::Clock::QueryGuestSystemTime() + 5000000ull;
    eh::g_st64(nullptr, to_va, abs_to2);
    const uint32_t st_rem = call_sys(&__imp__NtRemoveIoCompletion, iocp_h, key_out, apc_out, rem_iosb, to_va);
    releaser.join();
    check("case3_iocp_async_complete",
          st_rd == eh::kStatusPending && st_rem == eh::kStatusSuccess &&
              eh::g_ld32(nullptr, key_out) == 0x77770001u &&
              eh::g_ld32(nullptr, apc_out) == 0x12345678u &&
              eh::g_ld32(nullptr, rem_iosb + 4u) == 2048u);

    call_sys(&__imp__NtClose, fh);
    call_sys(&__imp__NtClose, iocp_h);
  }

  {
    g_apc_calls.store(0);
    mock_vfs::g_max_chunk.store(1000u, std::memory_order_release);
    const uint32_t fh = open_file(scratch, "game:\\plain_scatter.bin", 0x48u);
    const uint32_t ev_h = create_event(scratch + 0x200u, 0u, 0u);
    const uint32_t p0 = mem_va + 0x20000u;
    const uint32_t p1 = mem_va + 0x25000u;
    const uint32_t p2 = mem_va + 0x2C000u;
    std::memset(eh::guest_ptr(nullptr, p0), 0xAA, 4096u);
    std::memset(eh::guest_ptr(nullptr, p1), 0xBB, 4096u);
    std::memset(eh::guest_ptr(nullptr, p2), 0xCC, 4096u);
    const uint32_t segs_va = scratch + 0x300u;
    eh::g_st32(nullptr, segs_va + 0u, p0);
    eh::g_st32(nullptr, segs_va + 4u, p1);
    eh::g_st32(nullptr, segs_va + 8u, p2);
    eh::g_st64(nullptr, off_va, 3000ull);

    const uint32_t st = call_sys(&__imp__NtReadFileScatter, fh, ev_h, kApcRoutineVa, 0x5CA77E20u,
                                 iosb_va, segs_va, 10000u, off_va);
    eh::g_st64(nullptr, to_va, static_cast<uint64_t>(-5000000ll));
    const uint32_t w = call_sys(&__imp__NtWaitForSingleObjectEx, ev_h, 0u, 0u, to_va);
    eh::g_st64(nullptr, to_va, static_cast<uint64_t>(-500000ll));
    const uint32_t apc_st = call_sys(&__imp__KeDelayExecutionThread, 0u, 1u, to_va);
    mock_vfs::g_max_chunk.store(0xFFFFFFFFu, std::memory_order_release);

    const bool data_ok = check_pattern(p0, 3000ull, 4096u) &&
                         check_pattern(p1, 3000ull + 4096ull, 4096u) &&
                         check_pattern(p2, 3000ull + 8192ull, 1808u);
    check("case4_scatter_short_read_no_holes_and_apc",
          st == eh::kStatusPending && w == eh::kStatusSuccess &&
              eh::g_ld32(nullptr, iosb_va + 4u) == 10000u && data_ok &&
              apc_st == eh::kStatusUserApc && g_apc_calls.load() == 1u &&
              g_apc_arg1.load() == 0x5CA77E20u);

    call_sys(&__imp__NtClose, fh);
    call_sys(&__imp__NtClose, ev_h);
  }

  {
    const uint32_t fh_block = open_file(scratch, "game:\\gated_blocker.bin", 0x48u);
    const uint32_t fh_target = open_file(scratch + 0x400u, "game:\\plain_target.bin", 0x48u);
    const uint32_t ev_target = create_event(scratch + 0x500u, 0u, 0u);
    const uint32_t iosb_b1 = mem_va + 0x1100u;
    const uint32_t iosb_b2 = mem_va + 0x1110u;
    const uint32_t iosb_tgt = mem_va + 0x1120u;
    const uint32_t iosb_can = mem_va + 0x1130u;

    mock_vfs::g_gate.arm();
    eh::g_st64(nullptr, off_va, 0ull);
    call_sys(&__imp__NtReadFile, fh_block, 0u, 0u, 0u, iosb_b1, buf_va, 512u, off_va);
    call_sys(&__imp__NtReadFile, fh_block, 0u, 0u, 0u, iosb_b2, buf_va + 512u, 512u, off_va);
    mock_vfs::g_gate.wait_until_entered(2u);

    const uint32_t st_q = call_sys(&__imp__NtReadFile, fh_target, ev_target, 0u, 0u, iosb_tgt,
                                   buf_va + 1024u, 512u, off_va);
    const uint32_t st_can = call_sys(&__imp__NtCancelIoFile, fh_target, iosb_can);
    eh::g_st64(nullptr, to_va, 0ull);
    const uint32_t w_ev = call_sys(&__imp__NtWaitForSingleObjectEx, ev_target, 0u, 0u, to_va);

    mock_vfs::g_gate.release();
    eh::g_st64(nullptr, to_va, static_cast<uint64_t>(-5000000ll));
    call_sys(&__imp__NtWaitForSingleObjectEx, fh_block, 0u, 0u, to_va);

    check("case5_cancel_queued_read_once",
          st_q == eh::kStatusPending && st_can == eh::kStatusSuccess &&
              w_ev == eh::kStatusSuccess && eh::g_ld32(nullptr, iosb_tgt + 0u) == 0xC0000120u &&
              eh::g_ld32(nullptr, iosb_tgt + 4u) == 0u);

    const uint32_t ev_tA = create_event(scratch + 0x508u, 0u, 0u);
    const uint32_t ev_tB = create_event(scratch + 0x50Cu, 0u, 0u);
    const uint32_t iosb_tA = mem_va + 0x1140u;
    const uint32_t iosb_tB = mem_va + 0x1150u;
    const uint32_t buf_tA = buf_va + 2048u;
    const uint32_t buf_tB = buf_va + 3072u;
    std::memset(eh::guest_ptr(nullptr, buf_tB), 0, 512u);

    mock_vfs::g_gate.arm();
    eh::g_st64(nullptr, off_va, 0ull);
    call_sys(&__imp__NtReadFile, fh_block, 0u, 0u, 0u, iosb_b1, buf_va, 512u, off_va);
    call_sys(&__imp__NtReadFile, fh_block, 0u, 0u, 0u, iosb_b2, buf_va + 512u, 512u, off_va);
    mock_vfs::g_gate.wait_until_entered(2u);

    std::atomic<uint32_t> st_qB{0xFFFFFFFFu};
    std::thread tB([&] {
      eh::current_thread().thread_id = 0xF800300Bu;
      const uint32_t offB = scratch + 0x510u;
      eh::g_st64(nullptr, offB, 128ull);
      st_qB.store(call_sys(&__imp__NtReadFile, fh_target, ev_tB, 0u, 0u, iosb_tB, buf_tB, 512u, offB));
    });
    tB.join();

    const uint32_t st_qA = call_sys(&__imp__NtReadFile, fh_target, ev_tA, 0u, 0u, iosb_tA, buf_tA, 512u, off_va);
    const uint32_t st_canA = call_sys(&__imp__NtCancelIoFile, fh_target, iosb_can);
    mock_vfs::g_gate.release();

    eh::g_st64(nullptr, to_va, static_cast<uint64_t>(-5000000ll));
    const uint32_t w_tA = call_sys(&__imp__NtWaitForSingleObjectEx, ev_tA, 0u, 0u, to_va);
    const uint32_t w_tB = call_sys(&__imp__NtWaitForSingleObjectEx, ev_tB, 0u, 0u, to_va);
    call_sys(&__imp__NtWaitForSingleObjectEx, fh_block, 0u, 0u, to_va);

    check("case5b_cancel_scoped_to_caller_thread",
          st_qA == eh::kStatusPending && st_qB.load() == eh::kStatusPending &&
              st_canA == eh::kStatusSuccess && w_tA == eh::kStatusSuccess && w_tB == eh::kStatusSuccess &&
              eh::g_ld32(nullptr, iosb_tA + 0u) == 0xC0000120u &&
              eh::g_ld32(nullptr, iosb_tB + 0u) == eh::kStatusSuccess &&
              eh::g_ld32(nullptr, iosb_tB + 4u) == 512u && check_pattern(buf_tB, 128ull, 512u));

    call_sys(&__imp__NtClose, ev_tA);
    call_sys(&__imp__NtClose, ev_tB);
    call_sys(&__imp__NtClose, fh_block);
    call_sys(&__imp__NtClose, fh_target);
    call_sys(&__imp__NtClose, ev_target);
  }

  {
    const uint64_t abs_delay = rex::chrono::Clock::QueryGuestSystemTime() + 250000ull;
    eh::g_st64(nullptr, to_va, abs_delay);
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t st_d = call_sys(&__imp__KeDelayExecutionThread, 0u, 0u, to_va);
    const auto dt_d =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check("case6_delay_abs_timeout_sleeps", st_d == eh::kStatusSuccess && dt_d >= 18);

    const uint32_t e1 = create_event(scratch + 0x520u, 0u, 0u);
    const uint32_t e2 = create_event(scratch + 0x524u, 0u, 0u);
    const uint32_t arr_va = scratch + 0x530u;
    eh::g_st32(nullptr, arr_va + 0u, e1);
    eh::g_st32(nullptr, arr_va + 4u, e2);
    const uint64_t abs_wm = rex::chrono::Clock::QueryGuestSystemTime() + 300000ull;
    eh::g_st64(nullptr, to_va, abs_wm);
    const auto t1 = std::chrono::steady_clock::now();
    const uint32_t st_wm = call_sys(&__imp__NtWaitForMultipleObjectsEx, 2u, arr_va, 1u , 0u, 0u, to_va);
    const auto dt_wm =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t1).count();
    check("case6_wait_multiple_abs_timeout", st_wm == eh::kStatusTimeout && dt_wm >= 22);

    call_sys(&__imp__NtClose, e1);
    call_sys(&__imp__NtClose, e2);
  }

  {
    const uint32_t tm1 = create_timer(scratch + 0x540u, 0u );
    const uint32_t tm2 = create_timer(scratch + 0x544u, 0u);
    eh::g_st64(nullptr, to_va, static_cast<uint64_t>(-220000ll));
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t st_set = call_sys(&__imp__NtSetTimerEx, tm1, to_va, 0u, 0u, 0u, 0u, 0u, 0u);
    eh::g_st64(nullptr, off_va, static_cast<uint64_t>(-5000000ll));
    const uint32_t w_tm = call_sys(&__imp__NtWaitForSingleObjectEx, tm1, 0u, 0u, off_va);
    const auto dt_tm =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check("case7_timer_fires_after_due_time",
          st_set == eh::kStatusSuccess && w_tm == eh::kStatusSuccess && dt_tm >= 16);

    eh::g_st64(nullptr, to_va, static_cast<uint64_t>(-500000ll));
    call_sys(&__imp__NtSetTimerEx, tm2, to_va, 0u, 0u, 0u, 0u, 0u, 0u);
    call_sys(&__imp__NtCancelTimer, tm2, 0u);
    std::this_thread::sleep_for(std::chrono::milliseconds(65));
    eh::g_st64(nullptr, off_va, 0ull);
    const uint32_t w_can = call_sys(&__imp__NtWaitForSingleObjectEx, tm2, 0u, 0u, off_va);
    check("case7_cancelled_timer_does_not_fire", w_can == eh::kStatusTimeout);

    g_timer_apc_calls.store(0u);
    g_timer_apc_tid.store(0u);
    g_timer_apc_arg.store(0u);
    const uint32_t tm_apc = create_timer(scratch + 0x548u, 1u );
    eh::g_st64(nullptr, to_va, static_cast<uint64_t>(-150000ll));
    call_sys(&__imp__NtSetTimerEx, tm_apc, to_va, kTimerApcRoutineVa, 1u, 0x71E2A9Cu, 0u, 0u, 0u);
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    eh::g_st64(nullptr, off_va, 0ull);
    const uint32_t w_direct = call_sys(&__imp__NtWaitForSingleObjectEx, tm_apc, 0u, 0u, off_va);
    const uint32_t ev_unsig = create_event(scratch + 0x54Cu, 0u, 0u);
    eh::g_st64(nullptr, off_va, static_cast<uint64_t>(-1000000ll));
    const uint32_t w_apc_deliv = call_sys(&__imp__NtWaitForSingleObjectEx, ev_unsig, 0u, 1u , off_va);
    check("case7b_timer_apc_not_lost_on_waiter_expiry",
          w_direct == eh::kStatusSuccess && w_apc_deliv == eh::kStatusUserApc &&
              g_timer_apc_calls.load() == 1u && g_timer_apc_tid.load() == main_tid &&
              g_timer_apc_arg.load() == 0x71E2A9Cu);
    call_sys(&__imp__NtClose, tm_apc);
    call_sys(&__imp__NtClose, ev_unsig);

    g_timer_dpc_calls.store(0u);
    g_timer_dpc_va.store(0u);
    g_timer_dpc_ctx.store(0u);
    const uint32_t ktimer_va = scratch + 0x700u;
    const uint32_t kdpc_va = scratch + 0x740u;
    std::memset(eh::guest_ptr(nullptr, ktimer_va), 0, 64u);
    eh::g_st8(nullptr, ktimer_va + 0u, 8u);
    call_sys(&__imp__KeInitializeDpc, kdpc_va, kTimerDpcRoutineVa, 0xD9C01234u);
    {
      PPCContext kctx{};
      kctx.r3.u64 = ktimer_va;
      kctx.r4.u64 = static_cast<uint64_t>(-120000ll);
      kctx.r5.u64 = kdpc_va;
      __imp__KeSetTimer(kctx, nullptr);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(22));
    eh::eh_poll_timers();
    check("case7c_kesettimer_dispatches_dpc",
          g_timer_dpc_calls.load() == 1u && g_timer_dpc_va.load() == kdpc_va &&
              g_timer_dpc_ctx.load() == 0xD9C01234u);

    const uint32_t tm_race_out = scratch + 0x780u;
    call_sys(&__imp__NtCreateTimer, tm_race_out, 0u, 0u, 0u);
    const uint32_t tm_race = eh::g_ld32(nullptr, tm_race_out);
    const uint32_t to_race = scratch + 0x788u;
    eh::g_st64(nullptr, to_race, static_cast<uint64_t>(-100000ll));
    std::atomic<bool> stop_cancel{false};
    std::thread canceller([&] {
      eh::current_thread().thread_id = 0xF8002010u;
      while (!stop_cancel.load(std::memory_order_acquire)) {
        call_sys(&__imp__NtCancelTimer, tm_race, 0u);
        std::this_thread::yield();
      }
    });
    for (int iter = 0; iter < 400; ++iter) {
      call_sys(&__imp__NtSetTimerEx, tm_race, to_race, kTimerApcRoutineVa, 1u, 0xCAFE0001u, 0u, 0u, 0u);
    }
    stop_cancel.store(true, std::memory_order_release);
    canceller.join();
    g_timer_apc_calls.store(0u);
    g_timer_apc_arg.store(0u);
    eh::g_st64(nullptr, to_race, static_cast<uint64_t>(-120000ll));
    call_sys(&__imp__NtSetTimerEx, tm_race, to_race, kTimerApcRoutineVa, 1u, 0xCAFE7777u, 0u, 0u, 0u);
    std::this_thread::sleep_for(std::chrono::milliseconds(22));
    eh::eh_poll_timers();
    const uint32_t ev_race = create_event(scratch + 0x790u, 0u, 0u);
    eh::g_st64(nullptr, off_va, static_cast<uint64_t>(-500000ll));
    const uint32_t w_race = call_sys(&__imp__NtWaitForSingleObjectEx, ev_race, 0u, 1u , off_va);
    check("case7d_cancel_rearm_concurrent_no_lost_callback",
          w_race == eh::kStatusUserApc && g_timer_apc_calls.load() >= 1u &&
              g_timer_apc_arg.load() == 0xCAFE7777u);
    call_sys(&__imp__NtClose, tm_race);
    call_sys(&__imp__NtClose, ev_race);

    call_sys(&__imp__NtClose, tm1);
    call_sys(&__imp__NtClose, tm2);
  }

  {
    const uint32_t evA = create_event(scratch + 0x560u, 1u , 1u );
    const uint32_t evB = create_event(scratch + 0x564u, 1u , 0u );
    const uint32_t arr_va = scratch + 0x570u;
    eh::g_st32(nullptr, arr_va + 0u, evA);
    eh::g_st32(nullptr, arr_va + 4u, evB);
    eh::g_st64(nullptr, to_va, static_cast<uint64_t>(-150000ll));
    const uint32_t st_partial = call_sys(&__imp__NtWaitForMultipleObjectsEx, 2u, arr_va, 0u , 0u, 0u, to_va);
    eh::g_st64(nullptr, off_va, 0ull);
    const uint32_t st_evA_still = call_sys(&__imp__NtWaitForSingleObjectEx, evA, 0u, 0u, off_va);
    check("case8_waitall_atomic_no_partial_consume",
          st_partial == eh::kStatusTimeout && st_evA_still == eh::kStatusSuccess);

    const uint32_t mA = create_event(scratch + 0x580u, 0u , 0u);
    const uint32_t mB = create_event(scratch + 0x584u, 0u , 0u);
    const uint32_t arr1 = scratch + 0x590u;
    const uint32_t arr2 = scratch + 0x5A0u;
    eh::g_st32(nullptr, arr1 + 0u, mA);
    eh::g_st32(nullptr, arr1 + 4u, mB);
    eh::g_st32(nullptr, arr2 + 0u, mB);
    eh::g_st32(nullptr, arr2 + 4u, mA);

    std::atomic<uint32_t> r1{0xFFFFFFFFu}, r2{0xFFFFFFFFu};
    std::thread t_wait1([&] {
      eh::current_thread().thread_id = 0xF8002001u;
      const uint32_t to1 = scratch + 0x5B0u;
      eh::g_st64(nullptr, to1, static_cast<uint64_t>(-10000000ll));
      r1.store(call_sys(&__imp__NtWaitForMultipleObjectsEx, 2u, arr1, 0u , 0u, 0u, to1));
    });
    std::thread t_wait2([&] {
      eh::current_thread().thread_id = 0xF8002002u;
      const uint32_t to2 = scratch + 0x5B8u;
      eh::g_st64(nullptr, to2, static_cast<uint64_t>(-10000000ll));
      r2.store(call_sys(&__imp__NtWaitForMultipleObjectsEx, 2u, arr2, 0u , 0u, 0u, to2));
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    call_sys(&__imp__NtSetEvent, mA, 0u);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    call_sys(&__imp__NtSetEvent, mB, 0u);
    t_wait1.join();
    t_wait2.join();
    check("case8_waitall_opposite_order_no_deadlock",
          r1.load() == eh::kStatusSuccess && r2.load() == eh::kStatusSuccess);

    call_sys(&__imp__NtClose, evA);
    call_sys(&__imp__NtClose, evB);
    call_sys(&__imp__NtClose, mA);
    call_sys(&__imp__NtClose, mB);
  }

  bool gpu_snap_ok = true;
  {
    const uint32_t gpu_phys_va = k.mem().alloc_physical(0x80000u, 0x10000u, 0x04u);
    const uint32_t rb_va = gpu_phys_va;
    const uint32_t rb_bytes = 0x1000u;
    const uint32_t rb_mask = (rb_bytes >> 2) - 1u;
    const uint32_t fence_va = gpu_phys_va + 0x2000u;
    const uint32_t vb_va = gpu_phys_va + 0x4000u;
    const uint32_t ib_va = gpu_phys_va + 0x5000u;
    const uint32_t big_vb_va = gpu_phys_va + 0x30000u;
    const uint32_t fence_phys = fence_va & 0x1FFFFFFFu;
    const uint32_t vb_phys = vb_va & 0x1FFFFFFFu;
    const uint32_t ib_phys = ib_va & 0x1FFFFFFFu;
    const uint32_t big_vb_phys = big_vb_va & 0x1FFFFFFFu;
    eh::g_st32(nullptr, fence_va, 0u);

    k.gpu_rb_base.store(rb_va, std::memory_order_release);
    k.gpu_rb_size_bytes.store(rb_bytes, std::memory_order_release);
    k.gpu_rb_rptr.store(0u, std::memory_order_release);
    k.gpu_rb_wptr.store(0u, std::memory_order_release);

    struct CapturedSnap {
      uint32_t phys;
      uint32_t bytes;
      uint32_t first_word;
      uint32_t last_word;
    };
    std::mutex snap_mu;
    std::condition_variable snap_cv;
    std::vector<std::vector<CapturedSnap>> frames_snaps;
    std::atomic<bool> stop_gpu_worker{false};
    auto* ipc = eh::EhGpuFrontend::instance().ipc_mailbox();
    __atomic_store_n(&ipc->state, 0, __ATOMIC_RELEASE);

    std::thread mock_webgpu([&] {
      while (!stop_gpu_worker.load(std::memory_order_acquire)) {
        if (__atomic_load_n(&ipc->state, __ATOMIC_ACQUIRE) == 1) {
          const uint32_t* cmds = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(ipc->cmd_ptr));
          const uint32_t n_dw = ipc->cmd_dwords;
          std::vector<CapturedSnap> snaps;
          uint32_t off = 0;
          while (off + 2u <= n_dw) {
            const uint32_t op = cmds[off];
            const uint32_t len = cmds[off + 1u];
            if (len < 2u || off + len > n_dw) break;
            if (op == 6u  && len >= 5u) {
              const uint32_t p = cmds[off + 2u];
              const uint32_t b = cmds[off + 3u];
              const uint32_t dw_cnt = b >> 2;
              snaps.push_back(CapturedSnap{p, b, cmds[off + 4u], cmds[off + 4u + dw_cnt - 1u]});
            }
            off += len;
          }
          __atomic_store_n(&ipc->state, 2, __ATOMIC_RELEASE);
#if defined(__wasm_atomics__)
          __builtin_wasm_memory_atomic_notify(&ipc->state, 1);
#endif
          {
            std::lock_guard<std::mutex> lk(snap_mu);
            frames_snaps.push_back(std::move(snaps));
          }
          snap_cv.notify_all();
          __atomic_store_n(&ipc->state, 0, __ATOMIC_RELEASE);
#if defined(__wasm_atomics__)
          __builtin_wasm_memory_atomic_notify(&ipc->state, 1);
#endif
        } else {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      }
    });

    uint32_t wptr = 0;
    auto emit_type0 = [&](uint32_t reg, uint32_t val) {
      eh::g_st32(nullptr, rb_va + ((wptr & rb_mask) << 2), (0u << 30) | (0u << 16) | (reg & 0x7FFFu));
      wptr = (wptr + 1u) & rb_mask;
      eh::g_st32(nullptr, rb_va + ((wptr & rb_mask) << 2), val);
      wptr = (wptr + 1u) & rb_mask;
    };
    auto emit_type3 = [&](uint32_t opcode, std::initializer_list<uint32_t> words) {
      const uint32_t hdr = (3u << 30) | (((static_cast<uint32_t>(words.size()) - 1u) & 0x3FFFu) << 16) |
                           ((opcode & 0x7Fu) << 8);
      eh::g_st32(nullptr, rb_va + ((wptr & rb_mask) << 2), hdr);
      wptr = (wptr + 1u) & rb_mask;
      for (uint32_t w : words) {
        eh::g_st32(nullptr, rb_va + ((wptr & rb_mask) << 2), w);
        wptr = (wptr + 1u) & rb_mask;
      }
    };
    auto kick_ring = [&]() {
      k.gpu_rb_wptr.store(wptr, std::memory_order_release);
      eh::eh_gpu_on_wptr_write(wptr);
    };
    auto wait_fence = [&](uint32_t expected) {
      for (int i = 0; i < 400 && eh::g_ld32(nullptr, fence_va) != expected; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      return eh::g_ld32(nullptr, fence_va) == expected;
    };
    auto wait_frame_count = [&](size_t target) {
      std::unique_lock<std::mutex> lk(snap_mu);
      return snap_cv.wait_for(lk, std::chrono::milliseconds(1000), [&] { return frames_snaps.size() >= target; });
    };
    auto fill_u32 = [&](uint32_t va, uint32_t dwords, uint32_t seed) {
      uint32_t* p = reinterpret_cast<uint32_t*>(eh::guest_ptr(nullptr, va));
      for (uint32_t i = 0; i < dwords; ++i) p[i] = seed + i;
    };

    const uint32_t vs_w0 = 0x00011001u;
    const uint32_t vs_w1 = 0x00002000u;
    const uint32_t vs_w2 = 0x00000000u;
    const uint32_t vf_w0 = (31u << 20) | (2u << 25);
    emit_type3(0x2Bu , {0u , 6u, vs_w0, vs_w1, vs_w2, vf_w0, 0u, 0u});
    emit_type0(0x2208u , 4u );

    fill_u32(vb_va, 1024u, 0x11110000u);
    fill_u32(ib_va, 3u, 0xAAAA0000u);
    emit_type3(0x2Du ,
               {(1u << 16) | (95u * 2u), vb_phys | 3u, (1024u << 2) | 2u});
    emit_type3(0x22u , {0u, (6u << 16) | 4u, ib_phys, 6u});
    emit_type3(0x58u , {0u, fence_phys | 2u, 0xF001u});
    kick_ring();
    const bool f1_ok = wait_fence(0xF001u);
    fill_u32(vb_va, 1024u, 0x22220000u);
    fill_u32(ib_va, 3u, 0xBBBB0000u);
    emit_type3(0x64u , {0x53574150u, 0x10000000u, 1280u, 720u});
    kick_ring();
    const bool sw1_ok = wait_frame_count(1u);
    bool ok_9a = f1_ok && sw1_ok;
    if (ok_9a) {
      std::lock_guard<std::mutex> lk(snap_mu);
      const auto& s = frames_snaps[0];
      bool found_vb = false, found_ib = false;
      for (const auto& e : s) {
        if (e.phys == vb_phys && e.bytes == 4096u && e.first_word == 0x11110000u && e.last_word == 0x111103FFu) found_vb = true;
        if (e.phys == ib_phys && e.bytes == 12u && e.first_word == 0xAAAA0000u && e.last_word == 0xAAAA0002u) found_ib = true;
      }
      ok_9a = found_vb && found_ib;
    }
    check("case9a_dynamic_vb_ib_snapshotted_before_midframe_fence_overwrite", ok_9a);
    if (!ok_9a) gpu_snap_ok = false;

    emit_type3(0x22u , {0u, (6u << 16) | 4u, ib_phys, 6u});
    emit_type3(0x58u , {0u, fence_phys | 2u, 0xF002u});
    kick_ring();
    const bool f2_ok = wait_fence(0xF002u);
    fill_u32(vb_va, 1024u, 0x33330000u);
    emit_type3(0x22u , {0u, (6u << 16) | 4u, ib_phys, 6u});
    emit_type3(0x58u , {0u, fence_phys | 2u, 0xF003u});
    kick_ring();
    const bool f3_ok = wait_fence(0xF003u);
    fill_u32(vb_va, 1024u, 0x44440000u);
    emit_type3(0x64u , {0x53574150u, 0x10000000u, 1280u, 720u});
    kick_ring();
    const bool sw2_ok = wait_frame_count(2u);
    bool ok_9b = f2_ok && f3_ok && sw2_ok;
    if (ok_9b) {
      std::lock_guard<std::mutex> lk(snap_mu);
      std::vector<uint32_t> vb_firsts;
      for (const auto& e : frames_snaps[1]) {
        if (e.phys == vb_phys && e.bytes == 4096u) vb_firsts.push_back(e.first_word);
      }
      ok_9b = (vb_firsts.size() == 2u && vb_firsts[0] == 0x22220000u && vb_firsts[1] == 0x33330000u);
    }
    check("case9b_midframe_double_overwrite_captures_both_versions_in_order", ok_9b);
    if (!ok_9b) gpu_snap_ok = false;

    fill_u32(big_vb_va, 65536u, 0x55550000u);
    emit_type3(0x2Du ,
               {(1u << 16) | (95u * 2u), big_vb_phys | 3u, (65536u << 2) | 2u});
    emit_type3(0x22u , {0u, (6u << 16) | 4u, ib_phys, 6u});
    emit_type3(0x64u , {0x53574150u, 0x10000000u, 1280u, 720u});
    kick_ring();
    const bool sw3_ok = wait_frame_count(3u);
    reinterpret_cast<uint32_t*>(eh::guest_ptr(nullptr, big_vb_va))[12345] ^= 0x80000000u;
    emit_type3(0x22u , {0u, (6u << 16) | 4u, ib_phys, 6u});
    emit_type3(0x64u , {0x53574150u, 0x10000000u, 1280u, 720u});
    kick_ring();
    const bool sw4_ok = wait_frame_count(4u);
    bool ok_9c = sw3_ok && sw4_ok;
    if (ok_9c) {
      std::lock_guard<std::mutex> lk(snap_mu);
      bool snap_on_static = false, snap_on_mutated = false;
      for (const auto& e : frames_snaps[2]) if (e.phys == big_vb_phys) snap_on_static = true;
      for (const auto& e : frames_snaps[3]) if (e.phys == big_vb_phys && e.bytes == 262144u) snap_on_mutated = true;
      ok_9c = (!snap_on_static && snap_on_mutated);
    }
    check("case9c_static_large_vb_zero_overhead_until_mutated", ok_9c);
    if (!ok_9c) gpu_snap_ok = false;

    const uint32_t icon_vb_va = gpu_phys_va + 0x6000u;
    const uint32_t icon_vb_phys = icon_vb_va & 0x1FFFFFFFu;
    fill_u32(icon_vb_va, 512u, 0x77770000u);
    emit_type3(0x2Du ,
               {(1u << 16) | (95u * 2u), icon_vb_phys | 3u, (512u << 2) | 2u});
    emit_type3(0x22u , {0u, (6u << 16) | 4u, ib_phys, 6u});
    emit_type3(0x64u , {0x53574150u, 0x10000000u, 1280u, 720u});
    kick_ring();
    const bool sw5_ok = wait_frame_count(5u);
    emit_type3(0x22u , {0u, (6u << 16) | 4u, ib_phys, 6u});
    emit_type3(0x58u , {0u, fence_phys | 2u, 0xF006u});
    kick_ring();
    const bool f6_ok = wait_fence(0xF006u);
    fill_u32(icon_vb_va, 512u, 0x88880000u);
    emit_type3(0x64u , {0x53574150u, 0x10000000u, 1280u, 720u});
    kick_ring();
    const bool sw6_ok = wait_frame_count(6u);
    bool ok_9d = sw5_ok && f6_ok && sw6_ok;
    if (ok_9d) {
      std::lock_guard<std::mutex> lk(snap_mu);
      bool f6_icon_snapped = false;
      for (const auto& e : frames_snaps[5]) {
        if (e.phys == icon_vb_phys && e.bytes == 2048u && e.first_word == 0x77770000u &&
            e.last_word == 0x777701FFu) {
          f6_icon_snapped = true;
        }
      }
      ok_9d = f6_icon_snapped;
    }
    check("case9d_small_ui_icon_vb_frame2_midframe_overwrite_no_blink", ok_9d);
    if (!ok_9d) gpu_snap_ok = false;

    const uint32_t burst_base_va = gpu_phys_va + 0x100000u;
    for (uint32_t b = 0; b < 110u; ++b) {
      const uint32_t b_va = burst_base_va + b * 0x8000u;
      const uint32_t b_phys = b_va & 0x1FFFFFFFu;
      fill_u32(b_va, 1u, 0x99000000u + b);
      emit_type3(0x2Du ,
                 {(1u << 16) | (95u * 2u), b_phys | 3u, (8192u << 2) | 2u});
      emit_type3(0x22u , {0u, (6u << 16) | 4u, ib_phys, 6u});
    }
    const uint32_t ui_after_burst_va = gpu_phys_va + 0x8000u;
    const uint32_t ui_after_burst_phys = ui_after_burst_va & 0x1FFFFFFFu;
    fill_u32(ui_after_burst_va, 512u, 0xCAFE0000u);
    emit_type3(0x2Du ,
               {(1u << 16) | (95u * 2u), ui_after_burst_phys | 3u, (512u << 2) | 2u});
    emit_type3(0x22u , {0u, (6u << 16) | 4u, ib_phys, 6u});
    emit_type3(0x58u , {0u, fence_phys | 2u, 0xF007u});
    kick_ring();
    const bool f7_ok = wait_fence(0xF007u);
    fill_u32(ui_after_burst_va, 512u, 0xDEAD0000u);
    emit_type3(0x64u , {0x53574150u, 0x10000000u, 1280u, 720u});
    kick_ring();
    const bool sw7_ok = wait_frame_count(7u);
    bool ok_9e = f7_ok && sw7_ok;
    if (ok_9e) {
      std::lock_guard<std::mutex> lk(snap_mu);
      bool ui_snapped = false;
      for (const auto& e : frames_snaps[6]) {
        if (e.phys == ui_after_burst_phys && e.bytes == 2048u && e.first_word == 0xCAFE0000u) {
          ui_snapped = true;
        }
      }
      ok_9e = ui_snapped;
    }
    check("case9e_streaming_mesh_burst_cannot_starve_ui_icon_snap", ok_9e);
    if (!ok_9e) gpu_snap_ok = false;

    stop_gpu_worker.store(true, std::memory_order_release);
    mock_webgpu.join();
    eh::EhGpuFrontend::instance().reset_shutdown();
  }

  {
    const uint32_t eof_dos = call_sys(&__imp__RtlNtStatusToDosError, eh::kStatusEndOfFile);
    const uint32_t pend_dos = call_sys(&__imp__RtlNtStatusToDosError, eh::kStatusPending);
    const uint32_t to_dos = call_sys(&__imp__RtlNtStatusToDosError, eh::kStatusTimeout);
    const uint32_t ok_dos = call_sys(&__imp__RtlNtStatusToDosError, eh::kStatusSuccess);
    check("case10_ntstatus_eof_maps_to_error_handle_eof",
          eof_dos == 38u && pend_dos == eh::kErrorIoPending && to_dos == 258u && ok_dos == 0u);
  }

  {
    uint8_t* base = k.membase();
    constexpr uint32_t kNodes = 64u, kThreads = 4u, kRounds = 100000u;
    const uint32_t hdr = mem_va + 0x80000u;
    const uint32_t nodes = hdr + 0x100u;
    std::memset(eh::guest_ptr(base, hdr), 0, 0x100u + kNodes * 16u);
    auto guest_push = [&](uint32_t node) {
      auto* h = reinterpret_cast<std::atomic<uint64_t>*>(eh::guest_ptr(base, hdr));
      uint64_t raw = h->load(std::memory_order_acquire);
      for (;;) {
        const uint64_t old = __builtin_bswap64(raw);
        eh::g_st32(base, node, static_cast<uint32_t>(old >> 32));
        const uint32_t lo = ((static_cast<uint32_t>(old) + 0x10000u) & 0xFFFF0000u) |
                            ((static_cast<uint32_t>(old) + 1u) & 0xFFFFu);
        if (h->compare_exchange_strong(raw, __builtin_bswap64((static_cast<uint64_t>(node) << 32) | lo),
                                       std::memory_order_acq_rel, std::memory_order_acquire)) {
          return;
        }
      }
    };
    for (uint32_t i = 0; i < kNodes; ++i) guest_push(nodes + i * 16u);
    std::vector<std::atomic<uint32_t>> owned(kNodes);
    std::atomic<uint32_t> double_owned{0}, bad_ptr{0};
    std::vector<std::thread> ts;
    for (uint32_t t = 0; t < kThreads; ++t) {
      ts.emplace_back([&] {
        for (uint32_t r = 0; r < kRounds; ++r) {
          const uint32_t n = call_sys(&__imp__InterlockedPopEntrySList, hdr);
          if (n == 0) continue;
          const uint32_t idx = (n - nodes) / 16u;
          if (n < nodes || idx >= kNodes || ((n - nodes) & 15u)) {
            bad_ptr.fetch_add(1u);
            continue;
          }
          if (owned[idx].exchange(1u, std::memory_order_acq_rel)) double_owned.fetch_add(1u);
          owned[idx].store(0u, std::memory_order_release);
          guest_push(n);
        }
      });
    }
    for (auto& th : ts) th.join();
    const uint32_t depth = eh::g_ld16(base, hdr + 4u);
    uint32_t walked = 0;
    for (uint32_t n = call_sys(&__imp__InterlockedFlushSList, hdr); n != 0 && walked <= kNodes; ++walked) {
      n = eh::g_ld32(base, n);
    }
    std::printf("    slist: nodes=%u walked=%u depth=%u doubleOwned=%u badPtr=%u emptyAfterFlush=%d\n", kNodes,
                walked, depth, double_owned.load(), bad_ptr.load(), eh::g_ld32(base, hdr) == 0u);
    check("case11_slist_pop_is_atomic_with_guest_push",
          walked == kNodes && depth == kNodes && double_owned.load() == 0u && bad_ptr.load() == 0u &&
              eh::g_ld32(base, hdr) == 0u);
  }

  k.shutdown();
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  std::printf("{\"pass\":%s,\"preadCalls\":%u,\"gpuMemSnapOk\":%s}\n",
              all_ok ? "true" : "false", mock_vfs::g_pread_calls.load(),
              gpu_snap_ok ? "true" : "false");
  return all_ok ? 0 : 1;
}
