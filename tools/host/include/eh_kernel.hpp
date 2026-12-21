#pragma once

#include <eh_wasm_mem.hpp>
#include <eh_xex_loader.hpp>
#include <eh_xma_decoder.hpp>
#include <rex/image_info.h>
#include <rex/ppc/context.h>
#include <rex/ppc/func.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace eh {

constexpr uint32_t kGuestVirt4kHeapStart = 0x20000000u;
constexpr uint32_t kGuestVirt4kHeapEnd   = 0x40000000u;
constexpr uint32_t kGuestVirtHeapStart   = 0x40000000u;
constexpr uint32_t kGuestVirtHeapEnd     = 0x70000000u;
constexpr uint32_t kGuestStackBase       = 0x70000000u;
constexpr uint32_t kGuestStackEnd        = 0x7E000000u;
constexpr uint32_t kGuestKernelScratch   = 0x7E000000u;
constexpr uint32_t kGuestKernelEnd       = 0x7F000000u;
constexpr uint32_t kGuestPhysStart       = 0xA0000000u;
constexpr uint32_t kGuestPhysEnd         = 0xC0000000u;

constexpr uint32_t kStatusSuccess                 = 0x00000000u;
constexpr uint32_t kStatusTimeout                 = 0x00000102u;
constexpr uint32_t kStatusPending                 = 0x00000103u;
constexpr uint32_t kStatusAlerted                 = 0x00000101u;
constexpr uint32_t kStatusUserApc                 = 0x000000C0u;
constexpr uint32_t kStatusNoMoreFiles             = 0x80000006u;
constexpr uint32_t kStatusEndOfFile               = 0xC0000011u;
constexpr uint32_t kStatusInvalidHandle           = 0xC0000008u;
constexpr uint32_t kStatusInvalidParameter        = 0xC000000Du;
constexpr uint32_t kStatusNoSuchFile              = 0xC000000Fu;
constexpr uint32_t kStatusAccessDenied            = 0xC0000022u;
constexpr uint32_t kStatusBufferTooSmall          = 0xC0000023u;
constexpr uint32_t kStatusObjectNameNotFound      = 0xC0000034u;
constexpr uint32_t kStatusObjectPathNotFound      = 0xC000003Au;
constexpr uint32_t kStatusNotImplemented          = 0xC0000002u;
constexpr uint32_t kStatusUnsuccessful            = 0xC0000001u;
constexpr uint32_t kStatusInsufficientResources   = 0xC000009Au;
constexpr uint32_t kStatusMutantNotOwned          = 0xC0000046u;

constexpr uint32_t kErrorSuccess                  = 0u;
constexpr uint32_t kErrorFileNotFound             = 2u;
constexpr uint32_t kErrorAccessDenied             = 5u;
constexpr uint32_t kErrorInvalidHandle            = 6u;
constexpr uint32_t kErrorNotEnoughMemory          = 8u;
constexpr uint32_t kErrorNoMoreFiles              = 18u;
constexpr uint32_t kErrorInvalidParameter         = 87u;
constexpr uint32_t kErrorInsufficientBuffer       = 122u;
constexpr uint32_t kErrorIoIncomplete             = 996u;
constexpr uint32_t kErrorIoPending                = 997u;
constexpr uint32_t kErrorDeviceNotConnected       = 1167u;
constexpr uint32_t kErrorNotFound                 = 1168u;
constexpr uint32_t kErrorAlreadyFiber             = 1280u;
constexpr uint32_t kErrorNoSuchUser               = 1317u;
constexpr uint32_t kErrorFunctionFailed           = 1627u;

inline uint8_t* guest_ptr(uint8_t* base, uint32_t va) noexcept {
  if (va == 0) return nullptr;
  return reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(base) + eh_fold_ea(va));
}

inline uint8_t* folded_ptr(uint8_t* base, uint32_t folded_va) noexcept {
  return reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(base) + folded_va);
}

inline uint8_t g_ld8(uint8_t* base, uint32_t va) noexcept {
  return *guest_ptr(base, va);
}
inline uint16_t g_ld16(uint8_t* base, uint32_t va) noexcept {
  uint16_t raw = 0;
  std::memcpy(&raw, guest_ptr(base, va), 2);
  return __builtin_bswap16(raw);
}
inline uint32_t g_ld32(uint8_t* base, uint32_t va) noexcept {
  uint32_t raw = 0;
  std::memcpy(&raw, guest_ptr(base, va), 4);
  return __builtin_bswap32(raw);
}
inline uint64_t g_ld64(uint8_t* base, uint32_t va) noexcept {
  uint64_t raw = 0;
  std::memcpy(&raw, guest_ptr(base, va), 8);
  return __builtin_bswap64(raw);
}

inline void g_st8(uint8_t* base, uint32_t va, uint8_t v) noexcept {
  const uint32_t f = eh_fold_ea(va);
  *folded_ptr(base, f) = v;
  eh_mark_phys_dirty_scalar(f, 1u);
}
inline void g_st16(uint8_t* base, uint32_t va, uint16_t v) noexcept {
  const uint32_t f = eh_fold_ea(va);
  const uint16_t be = __builtin_bswap16(v);
  std::memcpy(folded_ptr(base, f), &be, 2);
  eh_mark_phys_dirty_scalar(f, 2u);
}
inline void g_st32(uint8_t* base, uint32_t va, uint32_t v) noexcept {
  const uint32_t f = eh_fold_ea(va);
  const uint32_t be = __builtin_bswap32(v);
  std::memcpy(folded_ptr(base, f), &be, 4);
  eh_mark_phys_dirty_scalar(f, 4u);
}
inline void g_st32_nodirty(uint8_t* base, uint32_t va, uint32_t v) noexcept {
  const uint32_t f = eh_fold_ea(va);
  const uint32_t be = __builtin_bswap32(v);
  std::memcpy(folded_ptr(base, f), &be, 4);
}
inline void g_st64(uint8_t* base, uint32_t va, uint64_t v) noexcept {
  const uint32_t f = eh_fold_ea(va);
  const uint64_t be = __builtin_bswap64(v);
  std::memcpy(folded_ptr(base, f), &be, 8);
  eh_mark_phys_dirty_scalar(f, 8u);
}

inline std::string g_read_cstr(uint8_t* base, uint32_t va, size_t max_len = 4096) {
  if (!va) return {};
  const char* p = reinterpret_cast<const char*>(guest_ptr(base, va));
  size_t len = 0;
  while (len < max_len && p[len] != '\0') ++len;
  return std::string(p, len);
}

inline std::string g_read_ansi_string(uint8_t* base, uint32_t ansi_struct_va) {
  if (!ansi_struct_va) return {};
  uint16_t len = g_ld16(base, ansi_struct_va + 0);
  uint32_t buf = g_ld32(base, ansi_struct_va + 4);
  if (!buf || len == 0) return {};
  return std::string(reinterpret_cast<const char*>(guest_ptr(base, buf)), len);
}

inline uint32_t arg_u32(const PPCContext& ctx, uint8_t* base, int idx) noexcept {
  switch (idx) {
    case 0: return ctx.r3.u32;
    case 1: return ctx.r4.u32;
    case 2: return ctx.r5.u32;
    case 3: return ctx.r6.u32;
    case 4: return ctx.r7.u32;
    case 5: return ctx.r8.u32;
    case 6: return ctx.r9.u32;
    case 7: return ctx.r10.u32;
    default: return g_ld32(base, ctx.r1.u32 + 0x54u + static_cast<uint32_t>(idx - 8) * 8u);
  }
}

inline uint64_t arg_u64(const PPCContext& ctx, uint8_t* base, int idx) noexcept {
  switch (idx) {
    case 0: return ctx.r3.u64;
    case 1: return ctx.r4.u64;
    case 2: return ctx.r5.u64;
    case 3: return ctx.r6.u64;
    case 4: return ctx.r7.u64;
    case 5: return ctx.r8.u64;
    case 6: return ctx.r9.u64;
    case 7: return ctx.r10.u64;
    default: return g_ld64(base, ctx.r1.u32 + 0x50u + static_cast<uint32_t>(idx - 8) * 8u);
  }
}

inline void ret_u32(PPCContext& ctx, uint32_t v) noexcept { ctx.r3.u64 = v; }
inline void ret_u64(PPCContext& ctx, uint64_t v) noexcept { ctx.r3.u64 = v; }

struct EhMemRegion {
  uint32_t base = 0;
  uint32_t size = 0;
  uint32_t slot_size = 0;
  uint32_t protect = 0x04;
  uint32_t page_size = 0x1000u;
  bool is_physical = false;
  bool is_committed = true;
};

class EhMemoryManager {
 public:
  void init();
  uint32_t alloc_virtual(uint32_t req_addr, uint32_t size, uint32_t align, uint32_t protect,
                         uint32_t alloc_type = 0x3000u, uint32_t* out_actual_size = nullptr);
  bool free_virtual(uint32_t addr, uint32_t* out_size = nullptr);
  uint32_t decommit_virtual(uint32_t addr, uint32_t size, uint32_t* out_base = nullptr);
  uint32_t query_page_size(uint32_t addr) const;
  bool query_virtual(uint32_t addr, EhMemRegion* out_region) const;
  uint32_t alloc_physical(uint32_t size, uint32_t align, uint32_t protect, uint32_t max_addr = 0);
  bool free_physical(uint32_t addr);
  uint32_t alloc_stack(uint32_t size);
  void free_stack(uint32_t stack_base, uint32_t size);
  uint32_t alloc_kernel_scratch(uint32_t size, uint32_t align = 64);
  uint32_t query_size(uint32_t addr) const;
  uint32_t query_protect(uint32_t addr) const;
  bool set_protect(uint32_t addr, uint32_t size, uint32_t protect, uint32_t* old_protect = nullptr);
  void get_stats(uint32_t* total_phys_pages, uint32_t* avail_phys_pages,
                 uint32_t* virt_alloc_bytes) const;

 private:
  mutable std::mutex mu_;
  uint32_t virt4k_cursor_ = kGuestVirt4kHeapStart + 0x00100000u;
  uint32_t virt_cursor_ = kGuestVirtHeapStart + 0x00100000u;
  uint32_t stack_cursor_ = kGuestStackBase + 0x00100000u;
  uint32_t scratch_cursor_ = kGuestKernelScratch + 0x00010000u;
  uint32_t phys_cursor_ = kGuestPhysStart + 0x00100000u;
  std::unordered_map<uint32_t, EhMemRegion> regions_;
  std::vector<std::pair<uint32_t, uint32_t>> free_virt4k_;
  std::vector<std::pair<uint32_t, uint32_t>> free_virt_;
  std::vector<std::pair<uint32_t, uint32_t>> free_phys_;
  std::vector<uint8_t> virt_committed_;
  uint64_t phys_used_bytes_ = 0;
  uint64_t virt_used_bytes_ = 0;
};

enum class EhObjType : uint32_t {
  Unknown = 0,
  Event,
  Mutant,
  Semaphore,
  Timer,
  Thread,
  File,
  IoCompletion,
  NotifyListener,
  Enumerator,
};

struct EhObject {
  EhObjType type = EhObjType::Unknown;
  uint32_t handle = 0;
  uint32_t guest_obj_ptr = 0;
  std::atomic<int32_t> refcount{1};
  std::mutex mu;
  std::condition_variable cv;

  bool manual_reset = false;
  bool signaled = false;
  uint64_t pulse_gen = 0;
  uint32_t pulse_wake_credits = 0;
  uint32_t active_waiters = 0;
  int32_t sem_count = 0;
  int32_t sem_max = 1;
  uint32_t owner_thread_id = 0;
  int32_t mutant_recursion = 0;

  uint64_t timer_due_ns = 0;
  uint32_t timer_period_ms = 0;
  bool timer_active = false;

  std::string file_path;
  int32_t vfs_fd = -1;
  uint64_t file_pos = 0;
  uint64_t file_size = 0;
  bool is_directory = false;
  bool is_synchronous = true;
  std::vector<std::string> dir_entries;
  std::vector<uint64_t> dir_sizes;
  std::vector<bool> dir_is_dir;
  size_t dir_cursor = 0;
  uint32_t io_completion_handle = 0;
  uint32_t io_completion_key = 0;

  struct IoCompletionItem {
    uint32_t key;
    uint32_t apc_context;
    uint32_t status;
    uint32_t info;
  };
  std::vector<IoCompletionItem> iocp_queue;

  uint64_t notify_areas = 0;
  std::vector<std::pair<uint32_t, uint32_t>> notifications;

  uint32_t enum_index = 0;
  uint32_t enum_item_size = 0;
  uint32_t enum_kind = 0;

  virtual ~EhObject() = default;
};

struct EhTelemetry {
  std::atomic<uint64_t> syscalls_total{0};
  std::atomic<uint64_t> syscalls_stubbed{0};
  std::atomic<uint64_t> fatal_errors{0};
  std::atomic<uint64_t> threads_created{0};
  std::atomic<uint64_t> threads_active{0};
  std::atomic<uint64_t> fibers_switched{0};
  std::atomic<uint64_t> vfs_opens{0};
  std::atomic<uint64_t> vfs_reads{0};
  std::atomic<uint64_t> vfs_bytes_read{0};
  std::atomic<uint64_t> gpu_mmio_writes{0};
  std::atomic<uint64_t> gpu_ring_kicks{0};
  std::atomic<uint64_t> gpu_pm4_packets{0};
  std::atomic<uint64_t> gpu_bin_mask_packets{0};
  std::atomic<uint64_t> gpu_bin_select_packets{0};
  std::atomic<uint64_t> vd_swaps{0};
  std::atomic<uint64_t> vd_swaps_with_input_poll{0};
  std::atomic<uint64_t> last_swap_input_polls{0};
  std::atomic<uint64_t> audio_frames_submitted{0};
  std::atomic<uint64_t> xma_kicks{0};
  std::atomic<uint64_t> input_polls{0};
  std::atomic<uint64_t> input_polls_port0{0};
  std::atomic<uint32_t> cur_swaps_without_input_poll{0};
  std::atomic<uint32_t> drive_max_swaps_without_input_poll{0};
  std::atomic<uint64_t> unresolved_indirect_calls{0};
  std::atomic<uint32_t> last_unresolved_indirect_target{0};
  std::atomic<uint32_t> last_unresolved_indirect_lr{0};
  std::atomic<uint64_t> boot_stage{0};
};

struct EhPadState {
  std::atomic<uint32_t> packet_number{1};
  std::atomic<uint16_t> buttons{0};
  std::atomic<uint8_t> left_trigger{0};
  std::atomic<uint8_t> right_trigger{0};
  std::atomic<int16_t> thumb_lx{0};
  std::atomic<int16_t> thumb_ly{0};
  std::atomic<int16_t> thumb_rx{0};
  std::atomic<int16_t> thumb_ry{0};
};

class EhKernel {
 public:
  static EhKernel& instance() noexcept;

  void init(const EhLoadedXex& xex, uint8_t* base);
  void shutdown();
  bool is_shutting_down() const noexcept { return shutting_down_.load(std::memory_order_acquire); }

  EhMemoryManager& mem() noexcept { return mem_; }
  EhTelemetry& telemetry() noexcept { return telemetry_; }
  EhPadState& pad() noexcept { return pad_; }
  const EhLoadedXex& xex() const noexcept { return xex_; }
  uint8_t* membase() const noexcept { return membase_; }

  uint32_t add_object(const std::shared_ptr<EhObject>& obj);
  std::shared_ptr<EhObject> get_object(uint32_t handle);
  bool close_handle(uint32_t handle);
  std::shared_ptr<EhObject> get_or_create_guest_sync_object(uint32_t guest_obj_ptr, EhObjType type);
  uint32_t ensure_guest_kobject(const std::shared_ptr<EhObject>& obj);

  void set_symlink(const std::string& link, const std::string& target);
  std::string resolve_guest_path(const std::string& raw);

  uint32_t tls_alloc();
  bool tls_free(uint32_t slot);

  uint32_t get_kernel_var_addr(const std::string& lib, uint16_t ordinal) const;
  void patch_xex_var_imports(const EhLoadedXex& xex, uint8_t* base);
  void update_timestamp_bundle() noexcept;

  PPCFunc* lookup_guest_func(uint32_t guest_addr) const noexcept;
  void register_module_functions(const PPCFuncMapping* mappings, uint32_t image_base,
                                 uint32_t image_size, uint32_t code_base, uint32_t code_size);

  static constexpr uint32_t kXamModuleHandle = 0x7E00F100u;
  static constexpr uint32_t kXboxKrnlModuleHandle = 0x7E00F200u;
  struct EhDynamicModuleDesc {
    std::string name_lower;
    std::string stem_lower;
    std::string xex_vfs_path;
    std::string xexp_vfs_path;
    const rex::PPCImageInfo* img_cfg = nullptr;
  };
  struct EhUserModule {
    std::string name_lower;
    uint32_t handle_va = 0;
    EhLoadedXex xex;
  };
  void register_dynamic_module(const char* name, const char* xex_vfs_path,
                               const char* xexp_vfs_path, const rex::PPCImageInfo* img_cfg);
  uint32_t load_user_module(const std::string& guest_name, uint32_t* out_handle_va);
  const EhUserModule* find_user_module_by_handle(uint32_t handle_va) const;
  const EhUserModule* find_user_module_by_name(const std::string& name) const;

  void note_stubbed_syscall(const char* name);
  std::string format_telemetry_json();

  std::atomic<uint32_t> gpu_rb_base{0};
  std::atomic<uint32_t> gpu_rb_size_bytes{0};
  std::atomic<uint32_t> gpu_rb_rptr{0};
  std::atomic<uint32_t> gpu_rb_wptr{0};
  std::atomic<uint32_t> gpu_rb_rptr_wb_addr{0};
  std::atomic<uint32_t> gpu_interrupt_cb{0};
  std::atomic<uint32_t> gpu_interrupt_ctx{0};
  std::atomic<uint32_t> vd_global_device_slot{0};
  std::atomic<uint32_t> xaudio_client_cb{0};
  std::atomic<uint32_t> xaudio_client_ctx{0};
  std::atomic<uint32_t> xex_module_handle_addr{0};
  uint32_t gpu_reg_read(uint32_t reg) const noexcept {
    return (reg < kGpuRegCount) ? gpu_regs_[reg].load(std::memory_order_relaxed) : 0u;
  }
  void gpu_reg_write(uint32_t reg, uint32_t val) noexcept;
  static constexpr uint32_t kGpuRegCount = 0x5003u;
  std::atomic<uint32_t> gpu_regs_[kGpuRegCount]{};
  std::atomic<uint32_t> gpu_event_counter{0};

  uint32_t xma_reg_read(uint32_t reg) noexcept;
  void xma_reg_write(uint32_t reg, uint32_t val) noexcept;
  uint32_t xma_alloc_context() noexcept;
  void xma_free_context(uint32_t va) noexcept;
  uint32_t xma_context_array_va_ = 0;
  std::atomic<uint32_t> xma_next_ctx_idx_{0};
  std::atomic<uint32_t> xma_regs_[0x700u]{};
  std::atomic<uint32_t> xma_ctx_bitmap_[10]{};
  EhXmaEngine xma_engine_;

 private:
  EhKernel() = default;
  void init_kernel_vars(uint8_t* base);

  EhMemoryManager mem_;
  EhTelemetry telemetry_;
  EhPadState pad_;
  EhLoadedXex xex_;
  uint8_t* membase_ = nullptr;
  std::atomic<bool> shutting_down_{false};

  std::mutex obj_mu_;
  uint32_t next_handle_ = 0x80000100u;
  std::unordered_map<uint32_t, std::shared_ptr<EhObject>> handles_;
  std::unordered_map<uint32_t, std::shared_ptr<EhObject>> guest_sync_objs_;

  std::mutex sym_mu_;
  std::unordered_map<std::string, std::string> symlinks_;

  std::mutex tls_mu_;
  uint32_t next_tls_slot_ = 1;
  std::vector<bool> tls_used_;

  std::unordered_map<uint32_t, uint32_t> krnl_var_addrs_;
  uint32_t tsb_va_ = 0;

  struct EhModuleRange {
    uint32_t image_base = 0;
    uint32_t image_size = 0;
    uint32_t code_base = 0;
    uint32_t code_size = 0;
  };
  static constexpr size_t kMaxModules = 8;
  EhModuleRange modules_[kMaxModules]{};
  std::atomic<size_t> module_count_{0};

  mutable std::mutex user_mod_mu_;
  std::vector<EhDynamicModuleDesc> dynamic_module_specs_;
  std::vector<std::unique_ptr<EhUserModule>> user_modules_;

  std::mutex stub_mu_;
  std::unordered_map<std::string, uint64_t> stub_counts_;
};

struct EhThreadLocal {
  uint32_t thread_id = 0;
  uint32_t handle = 0;
  uint32_t kpcr_va = 0;
  uint32_t kthread_va = 0;
  uint32_t tls_va = 0;
  uint32_t stack_base = 0;
  uint32_t stack_size = 0;
  uint32_t cb_stack_base = 0;
  uint32_t cb_stack_sp = 0;
  uint32_t process_type = 1;
  int32_t base_priority = 0;
  uint32_t affinity_mask = 1;
  uint32_t watch_slot = 0xFFFFFFFFu;
  PPCContext* ctx = nullptr;
  static constexpr uint32_t kFastTlsSlots = 128u;
  uint64_t tls_fast[kFastTlsSlots]{};
  std::unordered_map<uint32_t, uint64_t> tls_slots;
};

struct alignas(64) EhThreadWatch {
  std::atomic<uint32_t> tid{0};
  std::atomic<uint32_t> entry_va{0};
  std::atomic<const char*> last_sc{nullptr};
  std::atomic<uint32_t> last_lr{0};
  std::atomic<uint32_t> last_r3{0};
  std::atomic<uint64_t> sc_count{0};
  std::atomic<uint32_t> exited{0};
};
constexpr uint32_t kMaxWatchThreads = 64u;
extern EhThreadWatch g_thread_watch[kMaxWatchThreads];
extern std::atomic<uint32_t> g_short_sleep_tick;
uint32_t eh_register_thread_watch(uint32_t tid, uint32_t entry_va) noexcept;
void eh_dump_thread_watch();

EhThreadLocal& current_thread() noexcept;
uint32_t init_guest_thread_structures(uint32_t stack_base, uint32_t stack_size, uint32_t thread_id);
void eh_run_guest_callback(uint32_t guest_fn_va, uint32_t r3 = 0, uint32_t r4 = 0,
                           uint32_t r5 = 0, uint32_t r6 = 0);
uint32_t eh_wait_single_object(const std::shared_ptr<EhObject>& obj, int64_t* timeout_100ns);
void eh_signal_object(const std::shared_ptr<EhObject>& obj);

void eh_gpu_on_wptr_write(uint32_t new_wptr);
void eh_gpu_trigger_interrupt(uint32_t source);

}

namespace eh {
extern std::atomic<uint32_t> g_export_timing;
uint64_t export_timing_now() noexcept;
void export_timing_done(const char* name, uint64_t t0_us) noexcept;
inline void eh_trace_export(const char* name, const PPCContext& ctx) noexcept {
  const uint32_t slot = current_thread().watch_slot;
  if (slot < kMaxWatchThreads) {
    auto& w = g_thread_watch[slot];
    w.last_sc.store(name, std::memory_order_relaxed);
    w.last_lr.store(static_cast<uint32_t>(ctx.lr), std::memory_order_relaxed);
    w.last_r3.store(ctx.r3.u32, std::memory_order_relaxed);
    w.sc_count.store(w.sc_count.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
  } else {
    EhKernel::instance().telemetry().syscalls_total.fetch_add(1, std::memory_order_relaxed);
  }
}
}

#define EH_EXPORT(name)                                                                            \
  static void eh_impl_##name([[maybe_unused]] PPCContext& __restrict ctx,                          \
                             [[maybe_unused]] uint8_t* base);                                      \
  extern "C" void __imp__##name([[maybe_unused]] PPCContext& __restrict ctx,                       \
                                [[maybe_unused]] uint8_t* base) {                                  \
    ::eh::eh_trace_export(#name, ctx);                                                             \
    if (::eh::g_export_timing.load(std::memory_order_relaxed) == 0u) {                             \
      eh_impl_##name(ctx, base);                                                                   \
      return;                                                                                      \
    }                                                                                              \
    const uint64_t eh_export_t0 = ::eh::export_timing_now();                                       \
    eh_impl_##name(ctx, base);                                                                     \
    ::eh::export_timing_done(#name, eh_export_t0);                                                 \
  }                                                                                                \
  static void eh_impl_##name([[maybe_unused]] PPCContext& __restrict ctx,                          \
                             [[maybe_unused]] uint8_t* base)
