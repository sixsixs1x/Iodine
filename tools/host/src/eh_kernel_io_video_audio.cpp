#include <eh_gpu_frontend.hpp>

namespace eh {
void on_gpu_fence() noexcept;
void eh_gpu_on_occlusion_query(uint8_t* base, uint32_t phys_va, bool is_end);
void eh_gpu_flush_midframe_if_pending(uint64_t upcoming_swap_idx);
}
#include <eh_kernel.hpp>
#include <rex/chrono/clock.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/threading.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

extern "C" {
int32_t eh_host_vfs_open(const char* guest_path, uint32_t create_disp, uint64_t* out_size,
                         int32_t* out_is_dir);
int32_t eh_host_vfs_stat(const char* guest_path, uint64_t* out_size, int32_t* out_is_dir);
int32_t eh_host_vfs_pread(const char* guest_path, uint64_t offset, uint8_t* dst, uint32_t len);
int32_t eh_host_vfs_pwrite(const char* guest_path, uint64_t offset, const uint8_t* src, uint32_t len);
int32_t eh_host_vfs_readdir(const char* guest_dir, const char* wildcard, char* dst_buf,
                            uint32_t dst_cap);
void eh_host_vfs_close(int32_t fd);
int32_t eh_host_vfs_flush(const char* guest_path);
int32_t eh_host_vfs_truncate(const char* guest_path, uint64_t new_size);
int32_t eh_host_vfs_delete(const char* guest_path, int32_t recursive);
int32_t eh_host_vfs_rename(const char* old_path, const char* new_path, int32_t replace_existing);

void eh_host_gpu_on_pm4_batch(const uint32_t* words_be, uint32_t word_count);
void eh_host_gpu_on_swap(uint32_t front_buf_va, uint32_t width, uint32_t height, uint64_t swap_idx);

void eh_host_audio_submit_frame(const uint8_t* frame_bytes, uint32_t byte_len);
}

namespace eh {
namespace atrace {

thread_local bool t_in_pump = false;
thread_local uint64_t t_pump_wait_us = 0;

inline uint64_t now_us() noexcept {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

inline void atomic_max(std::atomic<uint32_t>& a, uint32_t v) noexcept {
  uint32_t prev = a.load(std::memory_order_relaxed);
  while (v > prev && !a.compare_exchange_weak(prev, v, std::memory_order_relaxed)) {}
}

template <typename T, uint32_t N>
struct Ring {
  static_assert((N & (N - 1)) == 0, "ring size must be a power of two");
  static_assert(std::is_trivially_copyable_v<T> && sizeof(T) % 8 == 0, "record must be 8-byte words");
  static constexpr uint32_t W = sizeof(T) / 8;
  static constexpr uint64_t kBusy = ~0ull;
  std::atomic<uint64_t> head{0};
  std::atomic<uint64_t> seq[N];
  std::atomic<uint64_t> words[N][W];
  void push(const T& v) noexcept {
    uint64_t tmp[W];
    std::memcpy(tmp, &v, sizeof(T));
    const uint64_t i = head.fetch_add(1, std::memory_order_relaxed);
    const uint32_t s = static_cast<uint32_t>(i & (N - 1));
    uint64_t cur = seq[s].load(std::memory_order_relaxed);
    for (;;) {
      if (cur != kBusy &&
          seq[s].compare_exchange_weak(cur, kBusy, std::memory_order_acquire, std::memory_order_relaxed)) {
        break;
      }
      if (cur == kBusy) {
        std::this_thread::yield();
        cur = seq[s].load(std::memory_order_relaxed);
      }
    }
    std::atomic_thread_fence(std::memory_order_release);
    for (uint32_t w = 0; w < W; ++w) words[s][w].store(tmp[w], std::memory_order_relaxed);
    seq[s].store(i + 1, std::memory_order_release);
  }
  template <typename F>
  void for_each_recent(uint64_t since_us, F&& f) const noexcept {
    const uint64_t h = head.load(std::memory_order_acquire);
    const uint64_t n = std::min<uint64_t>(h, N);
    for (uint64_t k = h - n; k != h; ++k) {
      const uint32_t s = static_cast<uint32_t>(k & (N - 1));
      if (seq[s].load(std::memory_order_acquire) != k + 1) continue;
      uint64_t tmp[W];
      for (uint32_t w = 0; w < W; ++w) tmp[w] = words[s][w].load(std::memory_order_relaxed);
      std::atomic_thread_fence(std::memory_order_acquire);
      if (seq[s].load(std::memory_order_relaxed) != k + 1) continue;
      T copy;
      std::memcpy(&copy, tmp, sizeof(T));
      if (copy.t < since_us) continue;
      f(copy);
    }
  }
};

struct CbRec { uint64_t t; uint32_t dur_us; uint32_t wait_us; int32_t fill; uint32_t flags; };
struct SubRec { uint64_t t; uint32_t peak_milli; uint32_t repeat_dist; int32_t fill; uint32_t pad; };
struct ReadRec { uint64_t t; uint64_t offset; uint32_t dur_us; uint32_t req; uint32_t got; uint32_t tid; uint32_t path_id; uint32_t flags; uint32_t lr; uint32_t pad; };
struct KickBin {
  std::atomic<uint64_t> epoch{0};
  std::atomic<uint32_t> count{0};
  std::atomic<uint32_t> total_us{0};
  std::atomic<uint32_t> max_us{0};
  std::atomic<uint32_t> in_pump{0};
};
constexpr uint64_t kKickBinUs = 50000;
constexpr uint32_t kKickBins = 256;

constexpr uint32_t kCbRefill = 1u;
constexpr uint32_t kCbCatchup = 2u;
constexpr uint32_t kCbPaced = 4u;
constexpr uint32_t kRdAsyncHandle = 1u;
constexpr uint32_t kRdApc = 2u;
constexpr uint32_t kRdEvent = 4u;
constexpr uint32_t kRdIocp = 8u;
constexpr uint32_t kRdScatter = 16u;
constexpr uint32_t kRdInPump = 32u;
constexpr uint32_t kRdShort = 64u;
constexpr uint32_t kKickInPump = 1u;

Ring<CbRec, 2048> g_cb;
Ring<SubRec, 2048> g_sub;
Ring<ReadRec, 2048> g_reads;
KickBin g_kick_bins[kKickBins];

struct SleepRec { uint64_t t; uint32_t req_us; uint32_t act_us; uint32_t kind_status; uint32_t sig_tid; uint32_t sig_lat_us;
                  uint32_t sc_delta; uint32_t cs_us; uint32_t cs_n; uint32_t tbl_us; uint32_t kern_us; uint32_t top_us;
                  uint32_t top_name; };
thread_local uint64_t t_cs_us = 0, t_cs_n = 0, t_tbl_us = 0, t_sc_last = 0;
thread_local uint64_t t_kern_us = 0, t_top_us = 0, t_wait_in_export_us = 0;
thread_local const char* t_top_name = nullptr;
struct ExportAcc { std::atomic<const char*> name{nullptr}; std::atomic<uint64_t> n{0}; std::atomic<uint64_t> us{0}; std::atomic<uint32_t> max_us{0}; };
constexpr uint32_t kExportAcc = 64u;
ExportAcc g_export_acc[64][kExportAcc];
std::atomic<uint64_t> g_cs_contended{0}, g_cs_block_us{0}, g_cs_tbl_us{0};
constexpr uint32_t kSlpDelay = 1u, kSlpWaitOne = 2u, kSlpWaitMany = 3u;
constexpr uint32_t kSlpInfinite = 0xFFFFFFFFu;
constexpr uint32_t kSlpSlots = 64u;
Ring<SleepRec, 512> g_sleeps[kSlpSlots];
struct SleepAgg {
  std::atomic<uint64_t> n[3];
  std::atomic<uint64_t> hist[3][8];
  std::atomic<uint32_t> max_us[3];
};
SleepAgg g_sleep_agg[kSlpSlots];
std::atomic<uint64_t> g_delay_abs{0};
std::atomic<uint64_t> g_wait_many_abs{0};

struct SigSlot { std::atomic<uintptr_t> key{0}; std::atomic<uint32_t> tid{0}; std::atomic<uint64_t> us{0}; };
constexpr uint32_t kSigSlots = 4096u;
SigSlot g_sig[kSigSlots];
inline uint32_t sig_index(const void* p) noexcept {
  uint64_t x = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
  x ^= x >> 7;
  x *= 0x9E3779B97F4A7C15ull;
  return static_cast<uint32_t>(x >> 52) & (kSigSlots - 1u);
}
std::mutex g_export_names_mu;
std::vector<const char*> g_export_names;
uint32_t export_name_id(const char* name) {
  if (!name) return 0xFFFFFFFFu;
  std::lock_guard<std::mutex> lk(g_export_names_mu);
  for (uint32_t i = 0; i < g_export_names.size(); ++i) if (g_export_names[i] == name) return i;
  if (g_export_names.size() >= 1024u) return 0xFFFFFFFEu;
  g_export_names.push_back(name);
  return static_cast<uint32_t>(g_export_names.size() - 1u);
}
inline uint32_t sleep_bucket(uint64_t us) noexcept {
  static constexpr uint32_t kEdges[7] = {500, 1000, 2000, 4000, 8000, 16000, 32000};
  uint32_t b = 0;
  while (b < 7 && us >= kEdges[b]) ++b;
  return b;
}

std::atomic<uint64_t> g_gap_hist[8];
std::atomic<uint32_t> g_gap_max_us{0};
std::atomic<uint64_t> g_pump_spins{0};
std::atomic<uint64_t> g_pump_catchup{0};
std::atomic<uint64_t> g_pump_hold_us{0};
std::atomic<uint32_t> g_pump_wait_max_us{0};
std::atomic<uint64_t> g_repeat_blocks{0};
std::atomic<uint32_t> g_read_max_us{0};
std::atomic<uint64_t> g_reads_slow{0};
std::atomic<uint64_t> g_reads_in_pump{0};
std::atomic<uint32_t> g_kick_max_us{0};
std::atomic<uint64_t> g_kick_us_total{0};
std::atomic<uint64_t> g_kicks_in_pump{0};
std::atomic<int32_t> g_pump_mode{1};

std::mutex g_path_mu;
std::unordered_map<std::string, uint32_t> g_path_ids;
std::vector<std::string> g_path_names;

uint32_t path_id(const std::string& path) {
  std::lock_guard<std::mutex> lk(g_path_mu);
  auto it = g_path_ids.find(path);
  if (it != g_path_ids.end()) return it->second;
  if (g_path_names.size() >= 4096u) return 0xFFFFu;
  const size_t slash = path.find_last_of("\\/:");
  std::string name = (slash == std::string::npos) ? path : path.substr(slash + 1);
  for (char& c : name) {
    if (c == '"' || c == '\\' || static_cast<unsigned char>(c) < 0x20) c = '_';
  }
  const uint32_t id = static_cast<uint32_t>(g_path_names.size());
  g_path_names.push_back(std::move(name));
  g_path_ids.emplace(path, id);
  return id;
}

void note_gap(uint32_t gap_us) noexcept {
  static constexpr uint32_t kEdges[7] = {1000, 2500, 4500, 6200, 8000, 12000, 25000};
  uint32_t b = 0;
  while (b < 7 && gap_us >= kEdges[b]) ++b;
  g_gap_hist[b].fetch_add(1, std::memory_order_relaxed);
  atomic_max(g_gap_max_us, gap_us);
}

void note_read(uint64_t t0, uint64_t offset, uint32_t req, uint32_t got, uint32_t tid,
               uint32_t lr, const std::string& path, uint32_t flags) {
  const uint32_t dur = static_cast<uint32_t>(std::min<uint64_t>(now_us() - t0, 0xFFFFFFFFull));
  if (t_in_pump) {
    flags |= kRdInPump;
    g_reads_in_pump.fetch_add(1, std::memory_order_relaxed);
  }
  if (got < req) flags |= kRdShort;
  atomic_max(g_read_max_us, dur);
  if (dur > 20000u) g_reads_slow.fetch_add(1, std::memory_order_relaxed);
  g_reads.push(ReadRec{t0, offset, dur, req, got, tid, path_id(path), flags, lr, 0u});
}

}

bool audio_trace_in_pump() noexcept { return atrace::t_in_pump; }
void audio_trace_add_pump_wait(uint64_t us) noexcept { atrace::t_pump_wait_us += us; }
uint64_t audio_trace_now_us() noexcept { return atrace::now_us(); }
void audio_trace_note_kick(uint64_t t0, uint32_t cid, uint32_t tid) noexcept {
  const uint32_t dur = static_cast<uint32_t>(std::min<uint64_t>(atrace::now_us() - t0, 0xFFFFFFFFull));
  uint32_t flags = 0;
  if (atrace::t_in_pump) {
    flags |= atrace::kKickInPump;
    atrace::g_kicks_in_pump.fetch_add(1, std::memory_order_relaxed);
  }
  atrace::atomic_max(atrace::g_kick_max_us, dur);
  atrace::g_kick_us_total.fetch_add(dur, std::memory_order_relaxed);
  (void)cid;
  (void)tid;
  const uint64_t ep = t0 / atrace::kKickBinUs + 1;
  atrace::KickBin& kb = atrace::g_kick_bins[ep % atrace::kKickBins];
  uint64_t old = kb.epoch.load(std::memory_order_relaxed);
  if (old != ep && kb.epoch.compare_exchange_strong(old, ep, std::memory_order_relaxed)) {
    kb.count.store(0, std::memory_order_relaxed);
    kb.total_us.store(0, std::memory_order_relaxed);
    kb.max_us.store(0, std::memory_order_relaxed);
    kb.in_pump.store(0, std::memory_order_relaxed);
  }
  kb.count.fetch_add(1, std::memory_order_relaxed);
  kb.total_us.fetch_add(dur, std::memory_order_relaxed);
  atrace::atomic_max(kb.max_us, dur);
  if (flags) kb.in_pump.fetch_add(1, std::memory_order_relaxed);
}
std::atomic<uint32_t> g_export_timing{0};
uint64_t export_timing_now() noexcept { return atrace::now_us(); }
void export_timing_done(const char* name, uint64_t t0_us) noexcept {
  using namespace atrace;
  const uint64_t now = now_us();
  uint64_t us = now > t0_us ? now - t0_us : 0;
  us = us > t_wait_in_export_us ? us - t_wait_in_export_us : 0;
  t_wait_in_export_us = 0;
  t_kern_us += us;
  if (us > t_top_us) {
    t_top_us = us;
    t_top_name = name;
  }
  const uint32_t slot = current_thread().watch_slot;
  if (slot >= 64u) return;
  const uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(name) >> 3) * 2654435761u) & (kExportAcc - 1u);
  for (uint32_t k = 0; k < kExportAcc; ++k) {
    ExportAcc& e = g_export_acc[slot][(h + k) & (kExportAcc - 1u)];
    const char* cur = e.name.load(std::memory_order_acquire);
    if (cur == nullptr) {
      if (!e.name.compare_exchange_strong(cur, name, std::memory_order_acq_rel) && cur != name) continue;
    } else if (cur != name) {
      continue;
    }
    e.n.fetch_add(1, std::memory_order_relaxed);
    e.us.fetch_add(us, std::memory_order_relaxed);
    atomic_max(e.max_us, static_cast<uint32_t>(std::min<uint64_t>(us, 0xFFFFFFFFull)));
    return;
  }
}
void sleep_trace_add_block(uint32_t kind, uint64_t us) noexcept {
  if (kind == 0) {
    atrace::t_cs_us += us;
    ++atrace::t_cs_n;
    atrace::g_cs_contended.fetch_add(1, std::memory_order_relaxed);
    atrace::g_cs_block_us.fetch_add(us, std::memory_order_relaxed);
  } else {
    atrace::t_tbl_us += us;
    atrace::g_cs_tbl_us.fetch_add(us, std::memory_order_relaxed);
  }
}
void sleep_trace_note_signal(const void* obj) noexcept {
  if (!obj) return;
  atrace::SigSlot& s = atrace::g_sig[atrace::sig_index(obj)];
  s.us.store(0, std::memory_order_relaxed);
  s.key.store(reinterpret_cast<uintptr_t>(obj), std::memory_order_relaxed);
  s.tid.store(current_thread().thread_id, std::memory_order_relaxed);
  s.us.store(atrace::now_us(), std::memory_order_release);
}
void sleep_trace_note_abs(uint32_t kind) noexcept {
  (kind == atrace::kSlpDelay ? atrace::g_delay_abs : atrace::g_wait_many_abs).fetch_add(1, std::memory_order_relaxed);
}
void sleep_trace_note_wait(uint32_t kind, uint64_t t0_us, int64_t req_us, uint32_t status,
                           const void* sig_obj) noexcept {
  using namespace atrace;
  const uint32_t slot = current_thread().watch_slot;
  if (slot >= kSlpSlots) return;
  const uint64_t now = now_us();
  const uint64_t act = now > t0_us ? now - t0_us : 0;
  const bool timed_out = (status == kStatusTimeout);
  uint32_t sig_tid = 0, sig_lat = 0;
  int metric = -1;
  uint64_t value = 0;
  if (kind == kSlpDelay || timed_out) {
    metric = (kind == kSlpDelay) ? 0 : 1;
    value = (req_us >= 0 && act > static_cast<uint64_t>(req_us)) ? act - static_cast<uint64_t>(req_us) : 0;
  } else if (sig_obj) {
    const SigSlot& s = g_sig[sig_index(sig_obj)];
    const uint64_t su = s.us.load(std::memory_order_acquire);
    const uintptr_t key = s.key.load(std::memory_order_relaxed);
    const uint32_t tid = s.tid.load(std::memory_order_relaxed);
    if (su != 0 && key == reinterpret_cast<uintptr_t>(sig_obj) && s.us.load(std::memory_order_relaxed) == su &&
        su >= t0_us && su <= now) {
      sig_tid = tid;
      sig_lat = static_cast<uint32_t>(std::min<uint64_t>(now - su, 0xFFFFFFFEull));
      metric = 2;
      value = now - su;
    }
  }
  if (metric >= 0) {
    SleepAgg& a = g_sleep_agg[slot];
    a.n[metric].fetch_add(1, std::memory_order_relaxed);
    a.hist[metric][sleep_bucket(value)].fetch_add(1, std::memory_order_relaxed);
    atomic_max(a.max_us[metric], static_cast<uint32_t>(std::min<uint64_t>(value, 0xFFFFFFFFull)));
  }
  const uint32_t req32 = req_us < 0 ? kSlpInfinite : static_cast<uint32_t>(std::min<int64_t>(req_us, 0xFFFFFFFEll));
  const uint64_t sc = g_thread_watch[slot].sc_count.load(std::memory_order_relaxed);
  const uint32_t sc_delta = static_cast<uint32_t>(std::min<uint64_t>(sc - t_sc_last, 0xFFFFFFFFull));
  t_sc_last = sc;
  auto c32 = [](uint64_t v) { return static_cast<uint32_t>(std::min<uint64_t>(v, 0xFFFFFFFFull)); };
  g_sleeps[slot].push(SleepRec{now, req32, c32(act), (kind << 24) | (status & 0xFFFFFFu), sig_tid, sig_lat,
                               sc_delta, c32(t_cs_us), c32(t_cs_n), c32(t_tbl_us), c32(t_kern_us), c32(t_top_us),
                               export_name_id(t_top_name)});
  t_cs_us = t_cs_n = t_tbl_us = 0;
  t_kern_us = t_top_us = 0;
  t_top_name = nullptr;
  t_wait_in_export_us += act;
}

void audio_set_pump_mode(int32_t mode) noexcept {
  atrace::g_pump_mode.store((mode >= 0 && mode <= 2) ? mode : 1, std::memory_order_relaxed);
}

std::string audio_trace_telemetry_json(bool reset_max) {
  using namespace atrace;
  auto take_or_peek = [reset_max](std::atomic<uint32_t>& a) noexcept -> uint32_t {
    return reset_max ? a.exchange(0, std::memory_order_relaxed) : a.load(std::memory_order_relaxed);
  };
  std::ostringstream os;
  os << "\"audioPumpMode\":" << g_pump_mode.load(std::memory_order_relaxed) << ",\"audioPumpGapHist\":[";
  for (int i = 0; i < 8; ++i) os << (i ? "," : "") << g_gap_hist[i].load(std::memory_order_relaxed);
  os << "],\"audioPumpGapMaxUs\":" << take_or_peek(g_gap_max_us)
     << ",\"audioPumpSpins\":" << g_pump_spins.load(std::memory_order_relaxed)
     << ",\"audioPumpCatchup\":" << g_pump_catchup.load(std::memory_order_relaxed)
     << ",\"audioPumpHoldUs\":" << g_pump_hold_us.load(std::memory_order_relaxed)
     << ",\"audioPumpWaitMaxUs\":" << take_or_peek(g_pump_wait_max_us)
     << ",\"audioRepeatBlocks\":" << g_repeat_blocks.load(std::memory_order_relaxed)
     << ",\"vfsReadMaxUs\":" << take_or_peek(g_read_max_us)
     << ",\"vfsReadsSlow\":" << g_reads_slow.load(std::memory_order_relaxed)
     << ",\"vfsReadsInPump\":" << g_reads_in_pump.load(std::memory_order_relaxed)
     << ",\"xmaKickMaxUs\":" << take_or_peek(g_kick_max_us)
     << ",\"xmaKickUsTotal\":" << g_kick_us_total.load(std::memory_order_relaxed)
     << ",\"xmaKicksInPump\":" << g_kicks_in_pump.load(std::memory_order_relaxed)
     << ",\"sleepDelayAbs\":" << g_delay_abs.load(std::memory_order_relaxed)
     << ",\"waitManyAbs\":" << g_wait_many_abs.load(std::memory_order_relaxed)
     << ",\"csContended\":" << g_cs_contended.load(std::memory_order_relaxed)
     << ",\"csBlockUs\":" << g_cs_block_us.load(std::memory_order_relaxed)
     << ",\"csTableUs\":" << g_cs_tbl_us.load(std::memory_order_relaxed);
  return os.str();
}

std::string audio_trace_dump(uint32_t window_ms) {
  using namespace atrace;
  const uint64_t now = now_us();
  const uint64_t since = now - std::min<uint64_t>(now, static_cast<uint64_t>(window_ms) * 1000ull);
  auto age = [now](uint64_t t) -> uint64_t { return t > now ? 0ull : now - t; };
  std::ostringstream os;
  std::vector<uint32_t> used_paths;
  os << "{\"nowUs\":" << now << ",\"windowMs\":" << window_ms
     << ",\"pumpMode\":" << g_pump_mode.load(std::memory_order_relaxed) << ",\"cb\":[";
  bool first = true;
  g_cb.for_each_recent(since, [&](const CbRec& r) {
    os << (first ? "" : ",") << "[" << age(r.t) << "," << r.dur_us << "," << r.wait_us << "," << r.fill << ","
       << r.flags << "]";
    first = false;
  });
  os << "],\"sub\":[";
  first = true;
  g_sub.for_each_recent(since, [&](const SubRec& r) {
    os << (first ? "" : ",") << "[" << age(r.t) << "," << r.peak_milli << "," << r.repeat_dist << "," << r.fill << ","
       << r.pad << "]";
    first = false;
  });
  os << "],\"sleepThreads\":[";
  first = true;
  for (uint32_t s = 0; s < kSlpSlots; ++s) {
    const uint32_t tid = g_thread_watch[s].tid.load(std::memory_order_relaxed);
    if (!tid) continue;
    const SleepAgg& a = g_sleep_agg[s];
    os << (first ? "" : ",") << "[" << s << "," << tid << "," << g_thread_watch[s].entry_va.load(std::memory_order_relaxed);
    for (int m = 0; m < 3; ++m) {
      os << "," << a.n[m].load(std::memory_order_relaxed) << "," << a.max_us[m].load(std::memory_order_relaxed);
      for (int b = 0; b < 8; ++b) os << "," << a.hist[m][b].load(std::memory_order_relaxed);
    }
    os << "]";
    first = false;
  }
  os << "],\"sleeps\":[";
  first = true;
  for (uint32_t s = 0; s < kSlpSlots; ++s) {
    g_sleeps[s].for_each_recent(since, [&](const SleepRec& r) {
      os << (first ? "" : ",") << "[" << age(r.t) << "," << s << "," << (r.kind_status >> 24) << ","
         << (r.kind_status & 0xFFFFFFu) << "," << (r.req_us == kSlpInfinite ? -1ll : static_cast<long long>(r.req_us))
         << "," << r.act_us << "," << r.sig_tid << "," << r.sig_lat_us << "," << r.sc_delta << "," << r.cs_us << ","
         << r.cs_n << "," << r.tbl_us << "," << r.kern_us << "," << r.top_us << "," << r.top_name << "]";
      first = false;
    });
  }
  os << "],\"exportTiming\":" << g_export_timing.load(std::memory_order_relaxed) << ",\"exportNames\":[";
  {
    std::lock_guard<std::mutex> lk(g_export_names_mu);
    for (uint32_t i = 0; i < g_export_names.size(); ++i) os << (i ? "," : "") << "\"" << g_export_names[i] << "\"";
  }
  os << "],\"exportTime\":[";
  first = true;
  for (uint32_t s = 0; s < 64u; ++s) {
    for (uint32_t k = 0; k < kExportAcc; ++k) {
      const ExportAcc& e = g_export_acc[s][k];
      const char* nm = e.name.load(std::memory_order_acquire);
      if (!nm) continue;
      os << (first ? "" : ",") << "[" << s << ",\"" << nm << "\"," << e.n.load(std::memory_order_relaxed) << ","
         << e.us.load(std::memory_order_relaxed) << "," << e.max_us.load(std::memory_order_relaxed) << "]";
      first = false;
    }
  }
  os << "],\"reads\":[";
  first = true;
  g_reads.for_each_recent(since, [&](const ReadRec& r) {
    os << (first ? "" : ",") << "[" << age(r.t) << "," << r.dur_us << "," << r.req << "," << r.got << "," << r.tid
       << "," << r.path_id << "," << r.flags << "," << r.offset << "," << r.lr << "]";
    first = false;
    used_paths.push_back(r.path_id);
  });
  os << "],\"threadWatch\":[";
  first = true;
  for (uint32_t s = 0; s < kMaxWatchThreads; ++s) {
    const uint32_t tid = g_thread_watch[s].tid.load(std::memory_order_relaxed);
    if (!tid) continue;
    const char* lsc = g_thread_watch[s].last_sc.load(std::memory_order_relaxed);
    os << (first ? "" : ",") << "[" << s << "," << tid << ","
       << g_thread_watch[s].entry_va.load(std::memory_order_relaxed) << ",\""
       << (lsc ? lsc : "") << "\","
       << g_thread_watch[s].last_lr.load(std::memory_order_relaxed) << ","
       << g_thread_watch[s].last_r3.load(std::memory_order_relaxed) << ","
       << g_thread_watch[s].sc_count.load(std::memory_order_relaxed) << ","
       << g_thread_watch[s].exited.load(std::memory_order_relaxed) << "]";
    first = false;
  }
  os << "],\"kickBinUs\":" << kKickBinUs << ",\"kickBins\":[";
  first = true;
  {
    const uint64_t ep_now = now / kKickBinUs + 1;
    const uint64_t nb = std::min<uint64_t>(kKickBins - 1, (now - since) / kKickBinUs + 1);
    for (uint64_t ep = std::max<uint64_t>(1, ep_now - nb); ep <= ep_now; ++ep) {
      const KickBin& kb = g_kick_bins[ep % kKickBins];
      if (kb.epoch.load(std::memory_order_relaxed) != ep) continue;
      const uint64_t start = (ep - 1) * kKickBinUs;
      os << (first ? "" : ",") << "[" << (now > start ? now - start : 0) << "," << kb.count.load(std::memory_order_relaxed) << ","
         << kb.total_us.load(std::memory_order_relaxed) << "," << kb.max_us.load(std::memory_order_relaxed) << ","
         << kb.in_pump.load(std::memory_order_relaxed) << "]";
      first = false;
    }
  }
  os << "],\"paths\":{";
  std::sort(used_paths.begin(), used_paths.end());
  used_paths.erase(std::unique(used_paths.begin(), used_paths.end()), used_paths.end());
  {
    std::lock_guard<std::mutex> lk(g_path_mu);
    first = true;
    for (uint32_t id : used_paths) {
      if (id >= g_path_names.size()) continue;
      os << (first ? "" : ",") << "\"" << id << "\":\"" << g_path_names[id] << "\"";
      first = false;
    }
  }
  os << "}}";
  return os.str();
}

}

namespace eh {

namespace {

bool wildcard_match_ci(const char* text, const char* pat) {
  const char* s = text;
  const char* p = pat;
  const char* star_p = nullptr;
  const char* star_s = nullptr;
  while (*s) {
    if (*p == '?' || std::tolower(static_cast<unsigned char>(*p)) ==
                         std::tolower(static_cast<unsigned char>(*s))) {
      ++s;
      ++p;
    } else if (*p == '*') {
      star_p = p++;
      star_s = s;
    } else if (star_p) {
      p = star_p + 1;
      s = ++star_s;
    } else {
      return false;
    }
  }
  while (*p == '*') ++p;
  return *p == '\0';
}

std::string read_object_attributes_path(uint8_t* base, uint32_t oa_va) {
  if (!oa_va) return {};
  uint32_t root_h = g_ld32(base, oa_va + 0);
  uint32_t name_va = g_ld32(base, oa_va + 4);
  std::string rel = g_read_ansi_string(base, name_va);
  if (root_h != 0 && root_h != 0xFFFFFFFDu && root_h != 0xFFFFFFFFu) {
    auto root_obj = EhKernel::instance().get_object(root_h);
    if (root_obj && !root_obj->file_path.empty()) {
      std::string base_p = root_obj->file_path;
      if (!base_p.empty() && base_p.back() != '\\' && base_p.back() != '/') base_p.push_back('\\');
      return EhKernel::instance().resolve_guest_path(base_p + rel);
    }
  }
  return EhKernel::instance().resolve_guest_path(rel);
}

void write_io_status(uint8_t* base, uint32_t iosb_va, uint32_t status, uint32_t info) {
  if (!iosb_va) return;
  g_st32(base, iosb_va + 0, status);
  g_st32(base, iosb_va + 4, info);
}

}

namespace {

constexpr int32_t kSaveIpcDetached = -1;
constexpr int32_t kSaveIpcIdle = 0;
constexpr int32_t kSaveIpcReq = 1;
constexpr int32_t kSaveIpcResp = 2;

constexpr uint32_t kSaveOpStatOpen = 1u;
constexpr uint32_t kSaveOpRead = 2u;
constexpr uint32_t kSaveOpWrite = 3u;
constexpr uint32_t kSaveOpReaddir = 4u;
constexpr uint32_t kSaveOpFlush = 5u;
constexpr uint32_t kSaveOpTruncate = 6u;
constexpr uint32_t kSaveOpDelete = 7u;
constexpr uint32_t kSaveOpRename = 8u;

constexpr uint32_t kSaveIpcPathCap = 512u;
constexpr uint32_t kSaveIpcPayloadCap = 262144u;

struct alignas(64) EhSaveIpc {
  int32_t state = kSaveIpcDetached;
  uint32_t op = 0;
  uint32_t arg0 = 0;
  int32_t res0 = 0;
  uint32_t res1 = 0;
  uint32_t path1_len = 0;
  uint32_t path2_len = 0;
  uint32_t reserved = 0;
  uint64_t offset64 = 0;
  uint64_t res64 = 0;
  uint8_t path1[kSaveIpcPathCap]{};
  uint8_t path2[kSaveIpcPathCap]{};
  uint8_t pad[16]{};
  uint8_t payload[kSaveIpcPayloadCap]{};
};

static_assert(offsetof(EhSaveIpc, state) == 0u);
static_assert(offsetof(EhSaveIpc, op) == 4u);
static_assert(offsetof(EhSaveIpc, arg0) == 8u);
static_assert(offsetof(EhSaveIpc, res0) == 12u);
static_assert(offsetof(EhSaveIpc, res1) == 16u);
static_assert(offsetof(EhSaveIpc, path1_len) == 20u);
static_assert(offsetof(EhSaveIpc, path2_len) == 24u);
static_assert(offsetof(EhSaveIpc, offset64) == 32u);
static_assert(offsetof(EhSaveIpc, res64) == 40u);
static_assert(offsetof(EhSaveIpc, path1) == 48u);
static_assert(offsetof(EhSaveIpc, path2) == 560u);
static_assert(offsetof(EhSaveIpc, payload) == 1088u);
static_assert(sizeof(EhSaveIpc) == 263232u);

EhSaveIpc g_save_ipc;
std::mutex g_save_ipc_mu;
std::atomic<int32_t> g_save_synthetic_fd{100000};

std::mutex g_delete_on_close_mu;
std::unordered_map<uint32_t, std::string> g_delete_on_close;

bool is_save_path(const std::string& p) noexcept {
  if (p.size() < 5u) return false;
  return std::tolower(static_cast<unsigned char>(p[0])) == 's' &&
         std::tolower(static_cast<unsigned char>(p[1])) == 'a' &&
         std::tolower(static_cast<unsigned char>(p[2])) == 'v' &&
         std::tolower(static_cast<unsigned char>(p[3])) == 'e' && p[4] == ':';
}

bool save_ipc_attached() noexcept {
  return __atomic_load_n(&g_save_ipc.state, __ATOMIC_ACQUIRE) >= 0;
}

bool save_ipc_call_locked(uint32_t op, const std::string& p1, const std::string& p2,
                          uint32_t arg0, uint64_t offset64, const uint8_t* in_data,
                          uint32_t in_len, int32_t* out_res0, uint32_t* out_res1,
                          uint64_t* out_res64, uint8_t* out_buf, uint32_t out_cap) {
  auto& k = EhKernel::instance();
  int32_t cur = __atomic_load_n(&g_save_ipc.state, __ATOMIC_ACQUIRE);
  if (cur < 0) return false;
  while (cur != kSaveIpcIdle && !k.is_shutting_down()) {
    if (cur < 0) return false;
#if defined(__wasm_atomics__)
    __builtin_wasm_memory_atomic_wait32(&g_save_ipc.state, cur, 50'000'000LL);
#else
    std::this_thread::yield();
#endif
    cur = __atomic_load_n(&g_save_ipc.state, __ATOMIC_ACQUIRE);
  }
  if (cur != kSaveIpcIdle || k.is_shutting_down()) return false;

  const uint32_t l1 = static_cast<uint32_t>(std::min<size_t>(p1.size(), kSaveIpcPathCap));
  const uint32_t l2 = static_cast<uint32_t>(std::min<size_t>(p2.size(), kSaveIpcPathCap));
  g_save_ipc.op = op;
  g_save_ipc.arg0 = arg0;
  g_save_ipc.res0 = -1;
  g_save_ipc.res1 = 0;
  g_save_ipc.path1_len = l1;
  g_save_ipc.path2_len = l2;
  g_save_ipc.offset64 = offset64;
  g_save_ipc.res64 = 0;
  if (l1 > 0) std::memcpy(g_save_ipc.path1, p1.data(), l1);
  if (l2 > 0) std::memcpy(g_save_ipc.path2, p2.data(), l2);
  if (in_data && in_len > 0) {
    const uint32_t copy_in = std::min<uint32_t>(in_len, kSaveIpcPayloadCap);
    std::memcpy(g_save_ipc.payload, in_data, copy_in);
  }

  __atomic_store_n(&g_save_ipc.state, kSaveIpcReq, __ATOMIC_RELEASE);
#if defined(__wasm_atomics__)
  __builtin_wasm_memory_atomic_notify(&g_save_ipc.state, 1);
#endif

  cur = __atomic_load_n(&g_save_ipc.state, __ATOMIC_ACQUIRE);
  while (cur != kSaveIpcResp && !k.is_shutting_down()) {
    if (cur < 0) return false;
#if defined(__wasm_atomics__)
    __builtin_wasm_memory_atomic_wait32(&g_save_ipc.state, cur, 50'000'000LL);
#else
    std::this_thread::sleep_for(std::chrono::microseconds(100));
#endif
    cur = __atomic_load_n(&g_save_ipc.state, __ATOMIC_ACQUIRE);
  }
  if (cur != kSaveIpcResp) return false;

  const int32_t r0 = g_save_ipc.res0;
  const uint32_t r1 = g_save_ipc.res1;
  const uint64_t r64 = g_save_ipc.res64;
  if (out_buf && out_cap > 0 && r0 > 0) {
    const uint32_t take = std::min<uint32_t>(static_cast<uint32_t>(r0), std::min<uint32_t>(out_cap, kSaveIpcPayloadCap));
    std::memcpy(out_buf, g_save_ipc.payload, take);
  }
  __atomic_store_n(&g_save_ipc.state, kSaveIpcIdle, __ATOMIC_RELEASE);
#if defined(__wasm_atomics__)
  __builtin_wasm_memory_atomic_notify(&g_save_ipc.state, 1);
#endif

  if (out_res0) *out_res0 = r0;
  if (out_res1) *out_res1 = r1;
  if (out_res64) *out_res64 = r64;
  return true;
}

}

uint32_t save_ipc_ptr() noexcept {
  return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&g_save_ipc));
}

void save_ipc_wake_shutdown() noexcept {
#if defined(__wasm_atomics__)
  __builtin_wasm_memory_atomic_notify(&g_save_ipc.state, -1);
#endif
}

int32_t eh_vfs_open_path(const std::string& path, uint32_t disp_flags, uint64_t* out_size,
                         int32_t* out_is_dir) {
  if (is_save_path(path) && save_ipc_attached()) {
    std::lock_guard<std::mutex> lk(g_save_ipc_mu);
    int32_t r0 = -1;
    uint32_t r1 = 0;
    uint64_t r64 = 0;
    if (save_ipc_call_locked(kSaveOpStatOpen, path, "", disp_flags, 0, nullptr, 0, &r0, &r1, &r64,
                             nullptr, 0)) {
      if (r0 < 0) return -1;
      if (out_size) *out_size = r64;
      if (out_is_dir) *out_is_dir = static_cast<int32_t>(r1);
      return g_save_synthetic_fd.fetch_add(1, std::memory_order_relaxed);
    }
  }
  return eh_host_vfs_open(path.c_str(), disp_flags, out_size, out_is_dir);
}

int32_t eh_vfs_stat_path(const std::string& path, uint64_t* out_size, int32_t* out_is_dir) {
  if (is_save_path(path) && save_ipc_attached()) {
    std::lock_guard<std::mutex> lk(g_save_ipc_mu);
    int32_t r0 = -1;
    uint32_t r1 = 0;
    uint64_t r64 = 0;
    if (save_ipc_call_locked(kSaveOpStatOpen, path, "", 1u, 0, nullptr, 0, &r0, &r1, &r64, nullptr,
                             0)) {
      if (r0 < 0) return -1;
      if (out_size) *out_size = r64;
      if (out_is_dir) *out_is_dir = static_cast<int32_t>(r1);
      return 0;
    }
  }
  return eh_host_vfs_stat(path.c_str(), out_size, out_is_dir);
}

int32_t eh_vfs_pread_path(const std::string& path, uint64_t offset, uint8_t* dst, uint32_t len) {
  if (len == 0u) return 0;
  if (is_save_path(path) && save_ipc_attached()) {
    std::lock_guard<std::mutex> lk(g_save_ipc_mu);
    uint32_t done = 0;
    while (done < len) {
      const uint32_t chunk = std::min<uint32_t>(len - done, kSaveIpcPayloadCap);
      int32_t r0 = -1;
      if (!save_ipc_call_locked(kSaveOpRead, path, "", chunk, offset + done, nullptr, 0, &r0,
                                nullptr, nullptr, dst + done, chunk)) {
        return done > 0 ? static_cast<int32_t>(done) : -1;
      }
      if (r0 < 0) return done > 0 ? static_cast<int32_t>(done) : -1;
      if (r0 == 0) break;
      done += static_cast<uint32_t>(r0);
      if (static_cast<uint32_t>(r0) < chunk) break;
    }
    return static_cast<int32_t>(done);
  }
  return eh_host_vfs_pread(path.c_str(), offset, dst, len);
}

int32_t eh_vfs_pwrite_path(const std::string& path, uint64_t offset, const uint8_t* src,
                           uint32_t len) {
  if (len == 0u) return 0;
  if (is_save_path(path) && save_ipc_attached()) {
    std::lock_guard<std::mutex> lk(g_save_ipc_mu);
    uint32_t done = 0;
    while (done < len) {
      const uint32_t chunk = std::min<uint32_t>(len - done, kSaveIpcPayloadCap);
      int32_t r0 = -1;
      if (!save_ipc_call_locked(kSaveOpWrite, path, "", chunk, offset + done, src + done, chunk,
                                &r0, nullptr, nullptr, nullptr, 0)) {
        return done > 0 ? static_cast<int32_t>(done) : -1;
      }
      if (r0 < 0) return done > 0 ? static_cast<int32_t>(done) : -1;
      done += static_cast<uint32_t>(r0);
      if (static_cast<uint32_t>(r0) < chunk) break;
    }
    return static_cast<int32_t>(done);
  }
  return eh_host_vfs_pwrite(path.c_str(), offset, src, len);
}

int32_t eh_vfs_readdir_path(const std::string& dir, const std::string& wildcard, char* dst,
                            uint32_t cap) {
  if (is_save_path(dir) && save_ipc_attached()) {
    std::lock_guard<std::mutex> lk(g_save_ipc_mu);
    int32_t r0 = -1;
    if (save_ipc_call_locked(kSaveOpReaddir, dir, wildcard, 0, 0, nullptr, 0, &r0, nullptr,
                             nullptr, reinterpret_cast<uint8_t*>(dst), cap)) {
      return r0;
    }
  }
  return eh_host_vfs_readdir(dir.c_str(), wildcard.c_str(), dst, cap);
}

bool eh_vfs_flush_path(const std::string& path) {
  if (is_save_path(path) && save_ipc_attached()) {
    std::lock_guard<std::mutex> lk(g_save_ipc_mu);
    int32_t r0 = -1;
    if (save_ipc_call_locked(kSaveOpFlush, path, "", 0, 0, nullptr, 0, &r0, nullptr, nullptr,
                             nullptr, 0)) {
      return r0 >= 0;
    }
    return false;
  }
  return eh_host_vfs_flush(path.c_str()) >= 0;
}

bool eh_vfs_truncate_path(const std::string& path, uint64_t new_size) {
  if (is_save_path(path) && save_ipc_attached()) {
    std::lock_guard<std::mutex> lk(g_save_ipc_mu);
    int32_t r0 = -1;
    if (save_ipc_call_locked(kSaveOpTruncate, path, "", 0, new_size, nullptr, 0, &r0, nullptr,
                             nullptr, nullptr, 0)) {
      return r0 >= 0;
    }
    return false;
  }
  return eh_host_vfs_truncate(path.c_str(), new_size) >= 0;
}

bool eh_vfs_delete_path(const std::string& path, bool recursive) {
  if (is_save_path(path) && save_ipc_attached()) {
    std::lock_guard<std::mutex> lk(g_save_ipc_mu);
    int32_t r0 = -1;
    if (save_ipc_call_locked(kSaveOpDelete, path, "", recursive ? 1u : 0u, 0, nullptr, 0, &r0,
                             nullptr, nullptr, nullptr, 0)) {
      return r0 >= 0;
    }
    return false;
  }
  return eh_host_vfs_delete(path.c_str(), recursive ? 1 : 0) >= 0;
}

bool eh_vfs_rename_path(const std::string& old_path, const std::string& new_path,
                        bool replace_existing) {
  if (is_save_path(old_path) && is_save_path(new_path) && save_ipc_attached()) {
    std::lock_guard<std::mutex> lk(g_save_ipc_mu);
    int32_t r0 = -1;
    if (save_ipc_call_locked(kSaveOpRename, old_path, new_path, replace_existing ? 1u : 0u, 0,
                             nullptr, 0, &r0, nullptr, nullptr, nullptr, 0)) {
      return r0 >= 0;
    }
    return false;
  }
  return eh_host_vfs_rename(old_path.c_str(), new_path.c_str(), replace_existing ? 1 : 0) >= 0;
}

void set_file_delete_on_close(uint32_t handle, const std::string& path, bool del) {
  std::lock_guard<std::mutex> dlk(g_delete_on_close_mu);
  if (del) {
    g_delete_on_close[handle] = path;
  } else {
    g_delete_on_close.erase(handle);
  }
}

void on_file_handle_close(uint32_t handle) {
  std::string del_path;
  {
    std::lock_guard<std::mutex> lk(g_delete_on_close_mu);
    auto it = g_delete_on_close.find(handle);
    if (it != g_delete_on_close.end()) {
      del_path = std::move(it->second);
      g_delete_on_close.erase(it);
    }
  }
  if (!del_path.empty()) {
    eh_vfs_delete_path(del_path, false);
    return;
  }
  auto obj = EhKernel::instance().get_object(handle);
  if (obj && obj->type == EhObjType::File) {
    std::string fpath;
    {
      std::lock_guard<std::mutex> lk(obj->mu);
      fpath = obj->file_path;
    }
    if (is_save_path(fpath)) {
      eh_vfs_flush_path(fpath);
    }
  }
}

namespace {

void populate_dir_listing(const std::shared_ptr<EhObject>& obj, const std::string& pattern) {
  obj->dir_entries.clear();
  obj->dir_sizes.clear();
  obj->dir_is_dir.clear();
  obj->dir_cursor = 0;

  std::vector<char> buf(256 * 1024);
  int32_t n = eh_vfs_readdir_path(obj->file_path, pattern.empty() ? "*" : pattern,
                                  buf.data(), static_cast<uint32_t>(buf.size()));
  if (n <= 0) return;

  size_t pos = 0;
  while (pos < static_cast<size_t>(n)) {
    size_t eol = pos;
    while (eol < static_cast<size_t>(n) && buf[eol] != '\n') ++eol;
    std::string line(buf.data() + pos, eol - pos);
    pos = eol + 1;
    if (line.empty()) continue;
    size_t t1 = line.find('\t');
    size_t t2 = (t1 != std::string::npos) ? line.find('\t', t1 + 1) : std::string::npos;
    if (t1 == std::string::npos || t2 == std::string::npos) continue;
    std::string name = line.substr(0, t1);
    uint64_t sz = std::strtoull(line.substr(t1 + 1, t2 - t1 - 1).c_str(), nullptr, 10);
    bool is_dir = (line.substr(t2 + 1) == "1");
    if (pattern.empty() || wildcard_match_ci(name.c_str(), pattern.c_str())) {
      obj->dir_entries.push_back(std::move(name));
      obj->dir_sizes.push_back(sz);
      obj->dir_is_dir.push_back(is_dir);
    }
  }
}

std::mutex g_gpu_ring_mu;

}

void eh_wake_short_sleepers() noexcept;
void eh_wake_audio_pump() noexcept;

void eh_gpu_trigger_interrupt(uint32_t source) {
  static std::mutex s_gpu_irq_mu;
  std::lock_guard<std::mutex> lk(s_gpu_irq_mu);
  auto& k = EhKernel::instance();
  uint32_t cb = k.gpu_interrupt_cb.load(std::memory_order_acquire);
  uint32_t cb_ctx = k.gpu_interrupt_ctx.load(std::memory_order_acquire);
  if (cb != 0) {
    eh_run_guest_callback(cb, source, cb_ctx);
  }
}

namespace {

inline uint32_t pm4_gpu_swap(uint32_t val, uint32_t endian) noexcept {
  switch (endian & 3u) {
    case 1u:
      return ((val & 0x00FF00FFu) << 8) | ((val & 0xFF00FF00u) >> 8);
    case 2u:
      return __builtin_bswap32(val);
    case 3u:
      return (val << 16) | (val >> 16);
    default:
      return val;
  }
}

inline void pm4_write_phys_endian(uint8_t* base, uint32_t addr_with_endian, uint32_t val) noexcept {
  const uint32_t phys_va = kGuestPhysStart | ((addr_with_endian & ~3u) & 0x1FFFFFFFu);
  const uint32_t swapped = pm4_gpu_swap(val, addr_with_endian & 3u);
  *reinterpret_cast<volatile uint32_t*>(guest_ptr(base, phys_va)) = swapped;
  __atomic_thread_fence(__ATOMIC_RELEASE);
}

inline uint32_t pm4_read_phys_endian(uint8_t* base, uint32_t addr_with_endian) noexcept {
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
  const uint32_t phys_va = kGuestPhysStart | ((addr_with_endian & ~3u) & 0x1FFFFFFFu);
  const uint32_t raw = *reinterpret_cast<const volatile uint32_t*>(guest_ptr(base, phys_va));
  return pm4_gpu_swap(raw, addr_with_endian & 3u);
}

inline bool pm4_compare(uint32_t func, uint32_t value, uint32_t mask, uint32_t ref) noexcept {
  const uint32_t lhs = value & mask;
  switch (func & 7u) {
    case 0u: return false;
    case 1u: return lhs < ref;
    case 2u: return lhs <= ref;
    case 3u: return lhs == ref;
    case 4u: return lhs != ref;
    case 5u: return lhs >= ref;
    case 6u: return lhs > ref;
    case 7u: return true;
    default: return true;
  }
}

uint64_t g_cp_bin_select = 0xFFFFFFFFFFFFFFFFull;
uint64_t g_cp_bin_mask = 0xFFFFFFFFFFFFFFFFull;

void dispatch_gpu_interrupt_mask(EhKernel& k, uint8_t* base, uint32_t cpu_mask) {
  for (uint32_t cpu = 0; cpu < 6; ++cpu) {
    if ((cpu_mask >> cpu) & 1u) {
      auto& tls = current_thread();
      if (tls.kpcr_va == 0) {
        uint32_t sb = k.mem().alloc_stack(0x40000u);
        init_guest_thread_structures(sb, 0x40000u, 0xF800FF00u);
      }
      g_st8(base, tls.kpcr_va + 0x10C, static_cast<uint8_t>(cpu));
      eh_gpu_trigger_interrupt(1);
    }
  }
}

void execute_pm4_linear(EhKernel& k, uint8_t* base, const uint32_t* words, uint32_t count,
                        int depth, uint32_t& packets_out) {
  if (depth > 4) return;
  uint32_t i = 0;
  while (i < count && !k.is_shutting_down()) {
    const uint32_t hdr = words[i++];
    const uint32_t pkt_type = hdr >> 30;
    if (pkt_type == 2u) {
      ++packets_out;
      continue;
    }
    if (pkt_type == 0u) {
      const uint32_t n = ((hdr >> 16) & 0x3FFFu) + 1u;
      const uint32_t base_reg = hdr & 0x7FFFu;
      const bool one_reg = ((hdr >> 15) & 1u) != 0;
      auto& gpu = EhGpuFrontend::instance();
      for (uint32_t j = 0; j < n && i < count; ++j) {
        const uint32_t val = words[i++];
        const uint32_t reg = one_reg ? base_reg : (base_reg + j);
        k.gpu_reg_write(reg, val);
        gpu.write_reg(reg, val);
      }
      ++packets_out;
    } else if (pkt_type == 3u) {
      const uint32_t n = ((hdr >> 16) & 0x3FFFu) + 1u;
      const uint32_t opcode = (hdr >> 8) & 0x7Fu;
      const uint32_t avail = (i < count) ? std::min<uint32_t>(n, count - i) : 0u;
      const uint32_t* body = words + i;
      i += avail;

      if ((hdr & 1u) != 0 && (((g_cp_bin_select & g_cp_bin_mask) == 0) || opcode == 0x64u)) {
        ++packets_out;
        continue;
      }

      switch (opcode) {
        case 0x2Du:
          EhGpuFrontend::instance().on_set_constant(body, avail);
          break;
        case 0x55u:
        case 0x56u:
          EhGpuFrontend::instance().on_set_constant2(body, avail);
          break;
        case 0x2Fu:
          EhGpuFrontend::instance().on_load_alu_constant(base, body, avail);
          break;
        case 0x27u:
          EhGpuFrontend::instance().on_im_load(base, body, avail);
          break;
        case 0x2Bu:
          EhGpuFrontend::instance().on_im_load_immediate(body, avail);
          break;
        case 0x22u:
          EhGpuFrontend::instance().on_draw_indx(base, body, avail, true);
          break;
        case 0x36u:
          EhGpuFrontend::instance().on_draw_indx(base, body, avail, false);
          break;
        case 0x50u:
          k.telemetry().gpu_bin_mask_packets.fetch_add(1, std::memory_order_relaxed);
          if (avail >= 2) {
            g_cp_bin_mask = (static_cast<uint64_t>(body[0]) << 32) | body[1];
          }
          break;
        case 0x51u:
          k.telemetry().gpu_bin_select_packets.fetch_add(1, std::memory_order_relaxed);
          if (avail >= 2) {
            g_cp_bin_select = (static_cast<uint64_t>(body[0]) << 32) | body[1];
          }
          break;
        case 0x60u:
          k.telemetry().gpu_bin_mask_packets.fetch_add(1, std::memory_order_relaxed);
          if (avail >= 1) {
            g_cp_bin_mask = (g_cp_bin_mask & 0xFFFFFFFF00000000ull) | body[0];
          }
          break;
        case 0x61u:
          k.telemetry().gpu_bin_mask_packets.fetch_add(1, std::memory_order_relaxed);
          if (avail >= 1) {
            g_cp_bin_mask = (g_cp_bin_mask & 0xFFFFFFFFull) | (static_cast<uint64_t>(body[0]) << 32);
          }
          break;
        case 0x62u:
          k.telemetry().gpu_bin_select_packets.fetch_add(1, std::memory_order_relaxed);
          if (avail >= 1) {
            g_cp_bin_select = (g_cp_bin_select & 0xFFFFFFFF00000000ull) | body[0];
          }
          break;
        case 0x63u:
          k.telemetry().gpu_bin_select_packets.fetch_add(1, std::memory_order_relaxed);
          if (avail >= 1) {
            g_cp_bin_select = (g_cp_bin_select & 0xFFFFFFFFull) | (static_cast<uint64_t>(body[0]) << 32);
          }
          break;
        case 0x21u:
          if (avail >= 3) {
            const uint32_t rmw_info = body[0];
            const uint32_t and_mask = body[1];
            const uint32_t or_mask = body[2];
            const uint32_t reg = rmw_info & 0x1FFFu;
            uint32_t val = k.gpu_reg_read(reg);
            if ((rmw_info >> 31) & 1u) val &= k.gpu_reg_read(and_mask & 0x1FFFu);
            else val &= and_mask;
            if ((rmw_info >> 30) & 1u) val |= k.gpu_reg_read(or_mask & 0x1FFFu);
            else val |= or_mask;
            k.gpu_reg_write(reg, val);
            EhGpuFrontend::instance().write_reg(reg, val);
          }
          break;
        case 0x3Fu:
        case 0x37u:
          if (avail >= 2) {
            const uint32_t ib_phys = body[0] & ~3u;
            const uint32_t ib_words = body[1] & 0xFFFFFu;
            if (ib_words > 0 && ib_words <= (1u << 20)) {
              const uint32_t ib_va = kGuestPhysStart | (ib_phys & 0x1FFFFFFFu);
              static std::vector<uint32_t> s_ib_scratch[5];
              auto& ib = s_ib_scratch[depth];
              ib.resize(ib_words);
              const uint32_t* src = reinterpret_cast<const uint32_t*>(guest_ptr(base, ib_va));
              for (uint32_t w = 0; w < ib_words; ++w) {
                ib[w] = __builtin_bswap32(src[w]);
              }
              execute_pm4_linear(k, base, ib.data(), ib_words, depth + 1, packets_out);
            }
          }
          break;
        case 0x3Cu:
          if (avail >= 4) {
            const uint32_t wait_info = body[0];
            const uint32_t poll_addr = body[1];
            const uint32_t ref = body[2];
            const uint32_t mask = body[3];
            const bool is_mem = (wait_info & 0x10u) != 0;
            uint32_t spins = 0;
            while (!k.is_shutting_down()) {
              uint32_t val = 0;
              if (is_mem) {
                val = pm4_read_phys_endian(base, poll_addr);
              } else {
                if (poll_addr == 0x0A2Fu) {
                  k.gpu_reg_write(0x0A2Fu, k.gpu_reg_read(0x0A2Fu) & 0x7FFFFFFFu);
                }
                val = k.gpu_reg_read(poll_addr);
              }
              if (pm4_compare(wait_info, val, mask, ref)) break;
              if (is_mem && spins == 0) {
                eh_gpu_flush_midframe_if_pending(
                    k.telemetry().vd_swaps.load(std::memory_order_relaxed) + 1u);
              }
              if (spins == 500) {
                std::printf("[eh-gpu] WAIT_REG_MEM stalled: info=0x%X addr=0x%08X val=0x%08X mask=0x%08X ref=0x%08X\n",
                            wait_info, poll_addr, val, mask, ref);
                std::fflush(stdout);
              }
              if (++spins < 64) {
                std::this_thread::yield();
              } else {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
              }
            }
          }
          break;
        case 0x45u:
          if (avail >= 6) {
            const uint32_t wait_info = body[0];
            const uint32_t poll_addr = body[1];
            const uint32_t ref = body[2];
            const uint32_t mask = body[3];
            const uint32_t wr_addr = body[4];
            const uint32_t wr_data = body[5];
            uint32_t val = (wait_info & 0x10u) ? pm4_read_phys_endian(base, poll_addr)
                                               : k.gpu_reg_read(poll_addr);
            if (pm4_compare(wait_info, val, mask, ref)) {
              if (wait_info & 0x100u) {
                pm4_write_phys_endian(base, wr_addr, wr_data);
              } else {
                k.gpu_reg_write(wr_addr, wr_data);
                EhGpuFrontend::instance().write_reg(wr_addr, wr_data);
              }
            }
          }
          break;
        case 0x3Du:
          if (avail >= 2) {
            on_gpu_fence();
            const uint32_t addr0 = body[0];
            for (uint32_t w = 1; w < avail; ++w) {
              pm4_write_phys_endian(base, ((addr0 & ~3u) + ((w - 1u) << 2)) | (addr0 & 3u), body[w]);
            }
          }
          break;
        case 0x3Eu:
          if (avail >= 2) {
            uint32_t val = k.gpu_reg_read(body[0] & 0x7FFFu);
            pm4_write_phys_endian(base, body[1], val);
          }
          break;
        case 0x4Fu:
          if (avail >= 1) {
            on_gpu_fence();
            uint32_t cnt = k.gpu_event_counter.fetch_add(1, std::memory_order_relaxed) + 1u;
            pm4_write_phys_endian(base, body[0], cnt);
          }
          break;
        case 0x58u:
          if (avail >= 3) {
            on_gpu_fence();
            const uint32_t initiator = body[0];
            const uint32_t addr = body[1];
            const uint32_t val =
                (initiator >> 31) ? k.gpu_event_counter.load(std::memory_order_acquire) : body[2];
            pm4_write_phys_endian(base, addr, val);
          }
          break;
        case 0x5Au:
          if (avail >= 2) {
            const uint32_t addr = body[1] & ~3u;
            const uint32_t phys_va = kGuestPhysStart | (addr & 0x1FFFFFFFu);
            const uint16_t extents[6] = {0u, 1024u, 0u, 1024u, 0u, 1u};
            for (uint32_t e = 0; e < 6; ++e) {
              g_st16(base, phys_va + e * 2u, extents[e]);
            }
            __atomic_thread_fence(__ATOMIC_RELEASE);
          }
          break;
        case 0x5Bu:
        {
          uint32_t sc_addr = k.gpu_reg_read(0x2325u);
          if (sc_addr) {
            uint32_t phys_va = kGuestPhysStart | (sc_addr & 0x1FFFFFFFu);
            bool is_end_zpass = (g_ld32(base, phys_va + 16) == 0xFFFFFEEDu) &&
                                (g_ld32(base, phys_va + 20) == 0xFFFFFEEDu);
            bool is_end_zfail = (g_ld32(base, phys_va + 8) == 0xFFFFFEEDu) &&
                                (g_ld32(base, phys_va + 12) == 0xFFFFFEEDu);
            eh_gpu_on_occlusion_query(base, phys_va, is_end_zpass || is_end_zfail);
          }
          break;
        }
        case 0x54u:
          if (avail >= 1) {
            on_gpu_fence();
            dispatch_gpu_interrupt_mask(k, base, body[0] & 0x3Fu);
          }
          break;
        case 0x64u:
          if (avail >= 4 && body[0] == 0x53574150u ) {
            uint64_t swap_idx = k.telemetry().vd_swaps.fetch_add(1, std::memory_order_relaxed) + 1;
            uint32_t cur_in = (avail >= 5)
                                  ? body[4]
                                  : static_cast<uint32_t>(k.telemetry().input_polls_port0.load(std::memory_order_relaxed));
            uint32_t prev_in = static_cast<uint32_t>(
                k.telemetry().last_swap_input_polls.exchange(static_cast<uint64_t>(cur_in), std::memory_order_relaxed));
            if (static_cast<int32_t>(cur_in - prev_in) > 0) {
              k.telemetry().vd_swaps_with_input_poll.fetch_add(1, std::memory_order_relaxed);
              k.telemetry().cur_swaps_without_input_poll.store(0, std::memory_order_relaxed);
            } else {
              uint32_t streak = k.telemetry().cur_swaps_without_input_poll.fetch_add(1, std::memory_order_relaxed) + 1;
              uint32_t prev_max = k.telemetry().drive_max_swaps_without_input_poll.load(std::memory_order_relaxed);
              while (streak > prev_max &&
                     !k.telemetry().drive_max_swaps_without_input_poll.compare_exchange_weak(
                         prev_max, streak, std::memory_order_relaxed)) {}
            }
            if (k.telemetry().boot_stage.load() < 4) k.telemetry().boot_stage.store(4);
            uint32_t front = body[1];
            uint32_t w = body[2] ? body[2] : 1280u;
            uint32_t h = body[3] ? body[3] : 720u;
            if (swap_idx <= 5 || (swap_idx % 30) == 0) {
              std::printf("[eh-gpu] VdSwap #%llu front=0x%08X %ux%u (pm4=%llu kicks=%llu)\n",
                          static_cast<unsigned long long>(swap_idx), front, w, h,
                          static_cast<unsigned long long>(k.telemetry().gpu_pm4_packets.load()),
                          static_cast<unsigned long long>(k.telemetry().gpu_ring_kicks.load()));
            }
            EhGpuFrontend::instance().on_swap(front, w, h, swap_idx);
            k.gpu_event_counter.fetch_add(1, std::memory_order_release);
            eh_host_gpu_on_swap(front, w, h, swap_idx);
            eh_wake_short_sleepers();
            eh_wake_audio_pump();
          }
          break;
        default:
          break;
      }
      ++packets_out;
    } else {
      ++packets_out;
    }
  }
}

}

void eh_gpu_cp_on_exit() noexcept;

namespace {

std::mutex g_gpu_cp_mu;
std::condition_variable g_gpu_cp_cv;
std::atomic<bool> g_gpu_cp_started{false};

void gpu_cp_worker_main() {
  auto& k = EhKernel::instance();
  uint32_t sb = k.mem().alloc_stack(0x40000u);
  init_guest_thread_structures(sb, 0x40000u, 0xF800FF00u);

  std::vector<uint32_t> pkt;
  pkt.reserve(256);

  while (!k.is_shutting_down()) {
    const uint32_t rb_base = k.gpu_rb_base.load(std::memory_order_acquire);
    const uint32_t rb_bytes = k.gpu_rb_size_bytes.load(std::memory_order_acquire);
    if (rb_base == 0 || rb_bytes == 0) {
      std::unique_lock<std::mutex> lk(g_gpu_cp_mu);
      g_gpu_cp_cv.wait_for(lk, std::chrono::milliseconds(2));
      continue;
    }
    const uint32_t rb_dwords = rb_bytes >> 2;
    const uint32_t mask = rb_dwords - 1u;
    uint32_t rptr = k.gpu_rb_rptr.load(std::memory_order_acquire) & mask;
    uint32_t wptr = k.gpu_rb_wptr.load(std::memory_order_acquire) & mask;
    if (rptr == wptr) {
      std::unique_lock<std::mutex> lk(g_gpu_cp_mu);
      g_gpu_cp_cv.wait_for(lk, std::chrono::milliseconds(2), [&] {
        return k.is_shutting_down() ||
               ((k.gpu_rb_rptr.load(std::memory_order_acquire) & mask) !=
                (k.gpu_rb_wptr.load(std::memory_order_acquire) & mask));
      });
      continue;
    }

    uint8_t* base = k.membase();
    while (rptr != wptr && !k.is_shutting_down()) {
      const uint32_t avail = (wptr - rptr) & mask;
      const uint32_t hdr = g_ld32(base, rb_base + (rptr << 2));
      const uint32_t pkt_type = hdr >> 30;
      uint32_t pkt_words = 1u;
      if (pkt_type == 0u || pkt_type == 3u) {
        pkt_words = 1u + (((hdr >> 16) & 0x3FFFu) + 1u);
      }
      if (pkt_words > avail) {
        wptr = k.gpu_rb_wptr.load(std::memory_order_acquire) & mask;
        if (pkt_words > ((wptr - rptr) & mask)) break;
      }

      pkt.resize(pkt_words);
      for (uint32_t j = 0; j < pkt_words; ++j) {
        pkt[j] = g_ld32(base, rb_base + (((rptr + j) & mask) << 2));
      }

      uint32_t packets = 0;
      execute_pm4_linear(k, base, pkt.data(), pkt_words, 0, packets);

      rptr = (rptr + pkt_words) & mask;
      k.gpu_rb_rptr.store(rptr, std::memory_order_release);
      k.telemetry().gpu_pm4_packets.fetch_add(packets, std::memory_order_relaxed);

      uint32_t wb_addr = k.gpu_rb_rptr_wb_addr.load(std::memory_order_acquire);
      if (wb_addr != 0) {
        uint32_t phys_va = kGuestPhysStart | (wb_addr & 0x1FFFFFFFu);
        g_st32(base, phys_va, rptr);
        __atomic_thread_fence(__ATOMIC_RELEASE);
      }

      wptr = k.gpu_rb_wptr.load(std::memory_order_acquire) & mask;
    }
    if (!k.is_shutting_down()) {
      eh_gpu_flush_midframe_if_pending(
          k.telemetry().vd_swaps.load(std::memory_order_relaxed) + 1u);
    }
  }
  eh_gpu_cp_on_exit();
}

}

void eh_gpu_wake_cp_for_shutdown() noexcept {
  g_gpu_cp_cv.notify_all();
}

bool eh_gpu_cp_was_started() noexcept {
  return g_gpu_cp_started.load(std::memory_order_acquire);
}

void eh_gpu_on_wptr_write(uint32_t ) {
  auto& k = EhKernel::instance();
  k.telemetry().gpu_ring_kicks.fetch_add(1, std::memory_order_relaxed);
  if (!g_gpu_cp_started.exchange(true)) {
    std::thread(gpu_cp_worker_main).detach();
  }
  g_gpu_cp_cv.notify_one();
}

}

namespace eh {

void eh_enqueue_user_apc(uint32_t tid, uint32_t routine, uint32_t arg1, uint32_t arg2, uint32_t arg3);
void eh_reset_object(const std::shared_ptr<EhObject>& obj);
void eh_wake_short_sleepers() noexcept;

namespace {

constexpr uint32_t kStatusPendingIo = 0x00000103u;
constexpr uint32_t kStatusCancelledIo = 0xC0000120u;
constexpr uint32_t kStatusAccessViolationIo = 0xC0000005u;

struct AsyncReadJob {
  std::shared_ptr<EhObject> file;
  std::shared_ptr<EhObject> event;
  uint8_t* base = nullptr;
  uint32_t iosb_va = 0;
  uint32_t buf_va = 0;
  std::vector<uint32_t> segs;
  bool is_scatter = false;
  uint64_t offset = 0;
  uint32_t to_read = 0;
  uint32_t apc_routine = 0;
  uint32_t apc_ctx = 0;
  uint32_t issuing_tid = 0;
  uint32_t issuing_lr = 0;
  uint64_t trace_t0 = 0;
  uint32_t trace_flags = 0;
};

uint32_t execute_read_job(const AsyncReadJob& job, uint32_t& out_got) {
  out_got = 0;
  if (job.to_read == 0) return kStatusSuccess;
  if (!job.is_scatter) {
    uint8_t* dst = guest_ptr(job.base, job.buf_va);
    uint32_t total_got = 0;
    while (total_got < job.to_read) {
      const uint32_t chunk = std::min<uint32_t>(job.to_read - total_got, 4u * 1024u * 1024u);
      const int32_t n = eh_vfs_pread_path(job.file->file_path, job.offset + total_got,
                                          dst + total_got, chunk);
      if (n < 0) {
        std::fprintf(stderr,
                     "[eh-vfs] NtReadFile I/O error path='%s' off=%llu req=%u got=%u tid=0x%08X\n",
                     job.file->file_path.c_str(),
                     static_cast<unsigned long long>(job.offset), job.to_read, total_got,
                     job.issuing_tid);
        std::fflush(stderr);
        out_got = total_got;
        return kStatusUnsuccessful;
      }
      if (n == 0) break;
      total_got += static_cast<uint32_t>(n);
    }
    if (total_got > 0) {
      eh_mark_phys_dirty_range(eh_fold_ea(job.buf_va), total_got);
    }
    out_got = total_got;
    return total_got == 0 ? kStatusEndOfFile : kStatusSuccess;
  }

  uint64_t cur_off = job.offset;
  uint32_t rem = job.to_read;
  uint32_t total_got = 0;
  bool read_err = false;
  bool hit_eof = false;
  for (uint32_t seg_va : job.segs) {
    if (rem == 0) break;
    uint8_t* dst = guest_ptr(job.base, seg_va);
    const uint32_t chunk = std::min<uint32_t>(rem, 0x1000u);
    uint32_t seg_got = 0;
    while (seg_got < chunk) {
      const int32_t n = eh_vfs_pread_path(job.file->file_path, cur_off, dst + seg_got,
                                          chunk - seg_got);
      if (n < 0) {
        read_err = true;
        break;
      }
      if (n == 0) {
        hit_eof = true;
        break;
      }
      seg_got += static_cast<uint32_t>(n);
      cur_off += static_cast<uint64_t>(n);
      total_got += static_cast<uint32_t>(n);
      rem -= static_cast<uint32_t>(n);
    }
    if (seg_got > 0) {
      eh_mark_phys_dirty_range(eh_fold_ea(seg_va), seg_got);
    }
    if (read_err || hit_eof) break;
  }
  out_got = total_got;
  if (read_err) {
    std::fprintf(stderr,
                 "[eh-vfs] NtReadFileScatter I/O error path='%s' off=%llu req=%u got=%u tid=0x%08X\n",
                 job.file->file_path.c_str(),
                 static_cast<unsigned long long>(job.offset), job.to_read, total_got,
                 job.issuing_tid);
    std::fflush(stderr);
    return kStatusUnsuccessful;
  }
  if (hit_eof && total_got == 0) return kStatusEndOfFile;
  return kStatusSuccess;
}

void complete_read_job_once(const AsyncReadJob& job, uint32_t final_status, uint32_t total_got,
                            bool record_read_telemetry) {
  auto& k = EhKernel::instance();
  uint32_t iocp_h = 0;
  uint32_t iocp_key = 0;
  {
    std::lock_guard<std::mutex> lk(job.file->mu);
    if (job.file->is_synchronous && final_status == kStatusSuccess && total_got > 0) {
      job.file->file_pos = job.offset + static_cast<uint64_t>(total_got);
    }
    iocp_h = job.file->io_completion_handle;
    iocp_key = job.file->io_completion_key;
  }

  if (record_read_telemetry) {
    atrace::note_read(job.trace_t0, job.offset, job.to_read, total_got, job.issuing_tid,
                      job.issuing_lr, job.file->file_path, job.trace_flags);
    k.telemetry().vfs_reads.fetch_add(1, std::memory_order_relaxed);
    k.telemetry().vfs_bytes_read.fetch_add(static_cast<uint64_t>(total_got), std::memory_order_relaxed);
  }

  write_io_status(job.base, job.iosb_va, final_status, total_got);
  __atomic_thread_fence(__ATOMIC_RELEASE);

  if (job.event) eh_signal_object(job.event);
  eh_signal_object(job.file);

  if (iocp_h != 0 && (job.apc_routine & 1u) == 0) {
    auto iocp = k.get_object(iocp_h);
    if (iocp) {
      {
        std::lock_guard<std::mutex> lk(iocp->mu);
        iocp->iocp_queue.push_back({iocp_key, job.apc_ctx, final_status, total_got});
      }
      iocp->cv.notify_one();
    }
  }

  if ((job.apc_routine & ~1u) != 0 && job.issuing_tid != 0) {
    eh_enqueue_user_apc(job.issuing_tid, job.apc_routine & ~1u, job.apc_ctx, job.iosb_va, 0u);
  }
}

class AsyncIoPool {
 public:
  static AsyncIoPool& instance() {
    static AsyncIoPool pool;
    return pool;
  }

  void enqueue(AsyncReadJob&& job) {
    ensure_started();
    {
      std::lock_guard<std::mutex> lk(mu_);
      queue_.push_back(std::move(job));
    }
    cv_.notify_one();
  }

  void cancel_for_file(const EhObject* file_ptr, uint32_t caller_tid) {
    if (!file_ptr) return;
    std::vector<AsyncReadJob> cancelled;
    {
      std::unique_lock<std::mutex> lk(mu_);
      auto it = queue_.begin();
      while (it != queue_.end()) {
        if (it->file.get() == file_ptr && it->issuing_tid == caller_tid) {
          cancelled.push_back(std::move(*it));
          it = queue_.erase(it);
        } else {
          ++it;
        }
      }
    }
    for (const auto& job : cancelled) {
      complete_read_job_once(job, kStatusCancelledIo, 0u, false);
    }
    std::unique_lock<std::mutex> lk(mu_);
    cancel_cv_.wait(lk, [&] {
      return in_flight_count_locked(file_ptr, caller_tid) == 0 || EhKernel::instance().is_shutting_down();
    });
  }

 private:
  static constexpr uint32_t kWorkerCount = 2u;

  size_t in_flight_count_locked(const EhObject* file_ptr, uint32_t caller_tid) const {
    size_t n = 0;
    for (const auto& entry : in_flight_) {
      if (entry.first == file_ptr && entry.second == caller_tid) ++n;
    }
    return n;
  }

  void ensure_started() {
    if (started_.exchange(true, std::memory_order_acq_rel)) return;
    for (uint32_t i = 0; i < kWorkerCount; ++i) {
      std::thread([this] { worker_loop(); }).detach();
    }
  }

  void worker_loop() {
    auto& k = EhKernel::instance();
    while (!k.is_shutting_down()) {
      AsyncReadJob job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait_for(lk, std::chrono::milliseconds(50),
                     [&] { return !queue_.empty() || k.is_shutting_down(); });
        if (k.is_shutting_down()) break;
        if (queue_.empty()) continue;
        job = std::move(queue_.front());
        queue_.pop_front();
        in_flight_.push_back({job.file.get(), job.issuing_tid});
      }

      uint32_t total_got = 0;
      const uint32_t status = execute_read_job(job, total_got);
      complete_read_job_once(job, status, total_got, true);

      {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = std::find(in_flight_.begin(), in_flight_.end(),
                            std::pair<const EhObject*, uint32_t>{job.file.get(), job.issuing_tid});
        if (it != in_flight_.end()) in_flight_.erase(it);
      }
      cancel_cv_.notify_all();
    }
  }

  std::atomic<bool> started_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable cancel_cv_;
  std::deque<AsyncReadJob> queue_;
  std::vector<std::pair<const EhObject*, uint32_t>> in_flight_;
};

}
}

EH_EXPORT(NtCreateFile) {
  auto& k = eh::EhKernel::instance();
  k.telemetry().syscalls_total.fetch_add(1, std::memory_order_relaxed);
  k.telemetry().vfs_opens.fetch_add(1, std::memory_order_relaxed);

  const uint32_t handle_out = eh::arg_u32(ctx, base, 0);
  const uint32_t oa_va = eh::arg_u32(ctx, base, 2);
  const uint32_t iosb_va = eh::arg_u32(ctx, base, 3);
  const uint32_t create_disp = eh::arg_u32(ctx, base, 7);
  const uint32_t create_opts = eh::arg_u32(ctx, base, 8);

  std::string path = eh::read_object_attributes_path(base, oa_va);
  uint64_t pre_size = 0;
  int32_t pre_dir = 0;
  const bool existed_before =
      (create_disp != 1u && create_disp != 4u)
          ? (eh::eh_vfs_stat_path(path, &pre_size, &pre_dir) >= 0)
          : true;
  uint64_t fsize = 0;
  int32_t is_dir = 0;
  const uint32_t disp_flags = create_disp | ((create_opts & 0x00000001u) ? 0x100u : 0u);
  int32_t fd = eh::eh_vfs_open_path(path, disp_flags, &fsize, &is_dir);
  if (fd < 0) {
    eh::write_io_status(base, iosb_va, eh::kStatusObjectNameNotFound, 0);
    eh::ret_u32(ctx, eh::kStatusObjectNameNotFound);
    return;
  }

  auto obj = std::make_shared<eh::EhObject>();
  obj->type = eh::EhObjType::File;
  obj->file_path = std::move(path);
  obj->vfs_fd = fd;
  obj->file_size = fsize;
  obj->is_directory = (is_dir != 0);
  obj->is_synchronous = (create_opts & 0x30u) != 0;
  obj->signaled = true;
  uint32_t h = k.add_object(obj);
  if (handle_out) eh::g_st32(base, handle_out, h);
  uint32_t info = 1u;
  if (!existed_before) {
    info = 2u;
  } else if (create_disp == 0u) {
    info = 0u;
  } else if (create_disp == 4u || create_disp == 5u) {
    info = 3u;
  }
  eh::write_io_status(base, iosb_va, eh::kStatusSuccess, info);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtOpenFile) {
  auto& k = eh::EhKernel::instance();
  k.telemetry().syscalls_total.fetch_add(1, std::memory_order_relaxed);
  k.telemetry().vfs_opens.fetch_add(1, std::memory_order_relaxed);

  const uint32_t handle_out = eh::arg_u32(ctx, base, 0);
  const uint32_t oa_va = eh::arg_u32(ctx, base, 2);
  const uint32_t iosb_va = eh::arg_u32(ctx, base, 3);
  const uint32_t open_opts = eh::arg_u32(ctx, base, 5);

  std::string path = eh::read_object_attributes_path(base, oa_va);
  uint64_t fsize = 0;
  int32_t is_dir = 0;
  int32_t fd = eh::eh_vfs_open_path(path, 1u , &fsize, &is_dir);
  if (fd < 0) {
    eh::write_io_status(base, iosb_va, eh::kStatusObjectNameNotFound, 0);
    eh::ret_u32(ctx, eh::kStatusObjectNameNotFound);
    return;
  }

  auto obj = std::make_shared<eh::EhObject>();
  obj->type = eh::EhObjType::File;
  obj->file_path = std::move(path);
  obj->vfs_fd = fd;
  obj->file_size = fsize;
  obj->is_directory = (is_dir != 0);
  obj->is_synchronous = (open_opts & 0x30u) != 0;
  obj->signaled = true;
  uint32_t h = k.add_object(obj);
  if (handle_out) eh::g_st32(base, handle_out, h);
  eh::write_io_status(base, iosb_va, eh::kStatusSuccess, 1u);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtReadFile) {
  auto& k = eh::EhKernel::instance();
  k.telemetry().syscalls_total.fetch_add(1, std::memory_order_relaxed);
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t event_h = eh::arg_u32(ctx, base, 1);
  const uint32_t apc_routine = eh::arg_u32(ctx, base, 2);
  const uint32_t apc_ctx = eh::arg_u32(ctx, base, 3);
  const uint32_t iosb_va = eh::arg_u32(ctx, base, 4);
  const uint32_t buf_va = eh::arg_u32(ctx, base, 5);
  const uint32_t length = eh::arg_u32(ctx, base, 6);
  const uint32_t byte_off_va = eh::arg_u32(ctx, base, 7);

  auto obj = k.get_object(h);
  if (!obj || obj->type != eh::EhObjType::File) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  std::shared_ptr<eh::EhObject> event_obj;
  if (event_h != 0) {
    event_obj = k.get_object(event_h);
    if (!event_obj) {
      eh::ret_u32(ctx, eh::kStatusInvalidHandle);
      return;
    }
  }
  if (length > 0 && buf_va < 0x10000u) {
    std::fprintf(stderr, "[eh-vfs] NtReadFile rejected null/low buf=0x%08X len=%u path='%s' lr=0x%08X tid=0x%08X\n",
                 buf_va, length, obj->file_path.c_str(), static_cast<uint32_t>(ctx.lr),
                 eh::current_thread().thread_id);
    std::fflush(stderr);
    eh::write_io_status(base, iosb_va, eh::kStatusAccessViolationIo, 0);
    eh::ret_u32(ctx, eh::kStatusAccessViolationIo);
    return;
  }

  if (event_obj) eh::eh_reset_object(event_obj);
  eh::eh_reset_object(obj);

  uint64_t offset = 0;
  uint64_t file_size = 0;
  uint32_t iocp_h = 0;
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    offset = obj->file_pos;
    file_size = obj->file_size;
    iocp_h = obj->io_completion_handle;
  }
  if (byte_off_va) {
    int64_t bo = static_cast<int64_t>(eh::g_ld64(base, byte_off_va));
    if (bo >= 0) offset = static_cast<uint64_t>(bo);
  }

  if (length > 0 && offset >= file_size) {
    eh::write_io_status(base, iosb_va, eh::kStatusEndOfFile, 0);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (event_obj) eh::eh_signal_object(event_obj);
    eh::eh_signal_object(obj);
    eh::ret_u32(ctx, eh::kStatusEndOfFile);
    return;
  }

  const uint32_t to_read =
      (length == 0) ? 0u : static_cast<uint32_t>(std::min<uint64_t>(length, file_size - offset));
  const uint32_t issuing_tid = eh::current_thread().thread_id;
  const uint32_t trace_flags = (obj->is_synchronous ? 0u : eh::atrace::kRdAsyncHandle) |
                               ((apc_routine & ~1u) ? eh::atrace::kRdApc : 0u) |
                               (event_h ? eh::atrace::kRdEvent : 0u) |
                               (iocp_h ? eh::atrace::kRdIocp : 0u);

  eh::AsyncReadJob job;
  job.file = obj;
  job.event = event_obj;
  job.base = base;
  job.iosb_va = iosb_va;
  job.buf_va = buf_va;
  job.is_scatter = false;
  job.offset = offset;
  job.to_read = to_read;
  job.apc_routine = apc_routine;
  job.apc_ctx = apc_ctx;
  job.issuing_tid = issuing_tid;
  job.issuing_lr = static_cast<uint32_t>(ctx.lr);
  job.trace_t0 = eh::atrace::now_us();
  job.trace_flags = trace_flags;

  if (!obj->is_synchronous && to_read > 0) {
    eh::write_io_status(base, iosb_va, eh::kStatusPendingIo, 0);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    eh::AsyncIoPool::instance().enqueue(std::move(job));
    eh::ret_u32(ctx, eh::kStatusPendingIo);
    return;
  }

  uint32_t total_got = 0;
  const uint32_t status = eh::execute_read_job(job, total_got);
  const uint64_t rcnt = k.telemetry().vfs_reads.load(std::memory_order_relaxed) + 1;
  if (rcnt <= 8) {
    std::printf("[eh-read #%llu] '%s' sz=%llu off=%llu len=%u got=%u ev=0x%X apc=0x%X iosb=0x%X lr=0x%08X\n",
                static_cast<unsigned long long>(rcnt), obj->file_path.c_str(),
                static_cast<unsigned long long>(file_size), static_cast<unsigned long long>(offset),
                length, total_got, event_h, apc_routine, iosb_va, static_cast<uint32_t>(ctx.lr));
  }
  eh::complete_read_job_once(job, status, total_got, true);
  eh::ret_u32(ctx, status);
}

EH_EXPORT(NtReadFileScatter) {
  auto& k = eh::EhKernel::instance();
  k.telemetry().syscalls_total.fetch_add(1, std::memory_order_relaxed);
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t event_h = eh::arg_u32(ctx, base, 1);
  const uint32_t apc_routine = eh::arg_u32(ctx, base, 2);
  const uint32_t apc_ctx = eh::arg_u32(ctx, base, 3);
  const uint32_t iosb_va = eh::arg_u32(ctx, base, 4);
  const uint32_t segs_va = eh::arg_u32(ctx, base, 5);
  const uint32_t length = eh::arg_u32(ctx, base, 6);
  const uint32_t byte_off_va = eh::arg_u32(ctx, base, 7);

  auto obj = k.get_object(h);
  if (!obj || obj->type != eh::EhObjType::File) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  std::shared_ptr<eh::EhObject> event_obj;
  if (event_h != 0) {
    event_obj = k.get_object(event_h);
    if (!event_obj) {
      eh::ret_u32(ctx, eh::kStatusInvalidHandle);
      return;
    }
  }
  if (length > 0 && segs_va < 0x10000u) {
    eh::write_io_status(base, iosb_va, eh::kStatusAccessViolationIo, 0);
    eh::ret_u32(ctx, eh::kStatusAccessViolationIo);
    return;
  }

  if (event_obj) eh::eh_reset_object(event_obj);
  eh::eh_reset_object(obj);

  uint64_t offset = 0;
  uint64_t file_size = 0;
  uint32_t iocp_h = 0;
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    offset = obj->file_pos;
    file_size = obj->file_size;
    iocp_h = obj->io_completion_handle;
  }
  if (byte_off_va) {
    int64_t bo = static_cast<int64_t>(eh::g_ld64(base, byte_off_va));
    if (bo >= 0) offset = static_cast<uint64_t>(bo);
  }

  if (length > 0 && offset >= file_size) {
    eh::write_io_status(base, iosb_va, eh::kStatusEndOfFile, 0);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (event_obj) eh::eh_signal_object(event_obj);
    eh::eh_signal_object(obj);
    eh::ret_u32(ctx, eh::kStatusEndOfFile);
    return;
  }

  const uint32_t to_read =
      (length == 0) ? 0u : static_cast<uint32_t>(std::min<uint64_t>(length, file_size - offset));
  const uint32_t max_segs = (to_read + 0xFFFu) >> 12;
  std::vector<uint32_t> segs;
  segs.reserve(max_segs);
  for (uint32_t idx = 0; idx < max_segs; ++idx) {
    const uint32_t seg_va = eh::g_ld32(base, segs_va + idx * 4u);
    if (seg_va == 0) break;
    if (seg_va < 0x10000u) {
      eh::write_io_status(base, iosb_va, eh::kStatusAccessViolationIo, 0);
      eh::ret_u32(ctx, eh::kStatusAccessViolationIo);
      return;
    }
    segs.push_back(seg_va);
  }
  const uint32_t clamped_to_read =
      std::min<uint32_t>(to_read, static_cast<uint32_t>(segs.size()) * 0x1000u);

  const uint32_t issuing_tid = eh::current_thread().thread_id;
  const uint32_t trace_flags = eh::atrace::kRdScatter |
                               (obj->is_synchronous ? 0u : eh::atrace::kRdAsyncHandle) |
                               ((apc_routine & ~1u) ? eh::atrace::kRdApc : 0u) |
                               (event_h ? eh::atrace::kRdEvent : 0u) |
                               (iocp_h ? eh::atrace::kRdIocp : 0u);

  eh::AsyncReadJob job;
  job.file = obj;
  job.event = event_obj;
  job.base = base;
  job.iosb_va = iosb_va;
  job.segs = std::move(segs);
  job.is_scatter = true;
  job.offset = offset;
  job.to_read = clamped_to_read;
  job.apc_routine = apc_routine;
  job.apc_ctx = apc_ctx;
  job.issuing_tid = issuing_tid;
  job.issuing_lr = static_cast<uint32_t>(ctx.lr);
  job.trace_t0 = eh::atrace::now_us();
  job.trace_flags = trace_flags;

  if (!obj->is_synchronous && clamped_to_read > 0) {
    eh::write_io_status(base, iosb_va, eh::kStatusPendingIo, 0);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    eh::AsyncIoPool::instance().enqueue(std::move(job));
    eh::ret_u32(ctx, eh::kStatusPendingIo);
    return;
  }

  uint32_t total_got = 0;
  const uint32_t status = eh::execute_read_job(job, total_got);
  eh::complete_read_job_once(job, status, total_got, true);
  eh::ret_u32(ctx, status);
}

EH_EXPORT(NtWriteFile) {
  auto& k = eh::EhKernel::instance();
  k.telemetry().syscalls_total.fetch_add(1, std::memory_order_relaxed);
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t event_h = eh::arg_u32(ctx, base, 1);
  const uint32_t apc_routine = eh::arg_u32(ctx, base, 2);
  const uint32_t apc_ctx = eh::arg_u32(ctx, base, 3);
  const uint32_t iosb_va = eh::arg_u32(ctx, base, 4);
  const uint32_t buf_va = eh::arg_u32(ctx, base, 5);
  const uint32_t length = eh::arg_u32(ctx, base, 6);
  const uint32_t byte_off_va = eh::arg_u32(ctx, base, 7);

  auto obj = k.get_object(h);
  if (!obj || obj->type != eh::EhObjType::File) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  uint64_t offset = 0;
  std::string fpath;
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    offset = obj->file_pos;
    fpath = obj->file_path;
  }
  if (byte_off_va) {
    int64_t bo = static_cast<int64_t>(eh::g_ld64(base, byte_off_va));
    if (bo >= 0) offset = static_cast<uint64_t>(bo);
  }
  const int32_t written = eh::eh_vfs_pwrite_path(fpath, offset, eh::guest_ptr(base, buf_va), length);
  if (written < 0) {
    eh::write_io_status(base, iosb_va, eh::kStatusUnsuccessful, 0u);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (event_h) eh::eh_signal_object(k.get_object(event_h));
    eh::eh_signal_object(obj);
    eh::ret_u32(ctx, eh::kStatusUnsuccessful);
    return;
  }
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    obj->file_pos = offset + static_cast<uint64_t>(written);
    if (obj->file_pos > obj->file_size) obj->file_size = obj->file_pos;
  }
  eh::write_io_status(base, iosb_va, eh::kStatusSuccess, static_cast<uint32_t>(written));
  __atomic_thread_fence(__ATOMIC_RELEASE);
  if (event_h) eh::eh_signal_object(k.get_object(event_h));
  eh::eh_signal_object(obj);
  if ((apc_routine & ~1u) != 0) {
    eh::eh_enqueue_user_apc(eh::current_thread().thread_id, apc_routine & ~1u, apc_ctx, iosb_va, 0u);
  }
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtWriteFileGather) {
  eh::EhKernel::instance().note_stubbed_syscall("NtWriteFileGather");
  eh::write_io_status(base, eh::arg_u32(ctx, base, 4), eh::kStatusSuccess, eh::arg_u32(ctx, base, 6));
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtQueryInformationFile) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t iosb_va = eh::arg_u32(ctx, base, 1);
  const uint32_t info_va = eh::arg_u32(ctx, base, 2);
  const uint32_t info_len = eh::arg_u32(ctx, base, 3);
  const uint32_t info_class = eh::arg_u32(ctx, base, 4);
  auto obj = eh::EhKernel::instance().get_object(h);
  if (!obj || obj->type != eh::EhObjType::File) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  uint64_t fsize = 0;
  uint64_t fpos = 0;
  bool is_dir = false;
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    fsize = obj->file_size;
    fpos = obj->file_pos;
    is_dir = obj->is_directory;
  }
  if (info_va && info_len) std::memset(eh::guest_ptr(base, info_va), 0, info_len);
  uint32_t written = 0;
  if (info_class == 5) {
    eh::g_st64(base, info_va + 0, (fsize + 4095ull) & ~4095ull);
    eh::g_st64(base, info_va + 8, fsize);
    eh::g_st32(base, info_va + 16, 1u);
    eh::g_st8(base, info_va + 21, is_dir ? 1u : 0u);
    written = 24;
  } else if (info_class == 14) {
    eh::g_st64(base, info_va + 0, fpos);
    written = 8;
  } else if (info_class == 26) {
    uint32_t hval = 2166136261u;
    for (unsigned char c : obj->file_path) {
      hval ^= c;
      hval *= 16777619u;
    }
    if (hval == 0u) hval = 1u;
    if (info_va && info_len >= 4u) eh::g_st32(base, info_va, hval);
    written = std::min<uint32_t>(info_len, 4u);
  } else if (info_class == 34) {
    eh::g_st64(base, info_va + 32, (fsize + 4095ull) & ~4095ull);
    eh::g_st64(base, info_va + 40, fsize);
    eh::g_st32(base, info_va + 48, is_dir ? 0x10u : 0x80u);
    written = 56;
  } else {
    written = std::min<uint32_t>(info_len, 16u);
  }
  eh::write_io_status(base, iosb_va, eh::kStatusSuccess, written);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtSetInformationFile) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t iosb_va = eh::arg_u32(ctx, base, 1);
  const uint32_t info_va = eh::arg_u32(ctx, base, 2);
  const uint32_t info_class = eh::arg_u32(ctx, base, 4);
  auto& k = eh::EhKernel::instance();
  auto obj = k.get_object(h);
  if (!obj || obj->type != eh::EhObjType::File) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  uint32_t status = eh::kStatusSuccess;
  if (info_class == 10 && info_va) {
    const bool replace_existing = eh::g_ld32(base, info_va + 0) != 0;
    const uint32_t root_h = eh::g_ld32(base, info_va + 4);
    std::string raw_new = eh::g_read_ansi_string(base, info_va + 8);
    std::string old_path;
    {
      std::lock_guard<std::mutex> lk(obj->mu);
      old_path = obj->file_path;
    }
    std::string dest_path;
    if (root_h != 0 && root_h != 0xFFFFFFFDu && root_h != 0xFFFFFFFFu) {
      auto root_obj = k.get_object(root_h);
      if (root_obj && !root_obj->file_path.empty()) {
        std::string bp = root_obj->file_path;
        if (bp.back() != '\\' && bp.back() != '/') bp.push_back('\\');
        dest_path = k.resolve_guest_path(bp + raw_new);
      }
    }
    if (dest_path.empty()) {
      if (raw_new.find(':') != std::string::npos || raw_new.rfind("\\??\\", 0) == 0) {
        dest_path = k.resolve_guest_path(raw_new);
      } else {
        size_t sl = old_path.find_last_of("\\/");
        std::string dir_part = (sl != std::string::npos) ? old_path.substr(0, sl + 1) : "";
        dest_path = k.resolve_guest_path(dir_part + raw_new);
      }
    }
    if (eh::eh_vfs_rename_path(old_path, dest_path, replace_existing)) {
      std::lock_guard<std::mutex> lk(obj->mu);
      obj->file_path = std::move(dest_path);
    } else {
      status = eh::kStatusUnsuccessful;
    }
  } else if (info_class == 13 && info_va) {
    const bool del = eh::g_ld8(base, info_va) != 0;
    std::string fpath;
    {
      std::lock_guard<std::mutex> lk(obj->mu);
      fpath = obj->file_path;
    }
    eh::set_file_delete_on_close(h, fpath, del);
  } else if (info_class == 14 && info_va) {
    std::lock_guard<std::mutex> lk(obj->mu);
    obj->file_pos = eh::g_ld64(base, info_va);
  } else if ((info_class == 19 || info_class == 20) && info_va) {
    const uint64_t new_sz = eh::g_ld64(base, info_va);
    std::string fpath;
    {
      std::lock_guard<std::mutex> lk(obj->mu);
      fpath = obj->file_path;
    }
    if (eh::eh_vfs_truncate_path(fpath, new_sz)) {
      std::lock_guard<std::mutex> lk(obj->mu);
      obj->file_size = new_sz;
    }
  } else if (info_class == 30 && info_va) {
    std::lock_guard<std::mutex> lk(obj->mu);
    obj->io_completion_handle = eh::g_ld32(base, info_va + 0);
    obj->io_completion_key = eh::g_ld32(base, info_va + 4);
  }
  eh::write_io_status(base, iosb_va, status, 0);
  eh::ret_u32(ctx, status);
}

EH_EXPORT(NtQueryFullAttributesFile) {
  const uint32_t oa_va = eh::arg_u32(ctx, base, 0);
  const uint32_t info_va = eh::arg_u32(ctx, base, 1);
  std::string path = eh::read_object_attributes_path(base, oa_va);
  uint64_t fsize = 0;
  int32_t is_dir = 0;
  const int32_t st_rc = eh::eh_vfs_stat_path(path, &fsize, &is_dir);
  if (st_rc < 0) {
    eh::ret_u32(ctx, eh::kStatusObjectNameNotFound);
    return;
  }
  if (info_va) {
    std::memset(eh::guest_ptr(base, info_va), 0, 56);
    eh::g_st64(base, info_va + 32, (fsize + 4095ull) & ~4095ull);
    eh::g_st64(base, info_va + 40, fsize);
    eh::g_st32(base, info_va + 48, is_dir ? 0x10u : 0x80u);
  }
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtQueryDirectoryFile) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t iosb_va = eh::arg_u32(ctx, base, 4);
  const uint32_t info_va = eh::arg_u32(ctx, base, 5);
  const uint32_t info_len = eh::arg_u32(ctx, base, 6);
  const uint32_t name_va = eh::arg_u32(ctx, base, 7);
  const uint32_t restart = eh::arg_u32(ctx, base, 8);

  auto obj = eh::EhKernel::instance().get_object(h);
  if (!obj || obj->type != eh::EhObjType::File) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  if (restart || (obj->dir_entries.empty() && obj->dir_cursor == 0)) {
    std::string pat = name_va ? eh::g_read_ansi_string(base, name_va) : "*";
    eh::populate_dir_listing(obj, pat);
  }
  if (obj->dir_cursor >= obj->dir_entries.size()) {
    eh::write_io_status(base, iosb_va, eh::kStatusNoMoreFiles, 0);
    eh::ret_u32(ctx, eh::kStatusNoMoreFiles);
    return;
  }

  const std::string& name = obj->dir_entries[obj->dir_cursor];
  const uint64_t sz = obj->dir_sizes[obj->dir_cursor];
  const bool is_dir = obj->dir_is_dir[obj->dir_cursor];
  const uint32_t needed = 64u + static_cast<uint32_t>(name.size());
  if (needed > info_len) {
    eh::ret_u32(ctx, eh::kStatusBufferTooSmall);
    return;
  }
  std::memset(eh::guest_ptr(base, info_va), 0, needed);
  eh::g_st32(base, info_va + 0, 0u);
  eh::g_st32(base, info_va + 4, static_cast<uint32_t>(obj->dir_cursor));
  eh::g_st64(base, info_va + 40, sz);
  eh::g_st64(base, info_va + 48, (sz + 4095ull) & ~4095ull);
  eh::g_st32(base, info_va + 56, is_dir ? 0x10u : 0x80u);
  eh::g_st32(base, info_va + 60, static_cast<uint32_t>(name.size()));
  std::memcpy(eh::guest_ptr(base, info_va + 64), name.data(), name.size());
  ++obj->dir_cursor;

  eh::write_io_status(base, iosb_va, eh::kStatusSuccess, needed);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtQueryVolumeInformationFile) {
  const uint32_t iosb_va = eh::arg_u32(ctx, base, 1);
  const uint32_t info_va = eh::arg_u32(ctx, base, 2);
  const uint32_t info_len = eh::arg_u32(ctx, base, 3);
  const uint32_t cls = eh::arg_u32(ctx, base, 4);
  if (info_va && info_len) std::memset(eh::guest_ptr(base, info_va), 0, info_len);
  if (cls == 3 && info_len >= 24) {
    eh::g_st64(base, info_va + 0, 1024ull * 1024ull);
    eh::g_st64(base, info_va + 8, 512ull * 1024ull);
    eh::g_st32(base, info_va + 16, 8u);
    eh::g_st32(base, info_va + 20, 512u);
  } else if (cls == 5 && info_len >= 12) {
    eh::g_st32(base, info_va + 4, 255u);
  }
  eh::write_io_status(base, iosb_va, eh::kStatusSuccess, std::min<uint32_t>(info_len, 24u));
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtFlushBuffersFile) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t iosb_va = eh::arg_u32(ctx, base, 1);
  auto obj = eh::EhKernel::instance().get_object(h);
  if (!obj || obj->type != eh::EhObjType::File) {
    eh::write_io_status(base, iosb_va, eh::kStatusInvalidHandle, 0);
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  std::string fpath;
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    fpath = obj->file_path;
  }
  constexpr uint32_t kStatusIoDeviceError = 0xC0000185u;
  const bool flushed = eh::eh_vfs_flush_path(fpath);
  const uint32_t st = flushed ? eh::kStatusSuccess : kStatusIoDeviceError;
  eh::write_io_status(base, iosb_va, st, 0);
  eh::ret_u32(ctx, st);
}
EH_EXPORT(NtCancelIoFile) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t iosb_va = eh::arg_u32(ctx, base, 1);
  auto obj = eh::EhKernel::instance().get_object(h);
  if (!obj || obj->type != eh::EhObjType::File) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  eh::AsyncIoPool::instance().cancel_for_file(obj.get(), eh::current_thread().thread_id);
  eh::write_io_status(base, iosb_va, eh::kStatusSuccess, 0);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}
EH_EXPORT(NtDeviceIoControlFile) {
  eh::EhKernel::instance().note_stubbed_syscall("NtDeviceIoControlFile");
  eh::write_io_status(base, eh::arg_u32(ctx, base, 4), eh::kStatusSuccess, 0);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtCreateIoCompletion) {
  auto obj = std::make_shared<eh::EhObject>();
  obj->type = eh::EhObjType::IoCompletion;
  uint32_t h = eh::EhKernel::instance().add_object(obj);
  uint32_t out_va = eh::arg_u32(ctx, base, 0);
  if (out_va) eh::g_st32(base, out_va, h);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtSetIoCompletion) {
  auto obj = eh::EhKernel::instance().get_object(eh::arg_u32(ctx, base, 0));
  if (!obj) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  {
    std::lock_guard<std::mutex> lk(obj->mu);
    obj->iocp_queue.push_back({eh::arg_u32(ctx, base, 1), eh::arg_u32(ctx, base, 2),
                               eh::arg_u32(ctx, base, 3), eh::arg_u32(ctx, base, 4)});
  }
  obj->cv.notify_one();
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(NtRemoveIoCompletion) {
  auto obj = eh::EhKernel::instance().get_object(eh::arg_u32(ctx, base, 0));
  if (!obj) {
    eh::ret_u32(ctx, eh::kStatusInvalidHandle);
    return;
  }
  const uint32_t key_out = eh::arg_u32(ctx, base, 1);
  const uint32_t apc_out = eh::arg_u32(ctx, base, 2);
  const uint32_t iosb_va = eh::arg_u32(ctx, base, 3);
  const uint32_t timeout_va = eh::arg_u32(ctx, base, 4);

  std::unique_lock<std::mutex> lk(obj->mu);
  if (obj->iocp_queue.empty()) {
    if (timeout_va) {
      int64_t t = static_cast<int64_t>(eh::g_ld64(base, timeout_va));
      uint64_t us = 0ull;
      if (t < 0) {
        us = static_cast<uint64_t>(-t) / 10ull;
      } else if (t > 0) {
        const uint64_t now = rex::chrono::Clock::QueryGuestSystemTime();
        us = (static_cast<uint64_t>(t) > now) ? ((static_cast<uint64_t>(t) - now) / 10ull) : 0ull;
      }
      if (us > 0) {
        obj->cv.wait_for(lk, std::chrono::microseconds(us),
                         [&] { return !obj->iocp_queue.empty() || eh::EhKernel::instance().is_shutting_down(); });
      }
    } else {
      obj->cv.wait(lk, [&] { return !obj->iocp_queue.empty() || eh::EhKernel::instance().is_shutting_down(); });
    }
  }
  if (obj->iocp_queue.empty()) {
    eh::ret_u32(ctx, eh::kStatusTimeout);
    return;
  }
  auto item = obj->iocp_queue.front();
  obj->iocp_queue.erase(obj->iocp_queue.begin());
  if (key_out) eh::g_st32(base, key_out, item.key);
  if (apc_out) eh::g_st32(base, apc_out, item.apc_context);
  eh::write_io_status(base, iosb_va, item.status, item.info);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(FscSetCacheElementCount) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(IoCheckShareAccess) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(IoCompleteRequest) { eh::ret_u32(ctx, 0); }
EH_EXPORT(IoCreateDevice) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(IoDeleteDevice) { eh::ret_u32(ctx, 0); }
EH_EXPORT(IoDismountVolume) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(IoDismountVolumeByFileHandle) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(IoInvalidDeviceRequest) { eh::ret_u32(ctx, eh::kStatusUnsuccessful); }
EH_EXPORT(IoRemoveShareAccess) { eh::ret_u32(ctx, 0); }
EH_EXPORT(IoSetShareAccess) { eh::ret_u32(ctx, 0); }
EH_EXPORT(StfsCreateDevice) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(StfsControlDevice) { eh::ret_u32(ctx, eh::kStatusSuccess); }

EH_EXPORT(VdQueryVideoMode) {
  const uint32_t mode_va = eh::arg_u32(ctx, base, 0);
  if (mode_va) {
    std::memset(eh::guest_ptr(base, mode_va), 0, 48);
    eh::g_st32(base, mode_va + 0, 1280u);
    eh::g_st32(base, mode_va + 4, 720u);
    eh::g_st32(base, mode_va + 8, 0u);
    eh::g_st32(base, mode_va + 12, 1u);
    eh::g_st32(base, mode_va + 16, 1u);
    uint32_t hz_bits = 0x426FD70Au;
    eh::g_st32(base, mode_va + 20, hz_bits);
    eh::g_st32(base, mode_va + 24, 1u);
  }
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(XGetVideoMode) { __imp__VdQueryVideoMode(ctx, base); }
EH_EXPORT(VdQueryVideoFlags) { eh::ret_u32(ctx, 0x07u); }
EH_EXPORT(XGetAVPack) { eh::ret_u32(ctx, 0x00010000u); }
EH_EXPORT(XGetGameRegion) { eh::ret_u32(ctx, 0x00FF00FFu); }
EH_EXPORT(XGetLanguage) { eh::ret_u32(ctx, 1u); }

EH_EXPORT(VdInitializeEngines) {
  auto& k = eh::EhKernel::instance();
  k.telemetry().syscalls_total.fetch_add(1, std::memory_order_relaxed);
  if (k.telemetry().boot_stage.load() < 3) k.telemetry().boot_stage.store(3);
  eh::ret_u32(ctx, 1u);
}

EH_EXPORT(VdShutdownEngines) { eh::ret_u32(ctx, 0); }

EH_EXPORT(VdInitializeRingBuffer) {
  auto& k = eh::EhKernel::instance();
  const uint32_t rb_phys = eh::arg_u32(ctx, base, 0);
  const uint32_t log2_sz = eh::arg_u32(ctx, base, 1);
  const uint32_t rb_va = eh::kGuestPhysStart | (rb_phys & 0x1FFFFFFFu);
  const uint32_t rb_bytes = 1u << (log2_sz + 3u);
  k.gpu_rb_base.store(rb_va, std::memory_order_release);
  k.gpu_rb_size_bytes.store(rb_bytes, std::memory_order_release);
  k.gpu_rb_rptr.store(0, std::memory_order_release);
  k.gpu_rb_wptr.store(0, std::memory_order_release);
  std::printf("[eh-gpu] VdInitializeRingBuffer base=0x%08X bytes=%u\n", rb_va, rb_bytes);
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(VdEnableRingBufferRPtrWriteBack) {
  const uint32_t addr = eh::arg_u32(ctx, base, 0);
  eh::EhKernel::instance().gpu_rb_rptr_wb_addr.store(addr, std::memory_order_release);
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(VdSetGraphicsInterruptCallback) {
  auto& k = eh::EhKernel::instance();
  const uint32_t cb = eh::arg_u32(ctx, base, 0);
  const uint32_t cb_ctx = eh::arg_u32(ctx, base, 1);
  k.gpu_interrupt_cb.store(cb, std::memory_order_release);
  k.gpu_interrupt_ctx.store(cb_ctx, std::memory_order_release);
  static std::atomic<bool> s_vblank_started{false};
  if (cb != 0 && !s_vblank_started.exchange(true)) {
    std::thread([] {
      auto& kern = eh::EhKernel::instance();
      using clock = std::chrono::steady_clock;
      constexpr auto kVblankPeriod = std::chrono::microseconds(16683);
      auto next_vblank = clock::now() + kVblankPeriod;
      double sleep_grain_us = 1500.0;
      while (!kern.is_shutting_down()) {
        auto now = clock::now();
        if (now < next_vblank) {
          const double rem_us = std::chrono::duration<double, std::micro>(next_vblank - now).count();
          if (sleep_grain_us >= 6000.0 && rem_us <= 3500.0) {
            std::this_thread::yield();
          } else {
            const auto s0 = clock::now();
#ifdef __EMSCRIPTEN__
            const uint32_t seq = eh::g_short_sleep_tick.load(std::memory_order_acquire);
            emscripten_futex_wait(&eh::g_short_sleep_tick, seq, rem_us > 4000.0 ? 2.0 : 0.5);
#else
            std::this_thread::sleep_for(rem_us > 4000.0
                                            ? std::chrono::milliseconds(2)
                                            : std::chrono::microseconds(500));
#endif
            const double actual_us = std::chrono::duration<double, std::micro>(clock::now() - s0).count();
            sleep_grain_us = sleep_grain_us * 0.8 + std::clamp(actual_us, 500.0, 20000.0) * 0.2;
          }
          continue;
        }
        if (kern.is_shutting_down()) break;
        if (kern.gpu_interrupt_cb.load(std::memory_order_acquire) != 0) {
          eh::eh_gpu_trigger_interrupt(0);
        }
        eh::eh_wake_short_sleepers();
        eh::eh_wake_audio_pump();
        next_vblank += kVblankPeriod;
        if (next_vblank + std::chrono::milliseconds(50) < now) {
          next_vblank = now + kVblankPeriod;
        }
      }
    }).detach();
  }
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(VdGetSystemCommandBuffer) {
  const uint32_t p0_va = eh::arg_u32(ctx, base, 0);
  const uint32_t p1_va = eh::arg_u32(ctx, base, 1);
  if (p0_va) {
    std::memset(eh::guest_ptr(base, p0_va), 0, 0x94u);
    eh::g_st32(base, p0_va, 0xBEEF0000u);
  }
  if (p1_va) {
    eh::g_st32(base, p1_va, 0xBEEF0001u);
  }
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(VdSetSystemCommandBufferGpuIdentifierAddress) { eh::ret_u32(ctx, 0); }
EH_EXPORT(VdInitializeScalerCommandBuffer) {
  const uint32_t dest_va = eh::arg_u32(ctx, base, 10);
  const uint32_t dest_count = eh::arg_u32(ctx, base, 11);
  if (dest_va && dest_count) {
    for (uint32_t i = 0; i < dest_count; ++i) {
      eh::g_st32(base, dest_va + i * 4u, 0x80000000u);
    }
  }
  eh::ret_u32(ctx, dest_count ? dest_count : 1u);
}
EH_EXPORT(VdSetDisplayMode) { eh::ret_u32(ctx, 0); }
EH_EXPORT(VdSetDisplayModeOverride) { eh::ret_u32(ctx, 0); }
EH_EXPORT(VdGetCurrentDisplayInformation) {
  const uint32_t info_va = eh::arg_u32(ctx, base, 0);
  if (info_va) {
    std::memset(eh::guest_ptr(base, info_va), 0, 0x58u);
    eh::g_st16(base, info_va + 0x00, 1280u);
    eh::g_st16(base, info_va + 0x02, 720u);
    eh::g_st32(base, info_va + 0x10, 1280u);
    eh::g_st32(base, info_va + 0x14, 720u);
    eh::g_st32(base, info_va + 0x18, 1280u);
    eh::g_st32(base, info_va + 0x1C, 720u);
    eh::g_st32(base, info_va + 0x20, 1u);
    eh::g_st32(base, info_va + 0x30, 1u);
    eh::g_st16(base, info_va + 0x40, 320u);
    eh::g_st16(base, info_va + 0x42, 180u);
    eh::g_st16(base, info_va + 0x44, 320u);
    eh::g_st16(base, info_va + 0x46, 180u);
    eh::g_st16(base, info_va + 0x48, 1280u);
    eh::g_st16(base, info_va + 0x4A, 720u);
    eh::g_st32(base, info_va + 0x4C, 0x426FD70Au);
    eh::g_st16(base, info_va + 0x56, 1280u);
  }
  eh::ret_u32(ctx, 0);
}
EH_EXPORT(VdGetCurrentDisplayGamma) {
  const uint32_t type_out = eh::arg_u32(ctx, base, 0);
  const uint32_t pow_out = eh::arg_u32(ctx, base, 1);
  if (type_out) eh::g_st32(base, type_out, 2u);
  if (pow_out) eh::g_st32(base, pow_out, 0x400E38E4u);
  eh::ret_u32(ctx, 0);
}
EH_EXPORT(VdCallGraphicsNotificationRoutines) { eh::ret_u32(ctx, 0); }
EH_EXPORT(VdPersistDisplay) {
  const uint32_t out_va = eh::arg_u32(ctx, base, 1);
  if (out_va) {
    uint32_t pa = eh::EhKernel::instance().mem().alloc_physical(64u, 32u, 0x04u);
    eh::g_st32(base, out_va, pa);
  }
  eh::ret_u32(ctx, 1u);
}
EH_EXPORT(VdEnableDisableClockGating) { eh::ret_u32(ctx, 0); }
EH_EXPORT(VdIsHSIOTrainingSucceeded) { eh::ret_u32(ctx, 1u); }
EH_EXPORT(VdRetrainEDRAM) { eh::ret_u32(ctx, 0); }
EH_EXPORT(VdRetrainEDRAMWorker) { eh::ret_u32(ctx, 0); }

EH_EXPORT(VdSwap) {
  const uint32_t buffer_va = eh::arg_u32(ctx, base, 0);
  const uint32_t fetch_va = eh::arg_u32(ctx, base, 1);
  const uint32_t front_ptr_va = eh::arg_u32(ctx, base, 5);
  const uint32_t width_va = eh::arg_u32(ctx, base, 8);
  const uint32_t height_va = eh::arg_u32(ctx, base, 9);

  const uint32_t front_va = front_ptr_va ? eh::g_ld32(base, front_ptr_va) : 0u;
  const uint32_t front_phys = front_va & 0x1FFFFFFFu;
  const uint32_t w = width_va ? eh::g_ld32(base, width_va) : 1280u;
  const uint32_t h = height_va ? eh::g_ld32(base, height_va) : 720u;

  if (buffer_va) {
    static std::atomic<uint32_t> s_vdswap_calls{0};
    if (s_vdswap_calls.fetch_add(1, std::memory_order_relaxed) == 0) {
      std::printf("[eh-gpu] first VdSwap tid=0x%08X lr=0x%08X\n",
                  eh::current_thread().thread_id, static_cast<uint32_t>(ctx.lr));
    }
    const uint32_t in_polls_snap = static_cast<uint32_t>(
        eh::EhKernel::instance().telemetry().input_polls_port0.load(std::memory_order_acquire));
    std::memset(eh::guest_ptr(base, buffer_va), 0, 64u * 4u);
    uint32_t off = 0;
    eh::g_st32(base, buffer_va + (off++ << 2), (0u << 30) | ((6u - 1u) << 16) | 0x4800u);
    for (uint32_t i = 0; i < 6; ++i) {
      uint32_t fw = fetch_va ? eh::g_ld32(base, fetch_va + i * 4u) : 0u;
      if (i == 1) fw = (fw & 0xFFFu) | (front_phys & ~0xFFFu);
      eh::g_st32(base, buffer_va + (off++ << 2), fw);
    }
    eh::g_st32(base, buffer_va + (off++ << 2), (3u << 30) | ((5u - 1u) << 16) | (0x64u << 8));
    eh::g_st32(base, buffer_va + (off++ << 2), 0x53574150u);
    eh::g_st32(base, buffer_va + (off++ << 2), front_phys);
    eh::g_st32(base, buffer_va + (off++ << 2), w);
    eh::g_st32(base, buffer_va + (off++ << 2), h);
    eh::g_st32(base, buffer_va + (off++ << 2), in_polls_snap);
    while (off < 64u) {
      eh::g_st32(base, buffer_va + (off++ << 2), 0x80000000u);
    }
  }
  eh::ret_u32(ctx, 0);
}

namespace eh {
struct alignas(64) EhAudioRing {
  int32_t write_frame;
  int32_t read_frame;
  int32_t underruns;
  int32_t quanta;
  float pcm[32768 * 2];
};
static EhAudioRing g_eh_audio_ring{};
static std::atomic<uint32_t> g_eh_audio_nonzero_frames{0};
static std::atomic<uint32_t> g_eh_audio_peak_milli{0};
static std::atomic<uint64_t> g_eh_audio_pump_callbacks{0};
static std::atomic<uint64_t> g_eh_audio_pump_refill_callbacks{0};
static std::atomic<uint32_t> g_eh_audio_pump_cb_max_us{0};
static std::atomic<uint64_t> g_eh_audio_pump_clock_resets{0};
static std::atomic<uint64_t> g_eh_audio_ring_dropped_frames{0};
int32_t audio_ring_buffered() noexcept;
int32_t audio_ring_quanta() noexcept;
void eh_wake_audio_pump() noexcept {
#ifdef __EMSCRIPTEN__
  emscripten_futex_wake(&g_eh_audio_ring.read_frame, 1);
#endif
}
}

EH_EXPORT(XAudioRegisterRenderDriverClient) {
  auto& k = eh::EhKernel::instance();
  const uint32_t cb_va = eh::arg_u32(ctx, base, 0);
  const uint32_t handle_out = eh::arg_u32(ctx, base, 1);
  uint32_t cb = 0;
  uint32_t cb_ctx = 0;
  if (cb_va) {
    cb = eh::g_ld32(base, cb_va + 0);
    cb_ctx = eh::g_ld32(base, cb_va + 4);
    uint32_t wrapped_va = k.mem().alloc_kernel_scratch(16u);
    eh::g_st32(base, wrapped_va, cb_ctx);
    k.xaudio_client_cb.store(cb, std::memory_order_release);
    k.xaudio_client_ctx.store(wrapped_va, std::memory_order_release);
  }
  std::printf("[eh-audio] XAudioRegisterRenderDriverClient cb=0x%08X ctx=0x%08X\n", cb, cb_ctx);
  static std::atomic<bool> s_audio_pump_started{false};
  if (cb != 0 && !s_audio_pump_started.exchange(true)) {
    std::thread([] {
      auto& kern = eh::EhKernel::instance();
      using clock = std::chrono::steady_clock;
      eh::atrace::t_in_pump = true;
      uint32_t tick = 0;
      uint64_t last_cb_start_us = 0;
      auto run_cb = [&](int32_t fill, uint32_t flags) -> bool {
        const uint32_t fn = kern.xaudio_client_cb.load(std::memory_order_acquire);
        const uint32_t arg = kern.xaudio_client_ctx.load(std::memory_order_acquire);
        if (fn == 0) return false;
        if (tick < 3) std::printf("[eh-audio] pump tick=%u calling cb=0x%08X arg=0x%08X\n", tick, fn, arg);
        const uint64_t t0 = eh::atrace::now_us();
        if (last_cb_start_us != 0) {
          eh::atrace::note_gap(static_cast<uint32_t>(std::min<uint64_t>(t0 - last_cb_start_us, 0xFFFFFFFFull)));
        }
        last_cb_start_us = t0;
        eh::atrace::t_pump_wait_us = 0;
        eh::eh_run_guest_callback(fn, arg);
        const uint32_t us = static_cast<uint32_t>(std::min<uint64_t>(eh::atrace::now_us() - t0, 0xFFFFFFFFull));
        const uint32_t wait_us = static_cast<uint32_t>(std::min<uint64_t>(eh::atrace::t_pump_wait_us, 0xFFFFFFFFull));
        eh::atrace::atomic_max(eh::g_eh_audio_pump_cb_max_us, us);
        eh::atrace::atomic_max(eh::atrace::g_pump_wait_max_us, wait_us);
        eh::g_eh_audio_pump_callbacks.fetch_add(1, std::memory_order_relaxed);
        if (flags & eh::atrace::kCbRefill) eh::g_eh_audio_pump_refill_callbacks.fetch_add(1, std::memory_order_relaxed);
        if (flags & eh::atrace::kCbCatchup) eh::atrace::g_pump_catchup.fetch_add(1, std::memory_order_relaxed);
        eh::atrace::g_cb.push(eh::atrace::CbRec{t0, us, wait_us, fill, flags});
        if (tick < 3) std::printf("[eh-audio] pump tick=%u returned\n", tick);
        ++tick;
        return true;
      };

      if (eh::atrace::g_pump_mode.load(std::memory_order_relaxed) != 0) {
        constexpr double kPeriodUs = 16000.0 / 3.0;
        constexpr int32_t kTargetFill = 12288;
        constexpr int32_t kHoldFill = 16384;
        constexpr int kMaxPerWake = 8;
        constexpr int32_t kLowFill = 9216;
        constexpr double kResetUs = 160000.0;
        auto reset_debt_us = [=](int32_t fill) {
          const int32_t blocks = (kTargetFill - fill) / 256;
          return blocks <= 0 ? 0.0 : std::min(kResetUs, blocks * kPeriodUs);
        };
        const bool recovery_enabled = eh::atrace::g_pump_mode.load(std::memory_order_relaxed) == 1;
        bool recovering = false;
        const auto t_base = clock::now();
        auto now_rel = [&]() {
          return std::chrono::duration<double, std::micro>(clock::now() - t_base).count();
        };
        auto wait_consumer = [&](double max_us) {
          const int32_t r = __atomic_load_n(&eh::g_eh_audio_ring.read_frame, __ATOMIC_ACQUIRE);
#ifdef __EMSCRIPTEN__
          emscripten_futex_wait(&eh::g_eh_audio_ring.read_frame, static_cast<uint32_t>(r),
                                std::max(0.1, max_us / 1000.0));
#else
          (void)r;
          std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(std::max(100.0, max_us))));
#endif
          eh::eh_wake_short_sleepers();
        };
        double next_us = 0.0;
        double fill_avg = kTargetFill;
        while (!kern.is_shutting_down()) {
          double now = now_rel();
          if (eh::audio_ring_buffered() >= kHoldFill) {
            wait_consumer(5000.0);
            const double after = now_rel();
            eh::atrace::g_pump_hold_us.fetch_add(static_cast<uint64_t>(after - now), std::memory_order_relaxed);
            if (next_us < after) next_us = after;
            continue;
          }
          if (now < next_us) {
            wait_consumer(next_us - now);
            continue;
          }
          bool no_client = false;
          int issued = 0;
          for (int k = 0; k < kMaxPerWake && now >= next_us && !kern.is_shutting_down(); ++k, ++issued) {
            const int32_t buffered = eh::audio_ring_buffered();
            if (buffered >= kHoldFill) break;
            const bool consumer_active = eh::audio_ring_quanta() > 0;
            if (recovery_enabled && consumer_active) {
              if (!recovering && buffered < kLowFill) recovering = true;
              else if (recovering && buffered >= kTargetFill) recovering = false;
            } else {
              recovering = false;
            }
            const uint32_t flags = eh::atrace::kCbPaced |
                                   ((now - next_us) > kPeriodUs ? eh::atrace::kCbCatchup : 0u) |
                                   (recovering ? eh::atrace::kCbRefill : 0u);
            if (!run_cb(buffered, flags)) {
              no_client = true;
              break;
            }
            double trim = 0.0;
            if (consumer_active) {
              fill_avg += (static_cast<double>(buffered) - fill_avg) * (1.0 / 64.0);
              trim = std::clamp((fill_avg - kTargetFill) / kTargetFill * 0.05, -0.02, 0.02);
            }
            now = now_rel();
            if (recovering) {
              next_us += now - next_us >= kPeriodUs ? kPeriodUs : kPeriodUs * 0.25;
              if (eh::audio_ring_buffered() >= kTargetFill) {
                recovering = false;
                fill_avg = kTargetFill;
                if (next_us + kResetUs < now)
                  eh::g_eh_audio_pump_clock_resets.fetch_add(1, std::memory_order_relaxed);
                next_us = now + kPeriodUs;
              }
            } else {
              next_us += kPeriodUs * (1.0 + trim);
            }
          }
          if (no_client) {
            next_us = now_rel() + kPeriodUs;
            wait_consumer(1000.0);
            continue;
          }
          if (issued >= kMaxPerWake) {
            wait_consumer(1000.0);
            now = now_rel();
          }
          if (next_us + kResetUs < now) {
            eh::g_eh_audio_pump_clock_resets.fetch_add(1, std::memory_order_relaxed);
            const int32_t fill = eh::audio_ring_buffered();
            const bool depleted = recovery_enabled && eh::audio_ring_quanta() > 0 && fill < kLowFill;
            next_us = now - (depleted ? reset_debt_us(fill) : 0.0);
          }
        }
        return;
      }

      constexpr auto kFramePeriod = std::chrono::microseconds(5333);
      auto next_tick = clock::now();
      while (!kern.is_shutting_down()) {
        const int32_t w0 = __atomic_load_n(&eh::g_eh_audio_ring.write_frame, __ATOMIC_RELAXED);
        const int32_t r0 = __atomic_load_n(&eh::g_eh_audio_ring.read_frame, __ATOMIC_ACQUIRE);
        const int32_t buffered = w0 - r0;
        const bool consumer_active = (__atomic_load_n(&eh::g_eh_audio_ring.quanta, __ATOMIC_RELAXED) > 0);
        const bool need_refill = consumer_active && (buffered < 11264);

        auto now = clock::now();
        if (!need_refill && now < next_tick) {
          auto rem = next_tick - now;
          std::this_thread::sleep_for(rem > std::chrono::milliseconds(2)
                                          ? std::chrono::milliseconds(1)
                                          : std::chrono::microseconds(400));
          continue;
        }
        int burst = 0;
        while (burst < 16 && !kern.is_shutting_down()) {
          const int32_t wc = __atomic_load_n(&eh::g_eh_audio_ring.write_frame, __ATOMIC_RELAXED);
          const int32_t rc = __atomic_load_n(&eh::g_eh_audio_ring.read_frame, __ATOMIC_ACQUIRE);
          const int32_t cur_buf = wc - rc;
          const bool under_target = consumer_active && (cur_buf < 11264);
          if (!under_target && (next_tick > now || cur_buf >= 14336)) {
            break;
          }
          if (!run_cb(cur_buf, under_target ? eh::atrace::kCbRefill : 0u)) {
            next_tick = now + kFramePeriod;
            break;
          }
          ++burst;
          if (!under_target) {
            next_tick += kFramePeriod;
          } else {
            next_tick = now + kFramePeriod;
          }
          now = clock::now();
        }
        if (burst == 0) eh::atrace::g_pump_spins.fetch_add(1, std::memory_order_relaxed);
        if (next_tick + std::chrono::milliseconds(160) < now) {
          eh::g_eh_audio_pump_clock_resets.fetch_add(1, std::memory_order_relaxed);
          next_tick = now;
        }
      }
    }).detach();
  }
  if (handle_out) eh::g_st32(base, handle_out, 0x41554401u);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(XAudioUnregisterRenderDriverClient) {
  eh::EhKernel::instance().xaudio_client_cb.store(0, std::memory_order_release);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

namespace eh {
uint32_t audio_ring_ptr() noexcept {
  return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&g_eh_audio_ring));
}
uint32_t audio_nonzero_frames() noexcept {
  return g_eh_audio_nonzero_frames.load(std::memory_order_relaxed);
}
uint32_t audio_peak_milli() noexcept {
  return g_eh_audio_peak_milli.load(std::memory_order_relaxed);
}
uint64_t audio_pump_callbacks() noexcept { return g_eh_audio_pump_callbacks.load(std::memory_order_relaxed); }
uint64_t audio_pump_refill_callbacks() noexcept { return g_eh_audio_pump_refill_callbacks.load(std::memory_order_relaxed); }
uint32_t audio_take_pump_cb_max_us() noexcept { return g_eh_audio_pump_cb_max_us.exchange(0u, std::memory_order_relaxed); }
uint32_t audio_peek_pump_cb_max_us() noexcept { return g_eh_audio_pump_cb_max_us.load(std::memory_order_relaxed); }
uint64_t audio_pump_clock_resets() noexcept { return g_eh_audio_pump_clock_resets.load(std::memory_order_relaxed); }
uint64_t audio_ring_dropped_frames() noexcept { return g_eh_audio_ring_dropped_frames.load(std::memory_order_relaxed); }
int32_t audio_ring_buffered() noexcept {
  return __atomic_load_n(&g_eh_audio_ring.write_frame, __ATOMIC_ACQUIRE) -
         __atomic_load_n(&g_eh_audio_ring.read_frame, __ATOMIC_ACQUIRE);
}
int32_t audio_ring_quanta() noexcept { return __atomic_load_n(&g_eh_audio_ring.quanta, __ATOMIC_RELAXED); }
}

EH_EXPORT(XAudioSubmitRenderDriverFrame) {
  auto& k = eh::EhKernel::instance();
  const uint64_t n = k.telemetry().audio_frames_submitted.fetch_add(1, std::memory_order_relaxed) + 1;
  const uint32_t frame_va = eh::arg_u32(ctx, base, 1);
  if (frame_va) {
    const uint8_t* src = eh::guest_ptr(base, frame_va);
    auto read_be_f32 = [](const uint8_t* p) -> float {
      uint32_t u = (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
                   (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
      float f = 0.0f;
      std::memcpy(&f, &u, sizeof(float));
      return (f == f && f > -10.0f && f < 10.0f) ? f : 0.0f;
    };
    float stereo_l[256];
    float stereo_r[256];
    float peak = 0.0f;
    for (int32_t i = 0; i < 256; ++i) {
      const float fl = read_be_f32(src + (0 * 256 + i) * 4);
      const float fr = read_be_f32(src + (1 * 256 + i) * 4);
      const float fc = read_be_f32(src + (2 * 256 + i) * 4);
      const float lfe = read_be_f32(src + (3 * 256 + i) * 4);
      const float sl = read_be_f32(src + (4 * 256 + i) * 4);
      const float sr = read_be_f32(src + (5 * 256 + i) * 4);
      const float l = std::clamp(fl + 0.707f * fc + 0.5f * lfe + 0.707f * sl, -0.98f, 0.98f);
      const float r = std::clamp(fr + 0.707f * fc + 0.5f * lfe + 0.707f * sr, -0.98f, 0.98f);
      stereo_l[i] = l;
      stereo_r[i] = r;
      const float a = std::max(std::abs(l), std::abs(r));
      if (a > peak) peak = a;
    }

    const int32_t w0 = __atomic_load_n(&eh::g_eh_audio_ring.write_frame, __ATOMIC_RELAXED);
    const int32_t r0 = __atomic_load_n(&eh::g_eh_audio_ring.read_frame, __ATOMIC_ACQUIRE);
    const int32_t used = w0 - r0;
    const int32_t free_frames = (used < 32768) ? (32768 - used) : 0;
    const int32_t push_n = std::min<int32_t>(256, free_frames);
    for (int32_t i = 0; i < push_n; ++i) {
      const uint32_t slot = static_cast<uint32_t>((w0 + i) & 32767) * 2u;
      eh::g_eh_audio_ring.pcm[slot] = stereo_l[i];
      eh::g_eh_audio_ring.pcm[slot + 1u] = stereo_r[i];
    }
    if (push_n < 256) {
      eh::g_eh_audio_ring_dropped_frames.fetch_add(static_cast<uint64_t>(256 - push_n), std::memory_order_relaxed);
    }
    if (push_n > 0) {
      __atomic_store_n(&eh::g_eh_audio_ring.write_frame, w0 + push_n, __ATOMIC_RELEASE);
    }
    {
      static uint64_t s_recent[16] = {};
      static uint32_t s_recent_n = 0;
      uint32_t repeat_dist = 0;
      const uint32_t peak_milli = static_cast<uint32_t>(peak * 1000.0f);
      uint64_t hsh = 0;
      if (peak_milli >= 1u) {
        hsh = 1469598103934665603ull;
        for (uint32_t b = 0; b < 256u * 6u * 4u; ++b) {
          hsh ^= src[b];
          hsh *= 1099511628211ull;
        }
        if (hsh == 0) hsh = 1;
        const uint32_t have = std::min<uint32_t>(s_recent_n, 16u);
        for (uint32_t d = 1; d <= have; ++d) {
          if (s_recent[(s_recent_n - d) & 15u] == hsh) {
            repeat_dist = d;
            break;
          }
        }
        if (repeat_dist) eh::atrace::g_repeat_blocks.fetch_add(1, std::memory_order_relaxed);
      }
      s_recent[s_recent_n & 15u] = hsh;
      ++s_recent_n;
      eh::atrace::g_sub.push(eh::atrace::SubRec{eh::atrace::now_us(), peak_milli, repeat_dist, w0 + push_n - r0, frame_va});
    }
    if (peak > 1e-4f) {
      const uint32_t pm = static_cast<uint32_t>(peak * 1000.0f);
      uint32_t prev = eh::g_eh_audio_peak_milli.load(std::memory_order_relaxed);
      while (pm > prev && !eh::g_eh_audio_peak_milli.compare_exchange_weak(prev, pm, std::memory_order_relaxed)) {}
      const uint32_t nz = eh::g_eh_audio_nonzero_frames.fetch_add(1, std::memory_order_relaxed) + 1;
      if (nz == 1 || (nz % 1000) == 0) {
        std::printf("[eh-audio] non-zero PCM frame #%u (total=%llu peak=%.3f)\n",
                    nz, static_cast<unsigned long long>(n), peak);
      }
    }
    eh_host_audio_submit_frame(src, 256u * 6u * 4u);
    eh::eh_wake_short_sleepers();
  }
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(XAudioGetSpeakerConfig) {
  uint32_t out_va = eh::arg_u32(ctx, base, 0);
  if (out_va) eh::g_st32(base, out_va, 0x00010001u);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}
EH_EXPORT(XAudioGetVoiceCategoryVolume) {
  uint32_t out_va = eh::arg_u32(ctx, base, 1);
  if (out_va) eh::g_st32(base, out_va, 0x3F800000u);
  eh::ret_u32(ctx, eh::kStatusSuccess);
}
EH_EXPORT(XAudioEnableDucker) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(XAudioGetDuckerAttackTime) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(XAudioGetDuckerHoldTime) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(XAudioGetDuckerLevel) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(XAudioGetDuckerReleaseTime) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(XAudioGetDuckerThreshold) { eh::ret_u32(ctx, eh::kStatusSuccess); }

EH_EXPORT(XMACreateContext) {
  const uint32_t out_va = eh::arg_u32(ctx, base, 0);
  uint32_t ctx_va = eh::EhKernel::instance().xma_alloc_context();
  if (out_va) eh::g_st32(base, out_va, ctx_va);
  eh::ret_u32(ctx, ctx_va ? eh::kStatusSuccess : 0xC0000017u);
}
EH_EXPORT(XMAReleaseContext) {
  eh::EhKernel::instance().xma_free_context(eh::arg_u32(ctx, base, 0));
  eh::ret_u32(ctx, eh::kStatusSuccess);
}

EH_EXPORT(XAudioCaptureRenderDriverFrame) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(XAudioGetRenderDriverTic) {
  const uint32_t out_va = eh::arg_u32(ctx, base, 0);
  if (out_va) eh::g_st32(base, out_va, static_cast<uint32_t>(rex::chrono::Clock::QueryHostUptimeMillis()));
  eh::ret_u32(ctx, eh::kStatusSuccess);
}
EH_EXPORT(XAudioRegisterRenderDriverMECClient) { eh::ret_u32(ctx, eh::kStatusSuccess); }
EH_EXPORT(XAudioUnregisterRenderDriverMECClient) { eh::ret_u32(ctx, eh::kStatusSuccess); }
