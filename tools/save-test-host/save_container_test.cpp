#include <eh_gpu_frontend.hpp>
#include <eh_kernel.hpp>
#include <eh_xma_decoder.hpp>
#include <rex/chrono/clock.h>
#include <rex/ppc/context.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

extern "C" {
void __imp__NtCreateFile(PPCContext& ctx, uint8_t* base);
void __imp__NtOpenFile(PPCContext& ctx, uint8_t* base);
void __imp__NtReadFile(PPCContext& ctx, uint8_t* base);
void __imp__NtWriteFile(PPCContext& ctx, uint8_t* base);
void __imp__NtFlushBuffersFile(PPCContext& ctx, uint8_t* base);
void __imp__NtSetInformationFile(PPCContext& ctx, uint8_t* base);
void __imp__NtQueryInformationFile(PPCContext& ctx, uint8_t* base);
void __imp__NtQueryFullAttributesFile(PPCContext& ctx, uint8_t* base);
void __imp__NtClose(PPCContext& ctx, uint8_t* base);
void __imp__NtCreateEvent(PPCContext& ctx, uint8_t* base);

void __imp__XamContentCreateEnumerator(PPCContext& ctx, uint8_t* base);
void __imp__XamEnumerate(PPCContext& ctx, uint8_t* base);
void __imp__XamContentCreate(PPCContext& ctx, uint8_t* base);
void __imp__XamContentCreateEx(PPCContext& ctx, uint8_t* base);
void __imp__XamContentCreateInternal(PPCContext& ctx, uint8_t* base);
void __imp__XamContentFlush(PPCContext& ctx, uint8_t* base);
void __imp__XamContentClose(PPCContext& ctx, uint8_t* base);
void __imp__XamContentDelete(PPCContext& ctx, uint8_t* base);
void __imp__XamContentDeleteInternal(PPCContext& ctx, uint8_t* base);
void __imp__XamContentGetCreator(PPCContext& ctx, uint8_t* base);
void __imp__XamGetOverlappedResult(PPCContext& ctx, uint8_t* base);
}

namespace eh {
uint32_t save_ipc_ptr() noexcept;
void save_ipc_wake_shutdown() noexcept;
void xam_content_reset_state();
void eh_poll_timers();
int eh_load_xex2_with_patch(const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t[16],
                            uint8_t*, uint8_t*, EhLoadedXex*) {
  return -1;
}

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

namespace {
std::atomic<uint32_t> g_fallback_host_vfs_hits{0};
bool path_starts_with_save(const char* p) {
  if (!p) return false;
  return (p[0] == 's' || p[0] == 'S') && (p[1] == 'a' || p[1] == 'A') &&
         (p[2] == 'v' || p[2] == 'V') && (p[3] == 'e' || p[3] == 'E') && p[4] == ':';
}
}

extern "C" {
int32_t eh_host_vfs_open(const char* p, uint32_t, uint64_t*, int32_t*) {
  if (path_starts_with_save(p)) g_fallback_host_vfs_hits.fetch_add(1);
  return -1;
}
int32_t eh_host_vfs_stat(const char* p, uint64_t*, int32_t*) {
  if (path_starts_with_save(p)) g_fallback_host_vfs_hits.fetch_add(1);
  return -1;
}
int32_t eh_host_vfs_pread(const char* p, uint64_t, uint8_t*, uint32_t) {
  if (path_starts_with_save(p)) g_fallback_host_vfs_hits.fetch_add(1);
  return -1;
}
int32_t eh_host_vfs_pwrite(const char* p, uint64_t, const uint8_t*, uint32_t) {
  if (path_starts_with_save(p)) g_fallback_host_vfs_hits.fetch_add(1);
  return -1;
}
int32_t eh_host_vfs_readdir(const char* p, const char*, char*, uint32_t) {
  if (path_starts_with_save(p)) g_fallback_host_vfs_hits.fetch_add(1);
  return 0;
}
void eh_host_vfs_close(int32_t) {}
int32_t eh_host_vfs_flush(const char* p) {
  if (path_starts_with_save(p)) g_fallback_host_vfs_hits.fetch_add(1);
  return -1;
}
int32_t eh_host_vfs_truncate(const char* p, uint64_t) {
  if (path_starts_with_save(p)) g_fallback_host_vfs_hits.fetch_add(1);
  return -1;
}
int32_t eh_host_vfs_delete(const char* p, int32_t) {
  if (path_starts_with_save(p)) g_fallback_host_vfs_hits.fetch_add(1);
  return -1;
}
int32_t eh_host_vfs_rename(const char* p1, const char* p2, int32_t) {
  if (path_starts_with_save(p1) || path_starts_with_save(p2)) g_fallback_host_vfs_hits.fetch_add(1);
  return -1;
}
void eh_host_gpu_on_pm4_batch(const uint32_t*, uint32_t) {}
void eh_host_gpu_on_swap(uint32_t, uint32_t, uint32_t, uint64_t) {}
void eh_host_audio_submit_frame(const uint8_t*, uint32_t) {}
void eh_host_input_poll(uint32_t, uint16_t*, uint8_t*, uint8_t*, int16_t*, int16_t*, int16_t*, int16_t*) {}
}

namespace {

struct MockSaveIpcView {
  int32_t state;
  uint32_t op;
  uint32_t arg0;
  int32_t res0;
  uint32_t res1;
  uint32_t path1_len;
  uint32_t path2_len;
  uint32_t reserved;
  uint64_t offset64;
  uint64_t res64;
  uint8_t path1[512];
  uint8_t path2[512];
  uint8_t pad[16];
  uint8_t payload[262144];
};
static_assert(sizeof(MockSaveIpcView) == 263232u);

std::string norm_rel(const std::string& raw) {
  std::string s = raw;
  for (char& c : s) {
    if (c == '\\') c = '/';
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  if (s.rfind("/?\?/", 0) == 0) s = s.substr(4);
  size_t col = s.find(':');
  if (col != std::string::npos) s = s.substr(col + 1);
  while (!s.empty() && s.front() == '/') s.erase(s.begin());
  while (!s.empty() && s.back() == '/') s.pop_back();
  return s;
}

bool match_wc(const std::string& text, const std::string& pat) {
  size_t si = 0, pi = 0, starP = std::string::npos, starS = 0;
  std::string s = text, p = pat.empty() ? "*" : pat;
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  for (char& c : p) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  while (si < s.size()) {
    if (pi < p.size() && (p[pi] == '?' || p[pi] == s[si])) {
      ++si;
      ++pi;
    } else if (pi < p.size() && p[pi] == '*') {
      starP = pi++;
      starS = si;
    } else if (starP != std::string::npos) {
      pi = starP + 1;
      si = ++starS;
    } else {
      return false;
    }
  }
  while (pi < p.size() && p[pi] == '*') ++pi;
  return pi == p.size();
}

struct MemSaveBackend {
  std::mutex mu;
  std::map<std::string, std::vector<uint8_t>> files;
  std::set<std::string> dirs{""};
  uint32_t flushes = 0;
  uint32_t ops = 0;
  bool fail_flush = false;
  bool fail_delete = false;
  std::string fail_delete_prefix;

  void ensure_parent_dirs(const std::string& rel) {
    size_t pos = 0;
    while ((pos = rel.find('/', pos)) != std::string::npos) {
      dirs.insert(rel.substr(0, pos));
      ++pos;
    }
  }

  void handle_req(MockSaveIpcView* ipc) {
    std::lock_guard<std::mutex> lk(mu);
    ++ops;
    const std::string p1(reinterpret_cast<const char*>(ipc->path1), std::min<uint32_t>(ipc->path1_len, 512u));
    const std::string p2(reinterpret_cast<const char*>(ipc->path2), std::min<uint32_t>(ipc->path2_len, 512u));
    const std::string r1 = norm_rel(p1);
    const std::string r2 = norm_rel(p2);
    int32_t res0 = -1;
    uint32_t res1 = 0;
    uint64_t res64 = 0;

    switch (ipc->op) {
      case 1u: {
        const bool want_dir = (ipc->arg0 & 0x100u) != 0;
        const uint32_t disp = ipc->arg0 & 0xFFu;
        if (r1.empty() || dirs.count(r1)) {
          res0 = 0;
          res1 = 1u;
          res64 = 0;
        } else if (auto it = files.find(r1); it != files.end()) {
          if (disp == 0u || disp == 4u || disp == 5u) it->second.clear();
          res0 = 0;
          res1 = 0u;
          res64 = it->second.size();
        } else if (disp != 1u && disp != 4u) {
          ensure_parent_dirs(r1);
          if (want_dir) {
            dirs.insert(r1);
            res0 = 0;
            res1 = 1u;
            res64 = 0;
          } else {
            files[r1] = {};
            res0 = 0;
            res1 = 0u;
            res64 = 0;
          }
        }
        break;
      }
      case 2u: {
        auto it = files.find(r1);
        if (it != files.end()) {
          const uint64_t off = ipc->offset64;
          const uint32_t want = std::min<uint32_t>(ipc->arg0, 262144u);
          if (off >= it->second.size()) {
            res0 = 0;
          } else {
            const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(want, it->second.size() - off));
            std::memcpy(ipc->payload, it->second.data() + off, take);
            res0 = static_cast<int32_t>(take);
          }
        }
        break;
      }
      case 3u: {
        ensure_parent_dirs(r1);
        auto& buf = files[r1];
        const uint64_t off = ipc->offset64;
        const uint32_t len = std::min<uint32_t>(ipc->arg0, 262144u);
        if (off + len > buf.size()) buf.resize(static_cast<size_t>(off + len));
        if (len > 0) std::memcpy(buf.data() + off, ipc->payload, len);
        res0 = static_cast<int32_t>(len);
        break;
      }
      case 4u: {
        if (dirs.count(r1)) {
          std::string prefix = r1.empty() ? "" : (r1 + "/");
          std::map<std::string, std::pair<uint64_t, bool>> rows;
          for (const auto& d : dirs) {
            if (d.empty() || d == r1) continue;
            if (!prefix.empty() && d.rfind(prefix, 0) != 0) continue;
            std::string rest = d.substr(prefix.size());
            if (rest.find('/') == std::string::npos && match_wc(rest, p2)) {
              rows[rest] = {0, true};
            }
          }
          for (const auto& kv : files) {
            if (!prefix.empty() && kv.first.rfind(prefix, 0) != 0) continue;
            std::string rest = kv.first.substr(prefix.size());
            if (rest.find('/') == std::string::npos && match_wc(rest, p2)) {
              rows[rest] = {kv.second.size(), false};
            }
          }
          std::string out;
          for (const auto& r : rows) {
            out += r.first + "\t" + std::to_string(r.second.first) + "\t" + (r.second.second ? "1\n" : "0\n");
          }
          const uint32_t n = static_cast<uint32_t>(std::min<size_t>(out.size(), 262144u));
          std::memcpy(ipc->payload, out.data(), n);
          res0 = static_cast<int32_t>(n);
        } else {
          res0 = 0;
        }
        break;
      }
      case 5u: {
        ++flushes;
        res0 = fail_flush ? -1 : 0;
        break;
      }
      case 6u: {
        auto it = files.find(r1);
        if (it != files.end()) {
          it->second.resize(static_cast<size_t>(ipc->offset64));
          res0 = 0;
        }
        break;
      }
      case 7u: {
        if (fail_delete || (!fail_delete_prefix.empty() && r1.rfind(fail_delete_prefix, 0) == 0)) {
          res0 = -1;
          break;
        }
        const bool rec = ipc->arg0 != 0;
        if (files.erase(r1) > 0) {
          res0 = 0;
        } else if (dirs.count(r1)) {
          const std::string pfx = r1 + "/";
          bool has_kids = false;
          for (const auto& kv : files) if (kv.first.rfind(pfx, 0) == 0) has_kids = true;
          for (const auto& d : dirs) if (d.rfind(pfx, 0) == 0) has_kids = true;
          if (has_kids && !rec) {
            res0 = -1;
          } else {
            for (auto it = files.begin(); it != files.end();) {
              if (it->first.rfind(pfx, 0) == 0) it = files.erase(it);
              else ++it;
            }
            for (auto it = dirs.begin(); it != dirs.end();) {
              if (*it == r1 || it->rfind(pfx, 0) == 0) it = dirs.erase(it);
              else ++it;
            }
            res0 = 0;
          }
        }
        break;
      }
      case 8u: {
        const bool rep = ipc->arg0 != 0;
        auto it = files.find(r1);
        if (it != files.end()) {
          if (!rep && files.count(r2)) {
            res0 = -1;
          } else {
            ensure_parent_dirs(r2);
            files[r2] = std::move(it->second);
            files.erase(it);
            res0 = 0;
          }
        }
        break;
      }
      default:
        break;
    }
    ipc->res0 = res0;
    ipc->res1 = res1;
    ipc->res64 = res64;
  }
};

uint32_t call_sys(void (*fn)(PPCContext&, uint8_t*), uint32_t a0 = 0, uint32_t a1 = 0,
                  uint32_t a2 = 0, uint32_t a3 = 0, uint32_t a4 = 0, uint32_t a5 = 0,
                  uint32_t a6 = 0, uint32_t a7 = 0, uint32_t a8 = 0) {
  static uint32_t s_stack_va = 0;
  if (!s_stack_va) s_stack_va = eh::EhKernel::instance().mem().alloc_stack(65536u) + 61440u;
  PPCContext ctx{};
  ctx.r1.u64 = s_stack_va;
  ctx.r3.u64 = a0;
  ctx.r4.u64 = a1;
  ctx.r5.u64 = a2;
  ctx.r6.u64 = a3;
  ctx.r7.u64 = a4;
  ctx.r8.u64 = a5;
  ctx.r9.u64 = a6;
  ctx.r10.u64 = a7;
  eh::g_st32(nullptr, s_stack_va + 0x54u, a8);
  fn(ctx, nullptr);
  return ctx.r3.u32;
}

void write_oa(uint32_t oa_va, uint32_t ansi_va, uint32_t str_va, const char* path) {
  const uint16_t len = static_cast<uint16_t>(std::strlen(path));
  std::memcpy(eh::guest_ptr(nullptr, str_va), path, len + 1u);
  eh::g_st16(nullptr, ansi_va + 0u, len);
  eh::g_st16(nullptr, ansi_va + 2u, len + 1u);
  eh::g_st32(nullptr, ansi_va + 4u, str_va);
  eh::g_st32(nullptr, oa_va + 0u, 0u);
  eh::g_st32(nullptr, oa_va + 4u, ansi_va);
  eh::g_st32(nullptr, oa_va + 8u, 0u);
}

void write_xcontent_data(uint32_t va, uint32_t dev_id, uint32_t ctype, const char* display_ascii,
                         const char* fname, bool aggregate = false, uint64_t xuid = 0,
                         uint32_t title_id = 0) {
  std::memset(eh::guest_ptr(nullptr, va), 0, aggregate ? 0x148u : 0x134u);
  eh::g_st32(nullptr, va + 0x00u, dev_id);
  eh::g_st32(nullptr, va + 0x04u, ctype);
  for (size_t i = 0; display_ascii[i] != '\0' && i < 127u; ++i) {
    eh::g_st16(nullptr, va + 0x08u + static_cast<uint32_t>(i) * 2u, static_cast<uint16_t>(display_ascii[i]));
  }
  const size_t flen = std::min<size_t>(std::strlen(fname), 42u);
  std::memcpy(eh::guest_ptr(nullptr, va + 0x108u), fname, flen);
  if (aggregate) {
    eh::g_st64(nullptr, va + 0x138u, xuid);
    eh::g_st32(nullptr, va + 0x140u, title_id);
  }
}

void write_cstr(uint32_t va, const char* s) {
  std::memcpy(eh::guest_ptr(nullptr, va), s, std::strlen(s) + 1u);
}

}

int main() {
  eh::EhLoadedXex xex{};
  xex.title_id = 0x4D5309C9u;
  xex.base_address = 0x82000000u;
  xex.image_size = 0x10000u;
  auto& k = eh::EhKernel::instance();
  k.init(xex, nullptr);
  const uint32_t stack_va = k.mem().alloc_stack(0x40000u);
  eh::init_guest_thread_structures(stack_va, 0x40000u, 0xF8001001u);

  MemSaveBackend backend;
  auto* ipc = reinterpret_cast<MockSaveIpcView*>(static_cast<uintptr_t>(eh::save_ipc_ptr()));
  std::atomic<bool> stop_worker{false};
  __atomic_store_n(&ipc->state, 0 , __ATOMIC_RELEASE);

  std::thread save_worker([&] {
    while (!stop_worker.load(std::memory_order_acquire)) {
      int32_t st = __atomic_load_n(&ipc->state, __ATOMIC_ACQUIRE);
      if (st == 1 ) {
        backend.handle_req(ipc);
        __atomic_store_n(&ipc->state, 2 , __ATOMIC_RELEASE);
#if defined(__wasm_atomics__)
        __builtin_wasm_memory_atomic_notify(&ipc->state, 1);
#endif
      } else {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    }
    __atomic_store_n(&ipc->state, -1 , __ATOMIC_RELEASE);
  });

  int passed = 0;
  int failed = 0;
  auto check = [&](const char* name, bool ok) {
    if (ok) {
      ++passed;
      std::printf("[save-test] PASS %s\n", name);
    } else {
      ++failed;
      std::printf("[save-test] FAIL %s\n", name);
    }
  };

  const uint32_t scratch = k.mem().alloc_virtual(0, 0x100000u, 0x1000u, 0x04u);
  const uint32_t root_va = scratch + 0x100u;
  const uint32_t xcd_va = scratch + 0x200u;
  const uint32_t disp_va = scratch + 0x400u;
  const uint32_t lic_va = scratch + 0x404u;
  const uint32_t ov_va = scratch + 0x420u;
  const uint32_t ov_len_va = scratch + 0x460u;
  const uint32_t enum_h_va = scratch + 0x470u;
  const uint32_t enum_sz_va = scratch + 0x474u;
  const uint32_t enum_cnt_va = scratch + 0x478u;
  const uint32_t enum_buf_va = scratch + 0x1000u;
  const uint32_t oa_va = scratch + 0x2000u;
  const uint32_t ansi_va = scratch + 0x2040u;
  const uint32_t str_va = scratch + 0x2080u;
  const uint32_t fh_va = scratch + 0x2200u;
  const uint32_t iosb_va = scratch + 0x2210u;
  const uint32_t info_va = scratch + 0x2240u;
  const uint32_t data_wr_va = scratch + 0x10000u;
  const uint32_t data_rd_va = scratch + 0x70000u;

  {
    const uint32_t rc_ce = call_sys(&__imp__XamContentCreateEnumerator, 0u, 1u, 1u, 0u, 4u, enum_sz_va, enum_h_va);
    const uint32_t eh_h = eh::g_ld32(nullptr, enum_h_va);
    const uint32_t sz_out = eh::g_ld32(nullptr, enum_sz_va);
    const uint32_t rc_en = call_sys(&__imp__XamEnumerate, eh_h, 0u, enum_buf_va, sz_out, enum_cnt_va, 0u);
    call_sys(&__imp__NtClose, eh_h);
    check("1_empty_enumerate_no_more_files",
          rc_ce == eh::kErrorSuccess && sz_out == 4u * 0x134u && rc_en == eh::kErrorNoMoreFiles &&
              eh::g_ld32(nullptr, enum_cnt_va) == 0u);
  }

  {
    write_cstr(root_va, "SynthSave");
    write_xcontent_data(xcd_va, 1u, 1u, "Synthetic Save", "SynthProfile");
    const uint32_t rc = call_sys(&__imp__XamContentCreateEx, 0u, root_va, xcd_va, 3u ,
                                 disp_va, lic_va, 0u, 0u, 0u);
    check("2_open_existing_missing_fails", rc == 3u );
  }

  {
    std::memset(eh::guest_ptr(nullptr, ov_va), 0, 32u);
    const uint32_t rc1 = call_sys(&__imp__XamContentCreateEx, 0u, root_va, xcd_va, 1u ,
                                  disp_va, lic_va, 0u, 0u, ov_va);
    const uint32_t ov_rc = call_sys(&__imp__XamGetOverlappedResult, ov_va, ov_len_va, 1u);
    const uint32_t disp1 = eh::g_ld32(nullptr, disp_va);
    const uint32_t rc2 = call_sys(&__imp__XamContentCreateEx, 0u, root_va, xcd_va, 1u ,
                                  disp_va, lic_va, 0u, 0u, 0u);
    check("3_create_new_and_already_exists",
          rc1 == eh::kErrorIoPending && ov_rc == eh::kErrorSuccess && disp1 == 1u &&
              eh::g_ld32(nullptr, ov_len_va) == 1u && rc2 == 183u);
  }

  constexpr uint32_t kBigBytes = 300u * 1024u + 137u;
  {
    uint8_t* wr = eh::guest_ptr(nullptr, data_wr_va);
    for (uint32_t i = 0; i < kBigBytes; ++i) {
      wr[i] = static_cast<uint8_t>(((i * 73u) ^ (i >> 5) ^ 0x5Au) & 0xFFu);
    }
    write_oa(oa_va, ansi_va, str_va, "SynthSave:\\playerdatabase");
    const uint32_t st_cr = call_sys(&__imp__NtCreateFile, fh_va, 0x40000000u, oa_va, iosb_va, 0u, 0u, 0u,
                                    5u , 0x20u );
    const uint32_t fh = eh::g_ld32(nullptr, fh_va);
    const uint32_t st_wr = call_sys(&__imp__NtWriteFile, fh, 0u, 0u, 0u, iosb_va, data_wr_va, kBigBytes, 0u);
    const uint32_t wr_len = eh::g_ld32(nullptr, iosb_va + 4u);
    const uint32_t st_fl = call_sys(&__imp__NtFlushBuffersFile, fh, iosb_va);
    const uint32_t st_cl = call_sys(&__imp__NtClose, fh);
    check("4_write_300kib_multichunk_and_flush",
          st_cr == eh::kStatusSuccess && st_wr == eh::kStatusSuccess && wr_len == kBigBytes &&
              st_fl == eh::kStatusSuccess && st_cl == eh::kStatusSuccess);
  }

  {
    write_oa(oa_va, ansi_va, str_va, "SynthSave:\\temp.sav");
    call_sys(&__imp__NtCreateFile, fh_va, 0x40000000u, oa_va, iosb_va, 0u, 0u, 0u, 5u, 0x20u);
    const uint32_t fh = eh::g_ld32(nullptr, fh_va);
    call_sys(&__imp__NtWriteFile, fh, 0u, 0u, 0u, iosb_va, data_wr_va, 1024u, 0u);
    eh::g_st64(nullptr, info_va, 64ull);
    const uint32_t st_tr = call_sys(&__imp__NtSetInformationFile, fh, iosb_va, info_va, 8u, 20u);
    const uint32_t rname_str_va = str_va + 0x100u;
    const char* rname = "liveries\\1.liv";
    std::memcpy(eh::guest_ptr(nullptr, rname_str_va), rname, std::strlen(rname) + 1u);
    eh::g_st32(nullptr, info_va + 0u, 1u);
    eh::g_st32(nullptr, info_va + 4u, 0u);
    eh::g_st16(nullptr, info_va + 8u, static_cast<uint16_t>(std::strlen(rname)));
    eh::g_st16(nullptr, info_va + 10u, static_cast<uint16_t>(std::strlen(rname) + 1u));
    eh::g_st32(nullptr, info_va + 12u, rname_str_va);
    const uint32_t st_rn = call_sys(&__imp__NtSetInformationFile, fh, iosb_va, info_va, 16u, 10u);
    call_sys(&__imp__NtClose, fh);

    write_oa(oa_va, ansi_va, str_va, "SynthSave:\\ephemeral.tmp");
    call_sys(&__imp__NtCreateFile, fh_va, 0x40000000u, oa_va, iosb_va, 0u, 0u, 0u, 5u, 0x20u);
    const uint32_t fh_del = eh::g_ld32(nullptr, fh_va);
    call_sys(&__imp__NtWriteFile, fh_del, 0u, 0u, 0u, iosb_va, data_wr_va, 16u, 0u);
    eh::g_st8(nullptr, info_va, 1u);
    const uint32_t st_disp = call_sys(&__imp__NtSetInformationFile, fh_del, iosb_va, info_va, 1u, 13u);
    call_sys(&__imp__NtClose, fh_del);

    write_oa(oa_va, ansi_va, str_va, "SynthSave:\\liveries\\1.liv");
    const uint32_t q_new = call_sys(&__imp__NtQueryFullAttributesFile, oa_va, info_va);
    const uint64_t new_sz = eh::g_ld64(nullptr, info_va + 40u);
    write_oa(oa_va, ansi_va, str_va, "SynthSave:\\ephemeral.tmp");
    const uint32_t q_del = call_sys(&__imp__NtQueryFullAttributesFile, oa_va, info_va);
    check("5_truncate_rename_delete_on_close",
          st_tr == eh::kStatusSuccess && st_rn == eh::kStatusSuccess && st_disp == eh::kStatusSuccess &&
              q_new == eh::kStatusSuccess && new_sz == 64ull && q_del == eh::kStatusObjectNameNotFound);
  }

  {
    const uint32_t fl_before = backend.flushes;
    const uint32_t rc_fl = call_sys(&__imp__XamContentFlush, root_va, 0u);
    const uint32_t rc_cl = call_sys(&__imp__XamContentClose, root_va, 0u);
    write_oa(oa_va, ansi_va, str_va, "SynthSave:\\playerdatabase");
    const uint32_t q_after = call_sys(&__imp__NtQueryFullAttributesFile, oa_va, info_va);
    check("6_flush_and_close_unmounts_root",
          rc_fl == eh::kErrorSuccess && rc_cl == eh::kErrorSuccess && backend.flushes > fl_before &&
              q_after == eh::kStatusObjectNameNotFound);
  }

  {
    eh::xam_content_reset_state();
    const uint32_t rc_ce = call_sys(&__imp__XamContentCreateEnumerator, 0u, 1u, 1u, 0u, 4u, enum_sz_va, enum_h_va);
    const uint32_t eh_h = eh::g_ld32(nullptr, enum_h_va);
    const uint32_t rc_en1 = call_sys(&__imp__XamEnumerate, eh_h, 0u, enum_buf_va, 4u * 0x134u, enum_cnt_va, 0u);
    const uint32_t cnt1 = eh::g_ld32(nullptr, enum_cnt_va);
    const uint32_t rc_en2 = call_sys(&__imp__XamEnumerate, eh_h, 0u, enum_buf_va, 4u * 0x134u, enum_cnt_va, 0u);
    call_sys(&__imp__NtClose, eh_h);

    const uint32_t dev_out = eh::g_ld32(nullptr, enum_buf_va + 0x00u);
    const uint32_t type_out = eh::g_ld32(nullptr, enum_buf_va + 0x04u);
    const uint16_t disp_c0 = eh::g_ld16(nullptr, enum_buf_va + 0x08u);
    std::string fname_out(reinterpret_cast<const char*>(eh::guest_ptr(nullptr, enum_buf_va + 0x108u)));

    const uint32_t rc_open = call_sys(&__imp__XamContentCreateEx, 0u, root_va, enum_buf_va, 4u ,
                                      disp_va, lic_va, 0u, 0u, 0u);
    const uint32_t disp2 = eh::g_ld32(nullptr, disp_va);

    write_oa(oa_va, ansi_va, str_va, "SynthSave:\\playerdatabase");
    const uint32_t st_op = call_sys(&__imp__NtOpenFile, fh_va, 0x80000000u, oa_va, iosb_va, 7u, 0x20u );
    const uint32_t fh = eh::g_ld32(nullptr, fh_va);
    std::memset(eh::guest_ptr(nullptr, data_rd_va), 0, kBigBytes);
    const uint32_t st_rd = call_sys(&__imp__NtReadFile, fh, 0u, 0u, 0u, iosb_va, data_rd_va, kBigBytes, 0u);
    const uint32_t rd_len = eh::g_ld32(nullptr, iosb_va + 4u);
    call_sys(&__imp__NtClose, fh);
    const bool bytes_eq = std::memcmp(eh::guest_ptr(nullptr, data_wr_va),
                                      eh::guest_ptr(nullptr, data_rd_va), kBigBytes) == 0;
    check("7_reload_enumerate_reopen_existing_and_300kib_parity",
          rc_ce == eh::kErrorSuccess && rc_en1 == eh::kErrorSuccess && cnt1 == 1u &&
              rc_en2 == eh::kErrorNoMoreFiles && dev_out == 1u && type_out == 1u && disp_c0 == 'S' &&
              fname_out == "SynthProfile" && rc_open == eh::kErrorSuccess && disp2 == 2u &&
              st_op == eh::kStatusSuccess && st_rd == eh::kStatusSuccess && rd_len == kBigBytes && bytes_eq);
  }

  {
    const uint32_t agg_va = scratch + 0x500u;
    write_cstr(root_va, "AggSave");
    write_xcontent_data(agg_va, 1u, 1u, "Agg Save", "AggSlot", true, 0xE000000012345678ull, 0x4D5309C9u);
    const uint32_t rc_agg = call_sys(&__imp__XamContentCreateInternal, root_va, agg_va, 1u ,
                                     disp_va, lic_va, 0u, 0u, 0u);
    const uint32_t disp_agg = eh::g_ld32(nullptr, disp_va);
    uint64_t saved_xuid = 0;
    uint32_t saved_tid = 0;
    {
      std::lock_guard<std::mutex> lk(backend.mu);
      auto it = backend.files.find("_meta/00000001_aggslot.bin");
      if (it != backend.files.end() && it->second.size() == 328u) {
        std::memcpy(&saved_xuid, it->second.data() + 316u, 8u);
        std::memcpy(&saved_tid, it->second.data() + 324u, 4u);
      }
    }

    const uint32_t is_user_va = scratch + 0x700u;
    const uint32_t xuid_out_va = scratch + 0x708u;
    const uint32_t rc_cr = call_sys(&__imp__XamContentGetCreator, 0u, xcd_va, is_user_va, xuid_out_va, 0u);
    const uint32_t is_user = eh::g_ld32(nullptr, is_user_va);
    const uint64_t xuid_out = eh::g_ld64(nullptr, xuid_out_va);

    const uint32_t rc_del1 = call_sys(&__imp__XamContentDelete, 0u, xcd_va, 0u);
    const uint32_t rc_del2 = call_sys(&__imp__XamContentDeleteInternal, agg_va, 0u);
    const uint32_t rc_cr_gone = call_sys(&__imp__XamContentGetCreator, 0u, xcd_va, is_user_va, xuid_out_va, 0u);
    call_sys(&__imp__XamContentCreateEnumerator, 0u, 1u, 1u, 0u, 4u, enum_sz_va, enum_h_va);
    const uint32_t eh_h = eh::g_ld32(nullptr, enum_h_va);
    const uint32_t rc_en_empty = call_sys(&__imp__XamEnumerate, eh_h, 0u, enum_buf_va, 4u * 0x134u, enum_cnt_va, 0u);
    call_sys(&__imp__NtClose, eh_h);

    check("8_aggregate_offsets_creator_and_delete",
          rc_agg == eh::kErrorSuccess && disp_agg == 1u && saved_xuid == 0xE000000012345678ull &&
              saved_tid == 0x4D5309C9u && rc_cr == eh::kErrorSuccess && is_user == 1u &&
              xuid_out == 0xE000000045483031ull && rc_del1 == eh::kErrorSuccess &&
              rc_del2 == eh::kErrorSuccess && rc_cr_gone == 3u && rc_en_empty == eh::kErrorNoMoreFiles);
  }

  {
    write_cstr(root_va, "ErrSave");
    write_xcontent_data(xcd_va, 1u, 1u, "Error Test Save", "ErrSlot");
    const uint32_t rc_cr = call_sys(&__imp__XamContentCreateEx, 0u, root_va, xcd_va, 1u ,
                                    disp_va, lic_va, 0u, 0u, 0u);
    write_oa(oa_va, ansi_va, str_va, "ErrSave:\\slot.dat");
    const uint32_t st_fcr = call_sys(&__imp__NtCreateFile, fh_va, 0x40000000u, oa_va, iosb_va, 0u, 0u, 0u, 5u, 0x20u);
    const uint32_t fh = eh::g_ld32(nullptr, fh_va);
    call_sys(&__imp__NtWriteFile, fh, 0u, 0u, 0u, iosb_va, data_wr_va, 64u, 0u);

    {
      std::lock_guard<std::mutex> lk(backend.mu);
      backend.fail_flush = true;
    }
    const uint32_t st_nt_fl_err = call_sys(&__imp__NtFlushBuffersFile, fh, iosb_va);
    const uint32_t iosb_fl_err = eh::g_ld32(nullptr, iosb_va);
    const uint32_t rc_xam_fl_err = call_sys(&__imp__XamContentFlush, root_va, 0u);
    call_sys(&__imp__NtClose, fh);
    const uint32_t rc_xam_close_err = call_sys(&__imp__XamContentClose, root_va, 0u);
    {
      std::lock_guard<std::mutex> lk(backend.mu);
      backend.fail_flush = false;
    }

    {
      std::lock_guard<std::mutex> lk(backend.mu);
      backend.fail_delete_prefix = "c/";
    }
    const uint32_t rc_del_partial_err = call_sys(&__imp__XamContentDelete, 0u, xcd_va, 0u);
    const uint32_t is_user_va2 = scratch + 0x720u;
    const uint32_t xuid_out_va2 = scratch + 0x728u;
    const uint32_t rc_still_visible = call_sys(&__imp__XamContentGetCreator, 0u, xcd_va, is_user_va2, xuid_out_va2, 0u);
    {
      std::lock_guard<std::mutex> lk(backend.mu);
      backend.fail_delete_prefix.clear();
      backend.fail_delete = true;
    }
    const uint32_t rc_del_err = call_sys(&__imp__XamContentDelete, 0u, xcd_va, 0u);
    {
      std::lock_guard<std::mutex> lk(backend.mu);
      backend.fail_delete = false;
    }
    const uint32_t rc_del_ok = call_sys(&__imp__XamContentDelete, 0u, xcd_va, 0u);

    check("9_storage_error_propagation_flush_close_and_retryable_delete",
          rc_cr == eh::kErrorSuccess && st_fcr == eh::kStatusSuccess &&
              st_nt_fl_err != eh::kStatusSuccess && iosb_fl_err == st_nt_fl_err &&
              rc_xam_fl_err != eh::kErrorSuccess && rc_xam_close_err != eh::kErrorSuccess &&
              rc_del_partial_err != eh::kErrorSuccess && rc_still_visible == eh::kErrorSuccess &&
              rc_del_err != eh::kErrorSuccess && rc_del_ok == eh::kErrorSuccess);
  }

  check("10_zero_fallback_host_vfs_hits_for_save_mount",
        g_fallback_host_vfs_hits.load() == 0u && backend.ops > 20u);

  stop_worker.store(true, std::memory_order_release);
  eh::save_ipc_wake_shutdown();
  save_worker.join();
  k.shutdown();

  std::printf("{\"pass\":%s,\"passed\":%d,\"failed\":%d,\"ipcOps\":%u,\"flushes\":%u}\n",
              failed == 0 ? "true" : "false", passed, failed, backend.ops, backend.flushes);
  return failed == 0 ? 0 : 1;
}
