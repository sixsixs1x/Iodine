#include <eh_kernel.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace eh {
int32_t eh_vfs_open_path(const std::string& path, uint32_t disp_flags, uint64_t* out_size,
                         int32_t* out_is_dir);
int32_t eh_vfs_stat_path(const std::string& path, uint64_t* out_size, int32_t* out_is_dir);
int32_t eh_vfs_pread_path(const std::string& path, uint64_t offset, uint8_t* dst, uint32_t len);
int32_t eh_vfs_pwrite_path(const std::string& path, uint64_t offset, const uint8_t* src,
                           uint32_t len);
int32_t eh_vfs_readdir_path(const std::string& dir, const std::string& wildcard, char* dst,
                            uint32_t cap);
bool eh_vfs_flush_path(const std::string& path);
bool eh_vfs_delete_path(const std::string& path, bool recursive);
}

namespace {

uint32_t finish_async(uint8_t* base, uint32_t ov_va, uint32_t result, uint32_t length = 0u);

constexpr uint32_t kErrorPathNotFound = 3u;
constexpr uint32_t kErrorWriteFault = 29u;
constexpr uint32_t kErrorAlreadyExists = 183u;
constexpr uint32_t kXContentDataSize = 0x134u;
constexpr uint32_t kContentMetaDiskBytes = 328u;
constexpr uint32_t kContentMetaMagic = 0x43584845u;
constexpr uint32_t kContentMetaVersion = 1u;

struct XContentRecord {
  uint32_t device_id = 1u;
  uint32_t content_type = 1u;
  uint8_t display_name_raw[256]{};
  char file_name_raw[42]{};
  uint64_t xuid = 0;
  uint32_t title_id = 0;
};

struct ActiveContentMount {
  std::string root_lower;
  std::string container_key;
  std::string dir_path;
  std::string meta_path;
};

struct ContentEnumState {
  uint32_t items_per_enum = 1u;
  std::vector<XContentRecord> items;
};

std::mutex g_content_mu;
std::unordered_map<std::string, ActiveContentMount> g_content_mounts;
std::unordered_map<uint32_t, ContentEnumState> g_content_enums;

std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string extract_content_filename(const XContentRecord& r) {
  size_t len = 0;
  while (len < 42u && r.file_name_raw[len] != '\0') ++len;
  return std::string(r.file_name_raw, len);
}

std::string make_container_key(uint32_t content_type, const std::string& file_name) {
  std::string clean;
  clean.reserve(file_name.size());
  for (unsigned char ch : file_name) {
    if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
        ch == '.' || ch == '_' || ch == '-') {
      clean.push_back(static_cast<char>(std::tolower(ch)));
    } else {
      clean.push_back('_');
    }
  }
  while (!clean.empty() && clean.front() == '.') clean.erase(clean.begin());
  if (clean.empty() || clean == "." || clean == "..") return {};
  char prefix[16];
  std::snprintf(prefix, sizeof(prefix), "%08x_", content_type);
  return std::string(prefix) + clean;
}

bool read_guest_xcontent(uint8_t* base, uint32_t va, bool is_aggregate, XContentRecord& out) {
  if (!va) return false;
  out = XContentRecord{};
  out.device_id = eh::g_ld32(base, va + 0x00u);
  if (out.device_id == 0u) out.device_id = 1u;
  out.content_type = eh::g_ld32(base, va + 0x04u);
  std::memcpy(out.display_name_raw, eh::guest_ptr(base, va + 0x08u), 256u);
  std::memcpy(out.file_name_raw, eh::guest_ptr(base, va + 0x108u), 42u);
  if (is_aggregate) {
    out.xuid = eh::g_ld64(base, va + 0x138u);
    out.title_id = eh::g_ld32(base, va + 0x140u);
  } else {
    out.xuid = 0xE000000045483031ull;
    out.title_id = eh::EhKernel::instance().xex().title_id;
  }
  return true;
}

void write_guest_xcontent(uint8_t* base, uint32_t va, const XContentRecord& rec) {
  std::memset(eh::guest_ptr(base, va), 0, kXContentDataSize);
  eh::g_st32(base, va + 0x00u, rec.device_id ? rec.device_id : 1u);
  eh::g_st32(base, va + 0x04u, rec.content_type);
  std::memcpy(eh::guest_ptr(base, va + 0x08u), rec.display_name_raw, 256u);
  std::memcpy(eh::guest_ptr(base, va + 0x108u), rec.file_name_raw, 42u);
  eh::g_st8(base, va + 0x132u, 0u);
  eh::g_st8(base, va + 0x133u, 0u);
}

void encode_meta_disk(const XContentRecord& rec, uint8_t out[kContentMetaDiskBytes]) {
  std::memset(out, 0, kContentMetaDiskBytes);
  auto put_le32 = [&](size_t off, uint32_t v) { std::memcpy(out + off, &v, 4u); };
  auto put_le64 = [&](size_t off, uint64_t v) { std::memcpy(out + off, &v, 8u); };
  put_le32(0u, kContentMetaMagic);
  put_le32(4u, kContentMetaVersion);
  put_le32(8u, rec.device_id ? rec.device_id : 1u);
  put_le32(12u, rec.content_type);
  std::memcpy(out + 16u, rec.display_name_raw, 256u);
  std::memcpy(out + 272u, rec.file_name_raw, 42u);
  put_le64(316u, rec.xuid);
  put_le32(324u, rec.title_id);
}

bool decode_meta_disk(const uint8_t in[kContentMetaDiskBytes], XContentRecord& rec) {
  auto get_le32 = [&](size_t off) {
    uint32_t v = 0;
    std::memcpy(&v, in + off, 4u);
    return v;
  };
  auto get_le64 = [&](size_t off) {
    uint64_t v = 0;
    std::memcpy(&v, in + off, 8u);
    return v;
  };
  if (get_le32(0u) != kContentMetaMagic || get_le32(4u) != kContentMetaVersion) return false;
  rec = XContentRecord{};
  rec.device_id = get_le32(8u);
  rec.content_type = get_le32(12u);
  std::memcpy(rec.display_name_raw, in + 16u, 256u);
  std::memcpy(rec.file_name_raw, in + 272u, 42u);
  rec.xuid = get_le64(316u);
  rec.title_id = get_le32(324u);
  return true;
}

bool container_exists_on_save(const std::string& key) {
  if (key.empty()) return false;
  uint64_t msz = 0;
  int32_t mdir = 0;
  const std::string meta_path = "save:\\_meta\\" + key + ".bin";
  return eh::eh_vfs_stat_path(meta_path, &msz, &mdir) == 0 && mdir == 0 &&
         msz == kContentMetaDiskBytes;
}

bool write_container_meta(const std::string& key, const XContentRecord& rec) {
  uint64_t sz = 0;
  int32_t is_dir = 0;
  eh::eh_vfs_open_path("save:\\_meta", 3u | 0x100u, &sz, &is_dir);
  const std::string meta_path = "save:\\_meta\\" + key + ".bin";
  if (eh::eh_vfs_open_path(meta_path, 5u , &sz, &is_dir) < 0) return false;
  uint8_t raw[kContentMetaDiskBytes];
  encode_meta_disk(rec, raw);
  const int32_t w = eh::eh_vfs_pwrite_path(meta_path, 0, raw, kContentMetaDiskBytes);
  if (w != static_cast<int32_t>(kContentMetaDiskBytes)) return false;
  if (!eh::eh_vfs_flush_path(meta_path)) return false;
  return true;
}

bool close_content_root_locked(const std::string& root_name) {
  const std::string rl = to_lower_ascii(root_name);
  bool flush_ok = true;
  auto it = g_content_mounts.find(rl);
  if (it != g_content_mounts.end()) {
    const bool dir_flushed = eh::eh_vfs_flush_path(it->second.dir_path);
    const bool meta_flushed = eh::eh_vfs_flush_path(it->second.meta_path);
    flush_ok = dir_flushed && meta_flushed;
    g_content_mounts.erase(it);
  }
  if (!rl.empty()) {
    eh::EhKernel::instance().set_symlink(rl + ":", "");
  }
  return flush_ok;
}

uint32_t delete_content_locked(const std::string& key) {
  if (key.empty() || !container_exists_on_save(key)) return kErrorPathNotFound;
  for (auto it = g_content_mounts.begin(); it != g_content_mounts.end();) {
    if (it->second.container_key == key) {
      eh::EhKernel::instance().set_symlink(it->second.root_lower + ":", "");
      it = g_content_mounts.erase(it);
    } else {
      ++it;
    }
  }
  const std::string dir_path = "save:\\c\\" + key;
  const std::string meta_path = "save:\\_meta\\" + key + ".bin";
  const bool dir_ok = eh::eh_vfs_delete_path(dir_path, true);
  uint64_t dsz = 0;
  int32_t dis_dir = 0;
  const bool dir_still_exists = !dir_ok && (eh::eh_vfs_stat_path(dir_path, &dsz, &dis_dir) == 0);
  if (dir_still_exists) {
    return kErrorWriteFault;
  }
  if (!eh::eh_vfs_delete_path(meta_path, false)) {
    return kErrorWriteFault;
  }
  return eh::kErrorSuccess;
}

std::vector<XContentRecord> list_save_containers(uint32_t filter_type) {
  std::vector<XContentRecord> out;
  std::vector<char> buf(64 * 1024);
  const int32_t n = eh::eh_vfs_readdir_path("save:\\_meta", "*.bin", buf.data(),
                                            static_cast<uint32_t>(buf.size()));
  if (n <= 0) return out;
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
    const bool is_dir = (line.substr(t2 + 1) == "1");
    if (is_dir || name.size() <= 4u) continue;
    const std::string key = name.substr(0, name.size() - 4u);
    if (!container_exists_on_save(key)) continue;
    const std::string meta_path = "save:\\_meta\\" + name;
    uint8_t raw[kContentMetaDiskBytes];
    if (eh::eh_vfs_pread_path(meta_path, 0, raw, kContentMetaDiskBytes) !=
        static_cast<int32_t>(kContentMetaDiskBytes)) {
      continue;
    }
    XContentRecord rec{};
    if (!decode_meta_disk(raw, rec)) continue;
    if (filter_type != 0u && rec.content_type != filter_type) continue;
    out.push_back(rec);
  }
  return out;
}

uint32_t handle_xam_content_create(uint8_t* base, uint32_t lr, const std::string& root,
                                   uint32_t content_data_va, bool is_aggregate, uint32_t flags,
                                   uint32_t disp_va, uint32_t lic_va, uint32_t ov_va) {
  XContentRecord rec{};
  if (root.empty() || !read_guest_xcontent(base, content_data_va, is_aggregate, rec)) {
    if (disp_va) eh::g_st32(base, disp_va, 0u);
    return finish_async(base, ov_va, eh::kErrorInvalidParameter, 0u);
  }
  const std::string fname = extract_content_filename(rec);
  const std::string key = make_container_key(rec.content_type, fname);
  if (key.empty()) {
    if (disp_va) eh::g_st32(base, disp_va, 0u);
    return finish_async(base, ov_va, eh::kErrorInvalidParameter, 0u);
  }

  uint32_t result = eh::kErrorInvalidParameter;
  uint32_t disp = 0u;
  {
    std::lock_guard<std::mutex> lk(g_content_mu);
    const bool exists = container_exists_on_save(key);
    const uint32_t mode = flags & 0xFu;
    bool do_create = false;
    bool do_open = false;

    switch (mode) {
      case 1u:
        if (exists) {
          result = kErrorAlreadyExists;
        } else {
          do_create = true;
        }
        break;
      case 2u:
        close_content_root_locked(root);
        if (exists) {
          const uint32_t drc = delete_content_locked(key);
          if (drc != eh::kErrorSuccess) {
            result = drc;
            break;
          }
        }
        do_create = true;
        break;
      case 3u:
        if (!exists) {
          result = kErrorPathNotFound;
        } else {
          do_open = true;
        }
        break;
      case 4u:
        if (exists) do_open = true;
        else do_create = true;
        break;
      case 5u:
        if (!exists) {
          result = kErrorPathNotFound;
        } else {
          close_content_root_locked(root);
          const uint32_t drc = delete_content_locked(key);
          if (drc != eh::kErrorSuccess) {
            result = drc;
            break;
          }
          do_create = true;
        }
        break;
      default:
        result = eh::kErrorInvalidParameter;
        break;
    }

    const std::string dir_path = "save:\\c\\" + key;
    const std::string meta_path = "save:\\_meta\\" + key + ".bin";
    if (do_create) {
      uint64_t sz = 0;
      int32_t is_dir = 0;
      eh::eh_vfs_open_path("save:\\c", 3u | 0x100u, &sz, &is_dir);
      if (eh::eh_vfs_open_path(dir_path, 3u | 0x100u, &sz, &is_dir) >= 0 &&
          write_container_meta(key, rec)) {
        close_content_root_locked(root);
        const std::string rl = to_lower_ascii(root);
        eh::EhKernel::instance().set_symlink(rl + ":", dir_path);
        g_content_mounts[rl] = ActiveContentMount{rl, key, dir_path, meta_path};
        disp = 1u;
        result = eh::kErrorSuccess;
      } else {
        result = eh::kErrorFunctionFailed;
      }
    } else if (do_open) {
      uint64_t sz = 0;
      int32_t is_dir = 0;
      eh::eh_vfs_open_path("save:\\c", 3u | 0x100u, &sz, &is_dir);
      eh::eh_vfs_open_path(dir_path, 3u | 0x100u, &sz, &is_dir);
      close_content_root_locked(root);
      const std::string rl = to_lower_ascii(root);
      eh::EhKernel::instance().set_symlink(rl + ":", dir_path);
      g_content_mounts[rl] = ActiveContentMount{rl, key, dir_path, meta_path};
      disp = 2u;
      result = eh::kErrorSuccess;
    }
  }

  std::printf(
      "[eh-xam] XamContentCreate root='%s' type=0x%X file='%s' flags=0x%X -> rc=%u disp=%u ov=0x%08X lr=0x%08X\n",
      root.c_str(), rec.content_type, fname.c_str(), flags, result, disp, ov_va, lr);
  if (disp_va) eh::g_st32(base, disp_va, disp);
  if (lic_va && result == eh::kErrorSuccess) eh::g_st32(base, lic_va, 0xFFFFFFFFu);
  return finish_async(base, ov_va, result, disp);
}

constexpr uint64_t kOfflineXuid = 0xE000000045483031ull;
constexpr const char* kOfflineGamertag = "Player1";

inline uint32_t hresult_from_win32(uint32_t err) noexcept {
  return (err == 0u) ? 0u : (0x80070000u | (err & 0xFFFFu));
}

void complete_overlapped(uint8_t* base, uint32_t ov_va, uint32_t result, uint32_t ext_err,
                         uint32_t length) {
  if (!ov_va) return;
  eh::g_st32(base, ov_va + 0x00u, result);
  eh::g_st32(base, ov_va + 0x04u, length);
  eh::g_st32(base, ov_va + 0x18u, ext_err);
  const uint32_t ev_h = eh::g_ld32(base, ov_va + 0x0Cu);
  if (ev_h) {
    auto ev = eh::EhKernel::instance().get_object(ev_h);
    if (ev) eh::eh_signal_object(ev);
  }
}

inline uint32_t finish_async(uint8_t* base, uint32_t ov_va, uint32_t result, uint32_t length) {
  if (ov_va) {
    complete_overlapped(base, ov_va, result, hresult_from_win32(result), length);
    return eh::kErrorIoPending;
  }
  return result;
}

std::mutex g_notify_mu;
std::vector<std::weak_ptr<eh::EhObject>> g_notify_listeners;
bool g_notified_startup = false;

void broadcast_notification(uint32_t id, uint32_t param) {
  std::vector<std::shared_ptr<eh::EhObject>> live;
  {
    std::lock_guard<std::mutex> lk(g_notify_mu);
    for (auto it = g_notify_listeners.begin(); it != g_notify_listeners.end();) {
      if (auto sp = it->lock()) {
        live.push_back(std::move(sp));
        ++it;
      } else {
        it = g_notify_listeners.erase(it);
      }
    }
  }
  for (auto& listener : live) {
    std::lock_guard<std::mutex> lk(listener->mu);
    listener->notifications.emplace_back(id, param);
  }
}

void write_hdd_device_data(uint8_t* base, uint32_t dst_va) {
  std::memset(eh::guest_ptr(base, dst_va), 0, 0x50u);
  eh::g_st32(base, dst_va + 0x00u, 1u);
  eh::g_st32(base, dst_va + 0x04u, 1u);
  eh::g_st64(base, dst_va + 0x08u, 4ull * 1024 * 1024 * 1024);
  eh::g_st64(base, dst_va + 0x10u, 2ull * 1024 * 1024 * 1024);
  const char* name = "HDD";
  for (uint32_t i = 0; name[i] != '\0'; ++i) {
    eh::g_st16(base, dst_va + 0x18u + i * 2u, static_cast<uint16_t>(name[i]));
  }
}

bool lookup_default_profile_setting(uint32_t sid, uint8_t& out_type, uint32_t& out_u32,
                                    const char*& out_wstr) {
  out_wstr = nullptr;
  out_u32 = 0;
  switch (sid) {
    case 0x10040002u: out_type = 1; out_u32 = 0u; return true;
    case 0x10040003u: out_type = 1; out_u32 = 3u; return true;
    case 0x10040004u: out_type = 1; out_u32 = 0u; return true;
    case 0x10040005u: out_type = 1; out_u32 = 0u; return true;
    case 0x10040006u: out_type = 1; out_u32 = 0xFAu; return true;
    case 0x5004000Bu: out_type = 5; out_u32 = 0x00000000u; return true;
    case 0x1004000Cu: out_type = 1; out_u32 = 0u; return true;
    case 0x1004000Du: out_type = 1; out_u32 = 0u; return true;
    case 0x1004000Eu: out_type = 1; out_u32 = 0x64u; return true;
    case 0x402C0011u: out_type = 4; out_wstr = ""; return true;
    case 0x10040012u: out_type = 1; out_u32 = 1u; return true;
    case 0x10040013u: out_type = 1; out_u32 = 0u; return true;
    case 0x10040015u: out_type = 1; out_u32 = 0u; return true;
    case 0x10040018u: out_type = 1; out_u32 = 0u; return true;
    case 0x1004001Du: out_type = 1; out_u32 = 0xFFFF0000u; return true;
    case 0x1004001Eu: out_type = 1; out_u32 = 0xFF00FF00u; return true;
    case 0x10040022u: out_type = 1; out_u32 = 1u; return true;
    case 0x10040023u: out_type = 1; out_u32 = 0u; return true;
    case 0x10040024u: out_type = 1; out_u32 = 0u; return true;
    case 0x10040026u: out_type = 1; out_u32 = 0u; return true;
    case 0x10040027u: out_type = 1; out_u32 = 0u; return true;
    case 0x10040028u: out_type = 1; out_u32 = 0u; return true;
    case 0x10040029u: out_type = 1; out_u32 = 0u; return true;
    case 0x10040038u: out_type = 1; out_u32 = 0u; return true;
    case 0x10040039u: out_type = 1; out_u32 = 0u; return true;
    case 0x4064000Fu: out_type = 4; out_wstr = "gamercard_picture_key"; return true;
    default:
      out_type = 0;
      return false;
  }
}

}

EH_EXPORT(XamInputGetCapabilities) {
  const uint32_t user_idx = eh::arg_u32(ctx, base, 0);
  const uint32_t caps_va = eh::arg_u32(ctx, base, 2);
  if (user_idx != 0) {
    eh::ret_u32(ctx, eh::kErrorDeviceNotConnected);
    return;
  }
  if (caps_va) {
    std::memset(eh::guest_ptr(base, caps_va), 0, 20);
    eh::g_st8(base, caps_va + 0, 1u);
    eh::g_st8(base, caps_va + 1, 1u);
    eh::g_st16(base, caps_va + 2, 0u);
    eh::g_st16(base, caps_va + 4, 0xFFFFu);
    eh::g_st8(base, caps_va + 6, 0xFFu);
    eh::g_st8(base, caps_va + 7, 0xFFu);
  }
  eh::ret_u32(ctx, eh::kErrorSuccess);
}

EH_EXPORT(XamInputGetCapabilitiesEx) {
  const uint32_t user_idx = eh::arg_u32(ctx, base, 1);
  const uint32_t caps_va = eh::arg_u32(ctx, base, 3);
  if (user_idx != 0) {
    eh::ret_u32(ctx, eh::kErrorDeviceNotConnected);
    return;
  }
  if (caps_va) {
    std::memset(eh::guest_ptr(base, caps_va), 0, 24);
    eh::g_st8(base, caps_va + 0, 1u);
    eh::g_st8(base, caps_va + 1, 1u);
    eh::g_st16(base, caps_va + 4, 0xFFFFu);
  }
  eh::ret_u32(ctx, eh::kErrorSuccess);
}

EH_EXPORT(XamInputGetState) {
  auto& k = eh::EhKernel::instance();
  uint64_t pc = k.telemetry().input_polls.fetch_add(1, std::memory_order_relaxed) + 1;
  if (pc == 1) {
    std::printf("[eh-in] first XamInputGetState tid=0x%08X lr=0x%08X\n",
                eh::current_thread().thread_id, static_cast<uint32_t>(ctx.lr));
  }
  const uint32_t user_idx = eh::arg_u32(ctx, base, 0);
  const uint32_t state_va = eh::arg_u32(ctx, base, 2);
  if (user_idx != 0) {
    eh::ret_u32(ctx, eh::kErrorDeviceNotConnected);
    return;
  }
  k.telemetry().input_polls_port0.fetch_add(1, std::memory_order_relaxed);
  if (state_va) {
    auto& p = k.pad();
    eh::g_st32(base, state_va + 0, p.packet_number.load(std::memory_order_acquire));
    eh::g_st16(base, state_va + 4, p.buttons.load(std::memory_order_relaxed));
    eh::g_st8(base, state_va + 6, p.left_trigger.load(std::memory_order_relaxed));
    eh::g_st8(base, state_va + 7, p.right_trigger.load(std::memory_order_relaxed));
    eh::g_st16(base, state_va + 8, static_cast<uint16_t>(p.thumb_lx.load(std::memory_order_relaxed)));
    eh::g_st16(base, state_va + 10, static_cast<uint16_t>(p.thumb_ly.load(std::memory_order_relaxed)));
    eh::g_st16(base, state_va + 12, static_cast<uint16_t>(p.thumb_rx.load(std::memory_order_relaxed)));
    eh::g_st16(base, state_va + 14, static_cast<uint16_t>(p.thumb_ry.load(std::memory_order_relaxed)));
  }
  eh::ret_u32(ctx, eh::kErrorSuccess);
}

EH_EXPORT(XamInputRawState) { __imp__XamInputGetState(ctx, base); }
EH_EXPORT(XamInputSetState) {
  eh::ret_u32(ctx, (eh::arg_u32(ctx, base, 0) == 0) ? eh::kErrorSuccess : eh::kErrorDeviceNotConnected);
}

EH_EXPORT(XamUserGetSigninState) {
  const uint32_t user_idx = eh::arg_u32(ctx, base, 0);
  eh::ret_u32(ctx, (user_idx == 0) ? 1u : 0u);
}

EH_EXPORT(XamUserGetXUID) {
  const uint32_t user_idx = eh::arg_u32(ctx, base, 0);
  const uint32_t out_va = eh::arg_u32(ctx, base, 2);
  if (!out_va) {
    eh::ret_u32(ctx, 0x80070057u);
    return;
  }
  if (user_idx != 0) {
    eh::g_st64(base, out_va, 0ull);
    eh::ret_u32(ctx, 0x80070525u);
    return;
  }
  eh::g_st64(base, out_va, kOfflineXuid);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}

EH_EXPORT(XamUserGetSigninInfo) {
  const uint32_t user_idx = eh::arg_u32(ctx, base, 0);
  const uint32_t info_va = eh::arg_u32(ctx, base, 2);
  if (!info_va) {
    eh::ret_u32(ctx, 0x80070057u);
    return;
  }
  std::memset(eh::guest_ptr(base, info_va), 0, 40);
  if (user_idx != 0) {
    eh::ret_u32(ctx, 0x80070525u);
    return;
  }
  eh::g_st64(base, info_va + 0, kOfflineXuid);
  eh::g_st32(base, info_va + 12, 1u);
  std::strncpy(reinterpret_cast<char*>(eh::guest_ptr(base, info_va + 24)), kOfflineGamertag, 15);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}

EH_EXPORT(XamUserGetName) {
  const uint32_t user_idx = eh::arg_u32(ctx, base, 0);
  const uint32_t buf_va = eh::arg_u32(ctx, base, 1);
  const uint32_t len = eh::arg_u32(ctx, base, 2);
  if (user_idx >= 4u) {
    eh::ret_u32(ctx, 0x80070057u);
    return;
  }
  if (user_idx != 0) {
    eh::ret_u32(ctx, 0x80070525u);
    return;
  }
  if (buf_va && len) {
    uint32_t cap = std::min<uint32_t>(len, 16u);
    std::strncpy(reinterpret_cast<char*>(eh::guest_ptr(base, buf_va)), kOfflineGamertag, cap - 1u);
    eh::g_st8(base, buf_va + cap - 1u, 0);
  }
  eh::ret_u32(ctx, eh::kErrorSuccess);
}

EH_EXPORT(XamUserCheckPrivilege) {
  const uint32_t user_idx = eh::arg_u32(ctx, base, 0);
  const uint32_t out_va = eh::arg_u32(ctx, base, 2);
  if (user_idx != 0xFFu && user_idx >= 4u) {
    eh::ret_u32(ctx, eh::kErrorInvalidParameter);
    return;
  }
  if (user_idx != 0xFFu && user_idx != 0u) {
    eh::ret_u32(ctx, eh::kErrorNoSuchUser);
    return;
  }
  if (out_va) eh::g_st32(base, out_va, 0u);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}

struct StoredProfileSetting {
  uint8_t type = 0;
  uint64_t scalar = 0;
  std::vector<uint8_t> blob;
};
std::mutex g_profile_settings_mu;
std::unordered_map<uint32_t, StoredProfileSetting> g_profile_settings;

EH_EXPORT(XamUserReadProfileSettings) {
  const uint32_t user_idx = eh::arg_u32(ctx, base, 1);
  uint32_t xuid_count = eh::arg_u32(ctx, base, 2);
  const uint32_t xuids_va = eh::arg_u32(ctx, base, 3);
  const uint32_t setting_count = eh::arg_u32(ctx, base, 4);
  const uint32_t setting_ids_va = eh::arg_u32(ctx, base, 5);
  const uint32_t buf_sz_va = eh::arg_u32(ctx, base, 6);
  const uint32_t buf_va = eh::arg_u32(ctx, base, 7);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 8);

  if (setting_count < 1u || setting_count > 32u || !setting_ids_va || !buf_sz_va) {
    eh::ret_u32(ctx, eh::kErrorInvalidParameter);
    return;
  }
  const uint32_t buf_sz = eh::g_ld32(base, buf_sz_va);
  if (buf_sz != 0u && !buf_va) {
    eh::ret_u32(ctx, eh::kErrorInvalidParameter);
    return;
  }
  if (xuid_count > 1u) xuid_count = 1u;

  uint32_t needed_hdr = setting_count * 40u;
  uint32_t needed_data = 0u;
  for (uint32_t i = 0; i < setting_count; ++i) {
    const uint32_t sid = eh::g_ld32(base, setting_ids_va + i * 4u);
    const uint32_t stype = (sid >> 28) & 0xFu;
    const uint32_t ssize = (sid >> 16) & 0xFFFu;
    if (stype == 4u || stype == 6u) {
      needed_data += ssize;
    }
  }
  if (xuids_va && xuid_count > 0u) {
    needed_hdr *= xuid_count;
    needed_data *= xuid_count;
  }
  needed_hdr += 8u;
  const uint32_t needed_size = needed_hdr + needed_data;

  if (!buf_va || buf_sz < needed_size) {
    if (buf_sz == 0u) {
      eh::g_st32(base, buf_sz_va, needed_size);
    }
    eh::ret_u32(ctx, eh::kErrorInsufficientBuffer);
    return;
  }

  if (!xuids_va && user_idx != 0u) {
    eh::ret_u32(ctx, finish_async(base, ov_va, eh::kErrorNoSuchUser));
    return;
  }

  std::memset(eh::guest_ptr(base, buf_va), 0, needed_size);
  eh::g_st32(base, buf_va + 0u, setting_count);
  eh::g_st32(base, buf_va + 4u, buf_va + 8u);

  uint32_t data_cursor = buf_va + needed_hdr;
  const uint32_t data_end = buf_va + needed_size;

  std::lock_guard<std::mutex> plk(g_profile_settings_mu);
  for (uint32_t i = 0; i < setting_count; ++i) {
    const uint32_t sid = eh::g_ld32(base, setting_ids_va + i * 4u);
    const uint32_t entry_va = buf_va + 8u + i * 40u;

    auto stored_it = g_profile_settings.find(sid);
    if (stored_it != g_profile_settings.end()) {
      const auto& st = stored_it->second;
      eh::g_st32(base, entry_va + 0x00u, 2u);
      if (xuids_va) eh::g_st64(base, entry_va + 0x08u, kOfflineXuid);
      else eh::g_st32(base, entry_va + 0x08u, user_idx);
      eh::g_st32(base, entry_va + 0x10u, sid);
      eh::g_st8(base, entry_va + 0x18u, st.type);
      if (st.type == 1u || st.type == 5u) {
        eh::g_st32(base, entry_va + 0x20u, static_cast<uint32_t>(st.scalar));
      } else if (st.type == 2u || st.type == 3u || st.type == 7u) {
        eh::g_st64(base, entry_va + 0x20u, st.scalar);
      } else if ((st.type == 4u || st.type == 6u) && !st.blob.empty()) {
        const uint32_t blen = static_cast<uint32_t>(
            std::min<size_t>(st.blob.size(), static_cast<size_t>(data_end - data_cursor)));
        if (blen > 0u) {
          eh::g_st32(base, entry_va + 0x20u, blen);
          eh::g_st32(base, entry_va + 0x24u, data_cursor);
          std::memcpy(eh::guest_ptr(base, data_cursor), st.blob.data(), blen);
          data_cursor += blen;
        }
      }
      continue;
    }

    uint8_t stype = 0;
    uint32_t val_u32 = 0;
    const char* val_wstr = nullptr;
    const bool is_set = lookup_default_profile_setting(sid, stype, val_u32, val_wstr);

    eh::g_st32(base, entry_va + 0x00u, is_set ? 1u : 0u);
    if (xuids_va) {
      eh::g_st64(base, entry_va + 0x08u, kOfflineXuid);
    } else {
      eh::g_st32(base, entry_va + 0x08u, user_idx);
    }
    eh::g_st32(base, entry_va + 0x10u, sid);

    if (is_set) {
      eh::g_st8(base, entry_va + 0x18u, stype);
      if (stype == 1u || stype == 5u) {
        eh::g_st32(base, entry_va + 0x20u, val_u32);
      } else if (stype == 4u && val_wstr) {
        const uint32_t slen = static_cast<uint32_t>(std::strlen(val_wstr));
        const uint32_t byte_len = (slen + 1u) * 2u;
        if (slen > 0u && data_cursor + byte_len <= data_end) {
          eh::g_st32(base, entry_va + 0x20u, byte_len);
          eh::g_st32(base, entry_va + 0x24u, data_cursor);
          for (uint32_t c = 0; c <= slen; ++c) {
            eh::g_st16(base, data_cursor + c * 2u, static_cast<uint16_t>(val_wstr[c]));
          }
          data_cursor += byte_len;
        }
      }
    }
  }

  eh::ret_u32(ctx, finish_async(base, ov_va, eh::kErrorSuccess));
}

EH_EXPORT(XamUserWriteProfileSettings) {
  const uint32_t user_idx = eh::arg_u32(ctx, base, 1);
  const uint32_t setting_count = eh::arg_u32(ctx, base, 2);
  const uint32_t settings_va = eh::arg_u32(ctx, base, 3);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 4);
  if (!setting_count || !settings_va) {
    eh::ret_u32(ctx, eh::kErrorInvalidParameter);
    return;
  }
  if (user_idx != 0u) {
    eh::ret_u32(ctx, finish_async(base, ov_va, eh::kErrorNoSuchUser));
    return;
  }
  std::lock_guard<std::mutex> plk(g_profile_settings_mu);
  for (uint32_t i = 0; i < setting_count && i < 64u; ++i) {
    const uint32_t entry_va = settings_va + i * 40u;
    const uint32_t sid = eh::g_ld32(base, entry_va + 0x10u);
    const uint8_t stype = eh::g_ld8(base, entry_va + 0x18u);
    if (stype == 0u || stype == 0xFFu) continue;
    StoredProfileSetting st{};
    st.type = stype;
    if (stype == 1u || stype == 5u) {
      st.scalar = eh::g_ld32(base, entry_va + 0x20u);
    } else if (stype == 2u || stype == 3u || stype == 7u) {
      st.scalar = eh::g_ld64(base, entry_va + 0x20u);
    } else if (stype == 4u || stype == 6u) {
      const uint32_t blen = std::min<uint32_t>(eh::g_ld32(base, entry_va + 0x20u), 65536u);
      const uint32_t bptr = eh::g_ld32(base, entry_va + 0x24u);
      if (blen > 0u && bptr != 0u) {
        st.blob.resize(blen);
        std::memcpy(st.blob.data(), eh::guest_ptr(base, bptr), blen);
      }
    }
    g_profile_settings[sid] = std::move(st);
  }
  eh::ret_u32(ctx, finish_async(base, ov_va, eh::kErrorSuccess));
}

EH_EXPORT(XamWriteGamerTile) {
  const uint32_t ov_va = eh::arg_u32(ctx, base, 5);
  eh::ret_u32(ctx, finish_async(base, ov_va, eh::kErrorSuccess));
}

EH_EXPORT(XamUserCreateStatsEnumerator) {
  eh::ret_u32(ctx, eh::kErrorNotFound);
}

EH_EXPORT(XamUserGetDeviceContext) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamUserGetAgeGroup) { eh::ret_u32(ctx, 2u); }
EH_EXPORT(XamUserGetIndexFromXUID) {
  const uint32_t out_va = eh::arg_u32(ctx, base, 2);
  if (out_va) eh::g_st32(base, out_va, 0u);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}
EH_EXPORT(XamUserGetMembershipTierFromXUID) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(XamUserGetOnlineCountryFromXUID) { eh::ret_u32(ctx, 103u); }
EH_EXPORT(XamUserAreUsersFriends) {
  const uint32_t user_idx = eh::arg_u32(ctx, base, 0);
  const uint32_t out_va = eh::arg_u32(ctx, base, 3);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 4);
  const uint32_t res = (user_idx == 0u) ? eh::kErrorSuccess : eh::kErrorNoSuchUser;
  if (out_va) {
    eh::g_st32(base, out_va, 0u);
    eh::ret_u32(ctx, res);
    return;
  }
  if (ov_va) {
    complete_overlapped(base, ov_va,
                        (res == eh::kErrorSuccess) ? eh::kErrorSuccess : eh::kErrorFunctionFailed,
                        hresult_from_win32(res), 0u);
    eh::ret_u32(ctx, eh::kErrorIoPending);
    return;
  }
  eh::ret_u32(ctx, res);
}
EH_EXPORT(XamUserCreateAchievementEnumerator) {
  const uint32_t flags = eh::arg_u32(ctx, base, 3);
  const uint32_t count = eh::arg_u32(ctx, base, 5);
  const uint32_t buf_sz_va = eh::arg_u32(ctx, base, 6);
  const uint32_t handle_va = eh::arg_u32(ctx, base, 7);
  if (!count || !buf_sz_va || !handle_va) {
    eh::ret_u32(ctx, eh::kErrorInvalidParameter);
    return;
  }
  const uint32_t entry_sz = 36u + ((flags & 7u) ? 464u : 0u);
  eh::g_st32(base, buf_sz_va, entry_sz * count);
  auto obj = std::make_shared<eh::EhObject>();
  obj->type = eh::EhObjType::Enumerator;
  obj->enum_kind = 0;
  obj->enum_item_size = entry_sz;
  const uint32_t h = eh::EhKernel::instance().add_object(obj);
  eh::g_st32(base, handle_va, h);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}
EH_EXPORT(XamUserNuiEnableBiometric) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamUserNuiGetEnrollmentIndex) { eh::ret_u32(ctx, eh::kErrorNotFound); }
EH_EXPORT(XamUserNuiGetUserIndex) { eh::ret_u32(ctx, eh::kErrorNotFound); }

EH_EXPORT(XamNotifyCreateListener) {
  auto obj = std::make_shared<eh::EhObject>();
  obj->type = eh::EhObjType::NotifyListener;
  obj->notify_areas = eh::arg_u64(ctx, base, 0);
  {
    std::lock_guard<std::mutex> lk(g_notify_mu);
    g_notify_listeners.push_back(obj);
    if (!g_notified_startup && (obj->notify_areas & 0x1ull)) {
      g_notified_startup = true;
      obj->notifications.emplace_back(0x00000009u, 1u);
      obj->notifications.emplace_back(0x00000009u, 0u);
      obj->notifications.emplace_back(0x0000000Au, 1u);
      obj->notifications.emplace_back(0x00000012u, 0u);
      obj->notifications.emplace_back(0x00000013u, 0u);
    }
  }
  const uint32_t h = eh::EhKernel::instance().add_object(obj);
  eh::ret_u32(ctx, h);
}

EH_EXPORT(XNotifyGetNext) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t match_id = eh::arg_u32(ctx, base, 1);
  const uint32_t id_out = eh::arg_u32(ctx, base, 2);
  const uint32_t param_out = eh::arg_u32(ctx, base, 3);
  if (param_out) eh::g_st32(base, param_out, 0u);
  if (!id_out) {
    eh::ret_u32(ctx, 0u);
    return;
  }
  eh::g_st32(base, id_out, 0u);
  auto obj = eh::EhKernel::instance().get_object(h);
  if (!obj) {
    eh::ret_u32(ctx, 0u);
    return;
  }
  std::lock_guard<std::mutex> lk(obj->mu);
  if (obj->notifications.empty()) {
    eh::ret_u32(ctx, 0u);
    return;
  }
  size_t idx = obj->notifications.size();
  if (match_id == 0u) {
    idx = 0;
  } else {
    for (size_t i = 0; i < obj->notifications.size(); ++i) {
      if (obj->notifications[i].first == match_id) {
        idx = i;
        break;
      }
    }
  }
  if (idx >= obj->notifications.size()) {
    eh::ret_u32(ctx, 0u);
    return;
  }
  auto n = obj->notifications[idx];
  obj->notifications.erase(obj->notifications.begin() + static_cast<ptrdiff_t>(idx));
  static std::atomic<uint32_t> s_nlog{0};
  if (s_nlog.fetch_add(1) < 20) {
    std::printf("[eh-xam] XNotifyGetNext h=0x%08X id=0x%08X param=0x%X tid=0x%08X lr=0x%08X\n",
                h, n.first, n.second, eh::current_thread().thread_id, static_cast<uint32_t>(ctx.lr));
  }
  eh::g_st32(base, id_out, n.first);
  if (param_out) eh::g_st32(base, param_out, n.second);
  eh::ret_u32(ctx, 1u);
}

EH_EXPORT(XamCreateEnumeratorHandle) {
  eh::ret_u32(ctx, eh::kErrorInvalidParameter);
}

EH_EXPORT(XamEnumerate) {
  const uint32_t h = eh::arg_u32(ctx, base, 0);
  const uint32_t buf_va = eh::arg_u32(ctx, base, 2);
  const uint32_t buf_len = eh::arg_u32(ctx, base, 3);
  const uint32_t items_out = eh::arg_u32(ctx, base, 4);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 5);

  auto obj = eh::EhKernel::instance().get_object(h);
  if (!obj || obj->type != eh::EhObjType::Enumerator) {
    eh::ret_u32(ctx, eh::kErrorInvalidHandle);
    return;
  }

  uint32_t result = eh::kErrorNoMoreFiles;
  uint32_t count = 0u;
  if (obj->enum_kind == 1u && obj->enum_index == 0u && buf_va && buf_len >= 0x50u) {
    write_hdd_device_data(base, buf_va);
    obj->enum_index = 1u;
    count = 1u;
    result = eh::kErrorSuccess;
  } else if (obj->enum_kind == 2u && buf_va && buf_len >= kXContentDataSize) {
    std::lock_guard<std::mutex> lk(g_content_mu);
    auto it = g_content_enums.find(h);
    if (it != g_content_enums.end()) {
      const auto& st = it->second;
      const uint32_t cap_items = std::min<uint32_t>(std::max<uint32_t>(1u, st.items_per_enum),
                                                    buf_len / kXContentDataSize);
      while (count < cap_items && obj->enum_index < st.items.size()) {
        write_guest_xcontent(base, buf_va + count * kXContentDataSize, st.items[obj->enum_index]);
        ++obj->enum_index;
        ++count;
      }
      if (count > 0u) {
        result = eh::kErrorSuccess;
      } else {
        g_content_enums.erase(it);
      }
    }
  }

  if (ov_va) {
    complete_overlapped(base, ov_va, result, hresult_from_win32(result), count);
    eh::ret_u32(ctx, eh::kErrorIoPending);
    return;
  }
  if (items_out) eh::g_st32(base, items_out, count);
  eh::ret_u32(ctx, result);
}

EH_EXPORT(XamGetPrivateEnumStructureFromHandle) { eh::ret_u32(ctx, eh::kStatusInvalidHandle); }

EH_EXPORT(XamGetOverlappedResult) {
  const uint32_t ov_va = eh::arg_u32(ctx, base, 0);
  const uint32_t len_out = eh::arg_u32(ctx, base, 1);
  if (!ov_va) {
    eh::ret_u32(ctx, eh::kErrorInvalidParameter);
    return;
  }
  uint32_t result = eh::g_ld32(base, ov_va + 0x00u);
  if (result == eh::kErrorIoPending) {
    const uint32_t ev_h = eh::g_ld32(base, ov_va + 0x0Cu);
    if (!ev_h) {
      result = eh::kErrorIoIncomplete;
    } else {
      auto ev = eh::EhKernel::instance().get_object(ev_h);
      if (ev) {
        eh::eh_wait_single_object(ev, nullptr);
        result = eh::g_ld32(base, ov_va + 0x00u);
      } else {
        result = eh::kErrorIoIncomplete;
      }
    }
  }
  if (result == eh::kErrorSuccess && len_out) {
    eh::g_st32(base, len_out, eh::g_ld32(base, ov_va + 0x04u));
  }
  eh::ret_u32(ctx, result);
}

EH_EXPORT(XamGetCurrentTitleId) { eh::ret_u32(ctx, eh::EhKernel::instance().xex().title_id); }
EH_EXPORT(XamGetSystemVersion) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(XamIsUIActive) { eh::ret_u32(ctx, 0u); }

EH_EXPORT(XamGetExecutionId) {
  const uint32_t out_ptr_va = eh::arg_u32(ctx, base, 0);
  static uint32_t s_exec_va = 0;
  if (!s_exec_va) {
    auto& k = eh::EhKernel::instance();
    s_exec_va = k.mem().alloc_kernel_scratch(32);
    eh::g_st32(base, s_exec_va + 0, k.xex().media_id);
    eh::g_st32(base, s_exec_va + 4, k.xex().version);
    eh::g_st32(base, s_exec_va + 8, k.xex().version);
    eh::g_st32(base, s_exec_va + 12, k.xex().title_id);
    eh::g_st8(base, s_exec_va + 18, 1u);
    eh::g_st8(base, s_exec_va + 19, 1u);
  }
  if (out_ptr_va) eh::g_st32(base, out_ptr_va, s_exec_va);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}

EH_EXPORT(XamContentGetLicenseMask) {
  const uint32_t out_va = eh::arg_u32(ctx, base, 0);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 1);
  if (out_va) eh::g_st32(base, out_va, 0xFFFFFFFFu);
  eh::ret_u32(ctx, finish_async(base, ov_va, eh::kErrorSuccess));
}

EH_EXPORT(XamContentGetDeviceState) {
  const uint32_t dev_id = eh::arg_u32(ctx, base, 0);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 1);
  if (dev_id != 1u && dev_id != 2u) {
    if (ov_va) {
      complete_overlapped(base, ov_va, eh::kErrorFunctionFailed, eh::kErrorDeviceNotConnected, 0u);
      eh::ret_u32(ctx, eh::kErrorIoPending);
      return;
    }
    eh::ret_u32(ctx, eh::kErrorDeviceNotConnected);
    return;
  }
  eh::ret_u32(ctx, finish_async(base, ov_va, eh::kErrorSuccess));
}

EH_EXPORT(XamContentGetDeviceData) {
  const uint32_t dev_id = eh::arg_u32(ctx, base, 0);
  const uint32_t data_va = eh::arg_u32(ctx, base, 1);
  if (dev_id != 1u && dev_id != 2u) {
    eh::ret_u32(ctx, eh::kErrorDeviceNotConnected);
    return;
  }
  if (data_va) {
    write_hdd_device_data(base, data_va);
  }
  eh::ret_u32(ctx, eh::kErrorSuccess);
}

EH_EXPORT(XamContentCreateEnumerator) {
  const uint32_t dev_id = eh::arg_u32(ctx, base, 1);
  const uint32_t content_type = eh::arg_u32(ctx, base, 2);
  const uint32_t items_per_enum = std::max<uint32_t>(1u, eh::arg_u32(ctx, base, 4));
  const uint32_t buf_sz_va = eh::arg_u32(ctx, base, 5);
  const uint32_t handle_va = eh::arg_u32(ctx, base, 6);
  if (!handle_va || (dev_id != 0u && dev_id != 1u && dev_id != 2u)) {
    if (buf_sz_va) eh::g_st32(base, buf_sz_va, 0u);
    eh::ret_u32(ctx, 0x80070057u);
    return;
  }
  if (buf_sz_va) eh::g_st32(base, buf_sz_va, kXContentDataSize * items_per_enum);

  std::vector<XContentRecord> items;
  if (dev_id == 0u || dev_id == 1u) {
    items = list_save_containers(content_type);
  }
  auto obj = std::make_shared<eh::EhObject>();
  obj->type = eh::EhObjType::Enumerator;
  obj->enum_kind = 2u;
  obj->enum_index = 0u;
  obj->enum_item_size = kXContentDataSize;
  const uint32_t h = eh::EhKernel::instance().add_object(obj);
  const size_t n_items = items.size();
  {
    std::lock_guard<std::mutex> lk(g_content_mu);
    for (auto it = g_content_enums.begin(); it != g_content_enums.end();) {
      if (!eh::EhKernel::instance().get_object(it->first)) it = g_content_enums.erase(it);
      else ++it;
    }
    g_content_enums[h] = ContentEnumState{items_per_enum, std::move(items)};
  }
  std::printf("[eh-xam] XamContentCreateEnumerator dev=%u type=0x%X items=%zu h=0x%08X\n",
              dev_id, content_type, n_items, h);
  eh::g_st32(base, handle_va, h);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}

namespace eh {
void xam_content_reset_state() {
  std::lock_guard<std::mutex> lk(g_content_mu);
  for (const auto& kv : g_content_mounts) {
    EhKernel::instance().set_symlink(kv.first + ":", "");
  }
  g_content_mounts.clear();
  g_content_enums.clear();
}
}

EH_EXPORT(XamContentCreate) {
  const uint32_t root_va = eh::arg_u32(ctx, base, 1);
  const uint32_t data_va = eh::arg_u32(ctx, base, 2);
  const uint32_t flags = eh::arg_u32(ctx, base, 3);
  const uint32_t disp_va = eh::arg_u32(ctx, base, 4);
  const uint32_t lic_va = eh::arg_u32(ctx, base, 5);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 6);
  std::string root = eh::g_read_cstr(base, root_va);
  eh::ret_u32(ctx, handle_xam_content_create(base, static_cast<uint32_t>(ctx.lr), root, data_va,
                                             false, flags, disp_va, lic_va, ov_va));
}

EH_EXPORT(XamContentCreateEx) {
  const uint32_t root_va = eh::arg_u32(ctx, base, 1);
  const uint32_t data_va = eh::arg_u32(ctx, base, 2);
  const uint32_t flags = eh::arg_u32(ctx, base, 3);
  const uint32_t disp_va = eh::arg_u32(ctx, base, 4);
  const uint32_t lic_va = eh::arg_u32(ctx, base, 5);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 8);
  std::string root = eh::g_read_cstr(base, root_va);
  eh::ret_u32(ctx, handle_xam_content_create(base, static_cast<uint32_t>(ctx.lr), root, data_va,
                                             false, flags, disp_va, lic_va, ov_va));
}

EH_EXPORT(XamContentCreateInternal) {
  const uint32_t root_va = eh::arg_u32(ctx, base, 0);
  const uint32_t data_va = eh::arg_u32(ctx, base, 1);
  const uint32_t flags = eh::arg_u32(ctx, base, 2);
  const uint32_t disp_va = eh::arg_u32(ctx, base, 3);
  const uint32_t lic_va = eh::arg_u32(ctx, base, 4);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 7);
  std::string root = eh::g_read_cstr(base, root_va);
  eh::ret_u32(ctx, handle_xam_content_create(base, static_cast<uint32_t>(ctx.lr), root, data_va,
                                             true, flags, disp_va, lic_va, ov_va));
}

EH_EXPORT(XamContentClose) {
  const uint32_t root_va = eh::arg_u32(ctx, base, 0);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 1);
  const std::string root = eh::g_read_cstr(base, root_va);
  bool ok = true;
  {
    std::lock_guard<std::mutex> lk(g_content_mu);
    ok = close_content_root_locked(root);
  }
  eh::ret_u32(ctx, finish_async(base, ov_va, ok ? eh::kErrorSuccess : kErrorWriteFault));
}

EH_EXPORT(XamContentDelete) {
  const uint32_t data_va = eh::arg_u32(ctx, base, 1);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 2);
  XContentRecord rec{};
  uint32_t rc = eh::kErrorInvalidParameter;
  if (read_guest_xcontent(base, data_va, false, rec)) {
    const std::string key = make_container_key(rec.content_type, extract_content_filename(rec));
    std::lock_guard<std::mutex> lk(g_content_mu);
    rc = delete_content_locked(key);
  }
  eh::ret_u32(ctx, finish_async(base, ov_va, rc));
}

EH_EXPORT(XamContentDeleteInternal) {
  const uint32_t data_va = eh::arg_u32(ctx, base, 0);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 1);
  XContentRecord rec{};
  uint32_t rc = eh::kErrorInvalidParameter;
  if (read_guest_xcontent(base, data_va, true, rec)) {
    const std::string key = make_container_key(rec.content_type, extract_content_filename(rec));
    std::lock_guard<std::mutex> lk(g_content_mu);
    rc = delete_content_locked(key);
  }
  eh::ret_u32(ctx, finish_async(base, ov_va, rc));
}

EH_EXPORT(XamContentFlush) {
  const uint32_t root_va = eh::arg_u32(ctx, base, 0);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 1);
  const std::string root = to_lower_ascii(eh::g_read_cstr(base, root_va));
  std::string dir_path;
  std::string meta_path;
  {
    std::lock_guard<std::mutex> lk(g_content_mu);
    auto it = g_content_mounts.find(root);
    if (it != g_content_mounts.end()) {
      dir_path = it->second.dir_path;
      meta_path = it->second.meta_path;
    }
  }
  bool flush_ok = true;
  if (!dir_path.empty()) flush_ok = eh::eh_vfs_flush_path(dir_path) && flush_ok;
  if (!meta_path.empty()) flush_ok = eh::eh_vfs_flush_path(meta_path) && flush_ok;
  if (dir_path.empty()) flush_ok = eh::eh_vfs_flush_path("save:") && flush_ok;
  eh::ret_u32(ctx, finish_async(base, ov_va, flush_ok ? eh::kErrorSuccess : kErrorWriteFault));
}

EH_EXPORT(XamContentGetCreator) {
  const uint32_t data_va = eh::arg_u32(ctx, base, 1);
  const uint32_t is_user_out = eh::arg_u32(ctx, base, 2);
  const uint32_t xuid_out = eh::arg_u32(ctx, base, 3);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 4);
  XContentRecord rec{};
  uint32_t rc = eh::kErrorSuccess;
  if (data_va && read_guest_xcontent(base, data_va, false, rec)) {
    const std::string key = make_container_key(rec.content_type, extract_content_filename(rec));
    if (!container_exists_on_save(key)) {
      rc = kErrorPathNotFound;
    } else if (rec.content_type == 1u) {
      if (is_user_out) eh::g_st32(base, is_user_out, 1u);
      if (xuid_out) eh::g_st64(base, xuid_out, kOfflineXuid);
    } else {
      if (is_user_out) eh::g_st32(base, is_user_out, 0u);
      if (xuid_out) eh::g_st64(base, xuid_out, 0ull);
    }
  } else {
    if (is_user_out) eh::g_st32(base, is_user_out, 1u);
    if (xuid_out) eh::g_st64(base, xuid_out, kOfflineXuid);
  }
  eh::ret_u32(ctx, finish_async(base, ov_va, rc));
}
EH_EXPORT(XamContentOpenFile) { eh::ret_u32(ctx, eh::kErrorFileNotFound); }
EH_EXPORT(XamContentResolve) { eh::ret_u32(ctx, eh::kErrorNotFound); }

EH_EXPORT(XamCacheOpenFile) { eh::ret_u32(ctx, eh::kErrorFileNotFound); }
EH_EXPORT(XamCacheCloseFile) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamCacheReset) { eh::ret_u32(ctx, eh::kErrorSuccess); }

EH_EXPORT(XamProfileCreateEnumerator) {
  auto obj = std::make_shared<eh::EhObject>();
  obj->type = eh::EhObjType::Enumerator;
  const uint32_t h = eh::EhKernel::instance().add_object(obj);
  const uint32_t out_va = eh::arg_u32(ctx, base, 1);
  if (out_va) eh::g_st32(base, out_va, h);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}
EH_EXPORT(XamProfileEnumerate) { eh::ret_u32(ctx, eh::kErrorNoMoreFiles); }

EH_EXPORT(XamLoaderGetLaunchDataSize) {
  const uint32_t out_va = eh::arg_u32(ctx, base, 0);
  if (out_va) eh::g_st32(base, out_va, 0u);
  eh::ret_u32(ctx, eh::kErrorNotFound);
}
EH_EXPORT(XamLoaderGetLaunchData) { eh::ret_u32(ctx, eh::kErrorNotFound); }
EH_EXPORT(XamLoaderSetLaunchData) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamLoaderLaunchTitle) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamLoaderTerminateTitle) {
  eh::EhKernel::instance().shutdown();
  eh::ret_u32(ctx, 0);
}

EH_EXPORT(XamTaskSchedule) {
  const uint32_t handle_va = eh::arg_u32(ctx, base, 3);
  if (handle_va) eh::g_st32(base, handle_va, 12345u);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}
EH_EXPORT(XamTaskCloseHandle) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamTaskShouldExit) { eh::ret_u32(ctx, eh::EhKernel::instance().is_shutting_down() ? 1u : 0u); }
EH_EXPORT(XamEnableInactivityProcessing) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamResetInactivity) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamGetActiveDashAppInfo) { eh::ret_u32(ctx, eh::kErrorNotFound); }
EH_EXPORT(XamSessionCreateHandle) {
  const uint32_t handle_va = eh::arg_u32(ctx, base, 0);
  if (handle_va) eh::g_st32(base, handle_va, 0xCAFEDEADu);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}
EH_EXPORT(XamSessionRefObjByHandle) {
  const uint32_t out_va = eh::arg_u32(ctx, base, 1);
  if (out_va) eh::g_st32(base, out_va, 0xDEADF00Du);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}
EH_EXPORT(XamReadBiometricData) { eh::ret_u32(ctx, eh::kErrorNotFound); }
EH_EXPORT(XamWriteBiometricData) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamReadTileToTexture) {
  const uint32_t ov_va = eh::arg_u32(ctx, base, 7);
  eh::ret_u32(ctx, finish_async(base, ov_va, eh::kErrorNotFound));
}
EH_EXPORT(XamParseGamerTileKey) {
  const uint32_t out1 = eh::arg_u32(ctx, base, 1);
  const uint32_t out2 = eh::arg_u32(ctx, base, 2);
  const uint32_t out3 = eh::arg_u32(ctx, base, 3);
  if (out1) eh::g_st32(base, out1, 0xC0DE0001u);
  if (out2) eh::g_st32(base, out2, 0xC0DE0002u);
  if (out3) eh::g_st32(base, out3, 0xC0DE0003u);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}
EH_EXPORT(XamXStudioRequest) { eh::ret_u32(ctx, 0x80070057u); }
EH_EXPORT(XamXlfsInitializeUploadQueue) { eh::ret_u32(ctx, eh::kErrorFunctionFailed); }
EH_EXPORT(XamXlfsMountUploadQueueInstance) { eh::ret_u32(ctx, eh::kErrorFunctionFailed); }
EH_EXPORT(XamXlfsUninitializeUploadQueue) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamXlfsUnmountUploadQueueInstance) { eh::ret_u32(ctx, eh::kErrorSuccess); }

namespace {
constexpr uint32_t kXmsgSlots = 24u;
std::atomic<uint32_t> g_xmsg_ids[kXmsgSlots]{};
std::atomic<uint64_t> g_xmsg_counts[kXmsgSlots]{};
std::atomic<uint64_t> g_xmsg_other{0};
std::atomic<uint64_t> g_xmp_stale_nonzero{0};
void note_xmsg(uint32_t msg) noexcept {
  for (uint32_t i = 0; i < kXmsgSlots; ++i) {
    uint32_t cur = g_xmsg_ids[i].load(std::memory_order_acquire);
    if (cur == 0u) {
      uint32_t expected = 0u;
      if (g_xmsg_ids[i].compare_exchange_strong(expected, msg, std::memory_order_acq_rel)) cur = msg;
      else cur = expected;
    }
    if (cur == msg) {
      g_xmsg_counts[i].fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }
  g_xmsg_other.fetch_add(1, std::memory_order_relaxed);
}
constexpr uint32_t kXmpMsgSetPlaybackController = 0x0007001Au;
constexpr uint32_t kXmpMsgGetPlaybackController = 0x0007001Bu;
}

namespace eh {
std::string xmsg_counts_json() {
  std::string out;
  char buf[48];
  for (uint32_t i = 0; i < kXmsgSlots; ++i) {
    const uint32_t id = g_xmsg_ids[i].load(std::memory_order_acquire);
    if (id == 0u) break;
    std::snprintf(buf, sizeof(buf), "%s\"0x%08X\":%llu", out.empty() ? "" : ",", id,
                  static_cast<unsigned long long>(g_xmsg_counts[i].load(std::memory_order_relaxed)));
    out += buf;
  }
  std::snprintf(buf, sizeof(buf), "%s\"other\":%llu", out.empty() ? "" : ",",
                static_cast<unsigned long long>(g_xmsg_other.load(std::memory_order_relaxed)));
  out += buf;
  std::snprintf(buf, sizeof(buf), ",\"xmpStaleNonZero\":%llu",
                static_cast<unsigned long long>(g_xmp_stale_nonzero.load(std::memory_order_relaxed)));
  out += buf;
  return out;
}
}

EH_EXPORT(XMsgInProcessCall) {
  const uint32_t app = eh::arg_u32(ctx, base, 0);
  const uint32_t msg = eh::arg_u32(ctx, base, 1);
  const uint32_t buf_va = eh::arg_u32(ctx, base, 2);
  const uint32_t buf_len = eh::arg_u32(ctx, base, 3);
  note_xmsg(msg);
  if (msg == kXmpMsgGetPlaybackController && buf_va != 0u && (buf_len == 0u || buf_len >= 12u)) {
    const uint32_t controller_out = eh::g_ld32(base, buf_va + 4u);
    const uint32_t locked_out = eh::g_ld32(base, buf_va + 8u);
    if (controller_out) {
      if (eh::g_ld32(base, controller_out) != 0u) g_xmp_stale_nonzero.fetch_add(1, std::memory_order_relaxed);
      eh::g_st32(base, controller_out, 0u);
    }
    if (locked_out) eh::g_st32(base, locked_out, 0u);
    eh::ret_u32(ctx, eh::kErrorSuccess);
    return;
  }
  if (msg == kXmpMsgSetPlaybackController) {
    eh::ret_u32(ctx, eh::kErrorSuccess);
    return;
  }
  if (app == 0xFCu) {
    if (msg == 0x00058004u) {
      if (buf_va != 0u && (buf_len == 0u || buf_len >= 4u)) {
        eh::g_st32(base, buf_va, 1u);
      }
      eh::ret_u32(ctx, eh::kErrorSuccess);
      return;
    }
    if (msg == 0x00058046u || msg == 0x00058037u) {
      eh::ret_u32(ctx, eh::kErrorSuccess);
      return;
    }
    eh::ret_u32(ctx, 0x80004005u);
    return;
  }
  eh::ret_u32(ctx, eh::kErrorSuccess);
}
EH_EXPORT(XMsgSystemProcessCall) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XMsgStartIORequest) {
  const uint32_t ov_va = eh::arg_u32(ctx, base, 2);
  eh::ret_u32(ctx, finish_async(base, ov_va, eh::kErrorSuccess));
}
EH_EXPORT(XMsgStartIORequestEx) {
  const uint32_t ov_va = eh::arg_u32(ctx, base, 2);
  eh::ret_u32(ctx, finish_async(base, ov_va, eh::kErrorSuccess));
}
EH_EXPORT(XMsgCompleteIORequest) {
  const uint32_t ov_va = eh::arg_u32(ctx, base, 0);
  const uint32_t res = eh::arg_u32(ctx, base, 1);
  const uint32_t ext_err = eh::arg_u32(ctx, base, 2);
  const uint32_t len = eh::arg_u32(ctx, base, 3);
  complete_overlapped(base, ov_va, res, ext_err, len);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}
EH_EXPORT(XMsgCancelIORequest) { eh::ret_u32(ctx, eh::kErrorSuccess); }

EH_EXPORT(XCustomGetCurrentGamercard) { eh::ret_u32(ctx, eh::kErrorNotFound); }
EH_EXPORT(XCustomGetLastActionPressEx) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(XCustomRegisterDynamicActions) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(XCustomSetDynamicActions) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(XCustomUnregisterDynamicActions) { eh::ret_u32(ctx, 0u); }

EH_EXPORT(XamShowDeviceSelectorUI) {
  const uint32_t dev_id_out = eh::arg_u32(ctx, base, 4);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 5);
  std::printf("[eh-xam] XamShowDeviceSelectorUI dev_out=0x%08X ov=0x%08X lr=0x%08X\n",
              dev_id_out, ov_va, static_cast<uint32_t>(ctx.lr));
  broadcast_notification(0x00000009u, 1u);
  if (dev_id_out) eh::g_st32(base, dev_id_out, 1u);
  const uint32_t ret = finish_async(base, ov_va, eh::kErrorSuccess);
  broadcast_notification(0x00000009u, 0u);
  eh::ret_u32(ctx, ret);
}
EH_EXPORT(XamShowMessageBoxUI) {
  const uint32_t focus_btn = eh::arg_u32(ctx, base, 5);
  const uint32_t res_va = eh::arg_u32(ctx, base, 7);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 8);
  std::printf("[eh-xam] XamShowMessageBoxUI focus=%u res=0x%08X ov=0x%08X lr=0x%08X\n",
              focus_btn, res_va, ov_va, static_cast<uint32_t>(ctx.lr));
  broadcast_notification(0x00000009u, 1u);
  if (res_va) eh::g_st32(base, res_va, focus_btn);
  const uint32_t ret = finish_async(base, ov_va, eh::kErrorSuccess);
  broadcast_notification(0x00000009u, 0u);
  eh::ret_u32(ctx, ret);
}
EH_EXPORT(XamShowMessageBoxUIEx) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowSigninUI) {
  broadcast_notification(0x0000000Au, 1u);
  broadcast_notification(0x00000009u, 0u);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}
EH_EXPORT(XamShowKeyboardUI) {
  const uint32_t def_va = eh::arg_u32(ctx, base, 2);
  const uint32_t buf_va = eh::arg_u32(ctx, base, 5);
  const uint32_t buf_len = eh::arg_u32(ctx, base, 6);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 7);
  broadcast_notification(0x00000009u, 1u);
  if (buf_va && buf_len) {
    if (def_va) {
      std::memcpy(eh::guest_ptr(base, buf_va), eh::guest_ptr(base, def_va), buf_len * 2u);
    } else {
      std::memset(eh::guest_ptr(base, buf_va), 0, buf_len * 2u);
    }
  }
  const uint32_t ret = finish_async(base, ov_va, eh::kErrorSuccess);
  broadcast_notification(0x00000009u, 0u);
  eh::ret_u32(ctx, ret);
}
EH_EXPORT(XamShowAchievementsUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowDirtyDiscErrorUI) {
  auto& k = eh::EhKernel::instance();
  const uint32_t tid = eh::current_thread().thread_id;
  std::fprintf(stderr, "[EH-FATAL] XamShowDirtyDiscErrorUI triggered! lr=0x%08X r3=0x%08X tid=0x%08X\n",
               static_cast<uint32_t>(ctx.lr), ctx.r3.u32, tid);
  std::fflush(stderr);
  k.note_stubbed_syscall("XamShowDirtyDiscErrorUI");
  k.telemetry().fatal_errors.fetch_add(1, std::memory_order_relaxed);
  while (!k.is_shutting_down()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  eh::ret_u32(ctx, eh::kErrorSuccess);
}
EH_EXPORT(XamShowFriendsUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowGameInviteUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowGamerCardUIForXUID) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowMarketplaceDownloadItemsUI) {
  const uint32_t hr_va = eh::arg_u32(ctx, base, 4);
  const uint32_t ov_va = eh::arg_u32(ctx, base, 5);
  if (hr_va) eh::g_st32(base, hr_va, 0u);
  eh::ret_u32(ctx, finish_async(base, ov_va, eh::kErrorSuccess));
}
EH_EXPORT(XamShowMarketplaceUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowNuiDeviceSelectorUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowNuiGuideUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowNuiMessageBoxUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowNuiSigninUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowNuiTroubleshooterUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowPlayersUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowCustomMessageComposeUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowCustomPlayerListUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowFriendRequestUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowMessageComposeUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowMessagesUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowPlayerReviewUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamShowQuickChatUI) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XNotifyPositionUI) { eh::ret_u32(ctx, 0u); }

EH_EXPORT(XamNuiCameraElevationGetAngle) { eh::ret_u32(ctx, eh::kErrorDeviceNotConnected); }
EH_EXPORT(XamNuiCameraElevationSetAngle) { eh::ret_u32(ctx, eh::kErrorDeviceNotConnected); }
EH_EXPORT(XamNuiCameraElevationStopMovement) { eh::ret_u32(ctx, eh::kErrorDeviceNotConnected); }
EH_EXPORT(XamNuiCameraRememberFloor) { eh::ret_u32(ctx, eh::kErrorDeviceNotConnected); }
EH_EXPORT(XamNuiCameraTiltGetStatus) { eh::ret_u32(ctx, eh::kErrorDeviceNotConnected); }
EH_EXPORT(XamNuiCameraTiltReportStatus) { eh::ret_u32(ctx, eh::kErrorDeviceNotConnected); }
EH_EXPORT(XamNuiCameraTiltSetCallback) { eh::ret_u32(ctx, eh::kErrorDeviceNotConnected); }
EH_EXPORT(XamNuiGetDeviceStatus) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(XamNuiIdentityGetSessionId) { eh::ret_u32(ctx, eh::kErrorDeviceNotConnected); }

EH_EXPORT(XamVoiceCreate) { eh::ret_u32(ctx, eh::kErrorDeviceNotConnected); }
EH_EXPORT(XamVoiceClose) { eh::ret_u32(ctx, eh::kErrorSuccess); }
EH_EXPORT(XamVoiceHeadsetPresent) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(XamVoiceIsActiveProcess) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(XamVoiceSubmitPacket) { eh::ret_u32(ctx, eh::kErrorSuccess); }

EH_EXPORT(XNetLogonGetTitleID) { eh::ret_u32(ctx, eh::EhKernel::instance().xex().title_id); }
EH_EXPORT(XNetLogonGetMachineID) {
  const uint32_t out_va = eh::arg_u32(ctx, base, 0);
  if (out_va) eh::g_st64(base, out_va, 0x45484D4143483031ull);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}

EH_EXPORT(NetDll_XNetStartup) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_XNetCleanup) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_XNetRandom) {
  const uint32_t buf_va = eh::arg_u32(ctx, base, 1);
  const uint32_t len = eh::arg_u32(ctx, base, 2);
  static std::atomic<uint32_t> rng{0x13579BDFu};
  for (uint32_t i = 0; i < len; ++i) {
    uint32_t cur = rng.load(std::memory_order_relaxed);
    uint32_t next = 0;
    do {
      next = cur;
      next ^= next << 13;
      next ^= next >> 17;
      next ^= next << 5;
    } while (!rng.compare_exchange_weak(cur, next, std::memory_order_relaxed));
    eh::g_st8(base, buf_va + i, static_cast<uint8_t>(next & 0xFFu));
  }
  eh::ret_u32(ctx, 0u);
}
EH_EXPORT(NetDll_XNetGetEthernetLinkStatus) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_XNetGetTitleXnAddr) { eh::ret_u32(ctx, 0x0002u); }
EH_EXPORT(NetDll_XNetGetConnectStatus) { eh::ret_u32(ctx, 2u); }
EH_EXPORT(NetDll_XNetCreateKey) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_XNetRegisterKey) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_XNetUnregisterKey) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_XNetConnect) { eh::ret_u32(ctx, 1u); }
EH_EXPORT(NetDll_XNetInAddrToString) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_XNetInAddrToXnAddr) { eh::ret_u32(ctx, 1u); }
EH_EXPORT(NetDll_XNetXnAddrToInAddr) { eh::ret_u32(ctx, 1u); }
EH_EXPORT(NetDll_XNetXnAddrToMachineId) { eh::ret_u32(ctx, 1u); }
EH_EXPORT(NetDll_XNetServerToInAddr) { eh::ret_u32(ctx, 1u); }
EH_EXPORT(NetDll_XNetUnregisterInAddr) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_XNetQosListen) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_XNetQosLookup) { eh::ret_u32(ctx, 1u); }
EH_EXPORT(NetDll_XNetQosRelease) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_XNetQosGetListenStats) { eh::ret_u32(ctx, 1u); }
EH_EXPORT(NetDll_XNetSetSystemLinkPort) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_XNetDnsLookup) {
  const uint32_t out_va = eh::arg_u32(ctx, base, 3);
  if (out_va) eh::g_st32(base, out_va, 0u);
  eh::ret_u32(ctx, 10051u);
}
EH_EXPORT(NetDll_XNetDnsRelease) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_XnpGetConfigStatus) { eh::ret_u32(ctx, 0u); }

namespace {
struct OfflineVirtualSocket {
  int32_t af = 2;
  int32_t type = 2;
  int32_t protocol = 17;
  uint16_t bound_port = 0;
  uint32_t bound_addr = 0x7F000001u;
  uint32_t snd_buf = 65536u;
  uint32_t rcv_buf = 65536u;
  bool nonblocking = false;
};
std::mutex g_vsock_mu;
std::unordered_map<uint32_t, OfflineVirtualSocket> g_vsocks;
uint32_t g_next_vsock_handle = 0x40000001u;
uint16_t g_next_ephemeral_port = 49152u;
thread_local uint32_t g_tls_wsa_last_error = 0u;
constexpr uint32_t kWsaEWouldBlock = 10035u;
constexpr uint32_t kWsaENetUnreach = 10051u;
constexpr uint32_t kWsaENotSock = 10038u;
constexpr uint32_t kWsaEInval = 10022u;
}

namespace eh {
void xam_net_reset_state() {
  std::lock_guard<std::mutex> lk(g_vsock_mu);
  g_vsocks.clear();
  g_next_vsock_handle = 0x40000001u;
  g_next_ephemeral_port = 49152u;
}
}

EH_EXPORT(NetDll_WSAStartup) {
  const uint16_t ver = static_cast<uint16_t>(eh::arg_u32(ctx, base, 1) & 0xFFFFu);
  const uint32_t wsa_va = eh::arg_u32(ctx, base, 2);
  if (wsa_va) {
    std::memset(eh::guest_ptr(base, wsa_va), 0, 400u);
    eh::g_st16(base, wsa_va + 0u, ver ? ver : 0x0202u);
    eh::g_st16(base, wsa_va + 2u, 0x0202u);
  }
  g_tls_wsa_last_error = 0u;
  eh::ret_u32(ctx, 0u);
}
EH_EXPORT(NetDll_WSACleanup) {
  g_tls_wsa_last_error = 0u;
  eh::ret_u32(ctx, 0u);
}
EH_EXPORT(NetDll_WSAGetLastError) { eh::ret_u32(ctx, g_tls_wsa_last_error); }
EH_EXPORT(NetDll_WSASetLastError) {
  g_tls_wsa_last_error = eh::arg_u32(ctx, base, 0);
  eh::ret_u32(ctx, 0u);
}
EH_EXPORT(NetDll_WSACreateEvent) { eh::ret_u32(ctx, 1u); }
EH_EXPORT(NetDll_WSACloseEvent) { eh::ret_u32(ctx, 1u); }
EH_EXPORT(NetDll_WSASetEvent) { eh::ret_u32(ctx, 1u); }
EH_EXPORT(NetDll_WSAResetEvent) { eh::ret_u32(ctx, 1u); }
EH_EXPORT(NetDll_WSAEventSelect) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_WSAWaitForMultipleEvents) { eh::ret_u32(ctx, 0x102u); }
EH_EXPORT(NetDll_WSAGetOverlappedResult) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_WSACancelOverlappedIO) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_WSARecv) {
  g_tls_wsa_last_error = kWsaEWouldBlock;
  eh::ret_u32(ctx, static_cast<uint32_t>(-1));
}
EH_EXPORT(NetDll_WSARecvFrom) {
  g_tls_wsa_last_error = kWsaEWouldBlock;
  eh::ret_u32(ctx, static_cast<uint32_t>(-1));
}
EH_EXPORT(NetDll_WSASend) {
  g_tls_wsa_last_error = kWsaENetUnreach;
  eh::ret_u32(ctx, static_cast<uint32_t>(-1));
}
EH_EXPORT(NetDll_WSASendTo) {
  g_tls_wsa_last_error = kWsaENetUnreach;
  eh::ret_u32(ctx, static_cast<uint32_t>(-1));
}
EH_EXPORT(NetDll___WSAFDIsSet) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(NetDll_socket) {
  const int32_t af = static_cast<int32_t>(eh::arg_u32(ctx, base, 1));
  const int32_t type = static_cast<int32_t>(eh::arg_u32(ctx, base, 2));
  const int32_t proto = static_cast<int32_t>(eh::arg_u32(ctx, base, 3));
  uint32_t handle = 0u;
  {
    std::lock_guard<std::mutex> lk(g_vsock_mu);
    if (g_vsocks.size() >= 64u) {
      g_tls_wsa_last_error = 10024u;
      eh::ret_u32(ctx, static_cast<uint32_t>(-1));
      return;
    }
    handle = g_next_vsock_handle++;
    if (g_next_vsock_handle >= 0x40010000u) g_next_vsock_handle = 0x40000001u;
    g_vsocks[handle] = OfflineVirtualSocket{af, type, proto, 0u, 0x7F000001u, 65536u, 65536u, false};
  }
  g_tls_wsa_last_error = 0u;
  eh::ret_u32(ctx, handle);
}
EH_EXPORT(NetDll_closesocket) {
  const uint32_t s = eh::arg_u32(ctx, base, 1);
  {
    std::lock_guard<std::mutex> lk(g_vsock_mu);
    g_vsocks.erase(s);
  }
  g_tls_wsa_last_error = 0u;
  eh::ret_u32(ctx, 0u);
}
EH_EXPORT(NetDll_bind) {
  const uint32_t s = eh::arg_u32(ctx, base, 1);
  const uint32_t name_va = eh::arg_u32(ctx, base, 2);
  const uint32_t namelen = eh::arg_u32(ctx, base, 3);
  if (!name_va || namelen < 8u) {
    g_tls_wsa_last_error = kWsaEInval;
    eh::ret_u32(ctx, static_cast<uint32_t>(-1));
    return;
  }
  std::lock_guard<std::mutex> lk(g_vsock_mu);
  auto it = g_vsocks.find(s);
  if (it == g_vsocks.end()) {
    g_tls_wsa_last_error = kWsaENotSock;
    eh::ret_u32(ctx, static_cast<uint32_t>(-1));
    return;
  }
  uint16_t port = eh::g_ld16(base, name_va + 2u);
  uint32_t addr = eh::g_ld32(base, name_va + 4u);
  if (port == 0u) {
    port = g_next_ephemeral_port++;
    if (g_next_ephemeral_port >= 65000u) g_next_ephemeral_port = 49152u;
  }
  it->second.bound_port = port;
  it->second.bound_addr = addr ? addr : 0x7F000001u;
  g_tls_wsa_last_error = 0u;
  eh::ret_u32(ctx, 0u);
}
EH_EXPORT(NetDll_listen) {
  const uint32_t s = eh::arg_u32(ctx, base, 1);
  std::lock_guard<std::mutex> lk(g_vsock_mu);
  if (g_vsocks.find(s) == g_vsocks.end()) {
    g_tls_wsa_last_error = kWsaENotSock;
    eh::ret_u32(ctx, static_cast<uint32_t>(-1));
    return;
  }
  g_tls_wsa_last_error = 0u;
  eh::ret_u32(ctx, 0u);
}
EH_EXPORT(NetDll_accept) {
  g_tls_wsa_last_error = kWsaEWouldBlock;
  eh::ret_u32(ctx, static_cast<uint32_t>(-1));
}
EH_EXPORT(NetDll_connect) {
  g_tls_wsa_last_error = kWsaENetUnreach;
  eh::ret_u32(ctx, static_cast<uint32_t>(-1));
}
EH_EXPORT(NetDll_shutdown) {
  g_tls_wsa_last_error = 0u;
  eh::ret_u32(ctx, 0u);
}
EH_EXPORT(NetDll_send) {
  g_tls_wsa_last_error = kWsaENetUnreach;
  eh::ret_u32(ctx, static_cast<uint32_t>(-1));
}
EH_EXPORT(NetDll_sendto) {
  g_tls_wsa_last_error = kWsaENetUnreach;
  eh::ret_u32(ctx, static_cast<uint32_t>(-1));
}
EH_EXPORT(NetDll_recv) {
  g_tls_wsa_last_error = kWsaEWouldBlock;
  eh::ret_u32(ctx, static_cast<uint32_t>(-1));
}
EH_EXPORT(NetDll_recvfrom) {
  g_tls_wsa_last_error = kWsaEWouldBlock;
  eh::ret_u32(ctx, static_cast<uint32_t>(-1));
}
EH_EXPORT(NetDll_select) {
  for (int ai = 2; ai <= 4; ++ai) {
    const uint32_t set_va = eh::arg_u32(ctx, base, ai);
    if (set_va) eh::g_st32(base, set_va, 0u);
  }
  g_tls_wsa_last_error = 0u;
  eh::ret_u32(ctx, 0u);
}
EH_EXPORT(NetDll_setsockopt) {
  const uint32_t s = eh::arg_u32(ctx, base, 1);
  const uint32_t optname = eh::arg_u32(ctx, base, 3);
  const uint32_t optval_va = eh::arg_u32(ctx, base, 4);
  const uint32_t optlen = eh::arg_u32(ctx, base, 5);
  std::lock_guard<std::mutex> lk(g_vsock_mu);
  auto it = g_vsocks.find(s);
  if (it != g_vsocks.end() && optval_va && optlen >= 4u) {
    const uint32_t v = eh::g_ld32(base, optval_va);
    if (optname == 0x1001u) it->second.snd_buf = v;
    else if (optname == 0x1002u) it->second.rcv_buf = v;
  }
  g_tls_wsa_last_error = 0u;
  eh::ret_u32(ctx, 0u);
}
EH_EXPORT(NetDll_getsockopt) {
  const uint32_t s = eh::arg_u32(ctx, base, 1);
  const uint32_t optname = eh::arg_u32(ctx, base, 3);
  const uint32_t optval_va = eh::arg_u32(ctx, base, 4);
  const uint32_t optlen_va = eh::arg_u32(ctx, base, 5);
  std::lock_guard<std::mutex> lk(g_vsock_mu);
  auto it = g_vsocks.find(s);
  if (optval_va && optlen_va) {
    const uint32_t cap = eh::g_ld32(base, optlen_va);
    if (cap >= 4u) {
      uint32_t out = 0u;
      if (optname == 0x1001u) out = (it != g_vsocks.end()) ? it->second.snd_buf : 65536u;
      else if (optname == 0x1002u) out = (it != g_vsocks.end()) ? it->second.rcv_buf : 65536u;
      else if (optname == 0x2003u) out = 1400u;
      eh::g_st32(base, optval_va, out);
      eh::g_st32(base, optlen_va, 4u);
    }
  }
  g_tls_wsa_last_error = 0u;
  eh::ret_u32(ctx, 0u);
}
EH_EXPORT(NetDll_getsockname) {
  const uint32_t s = eh::arg_u32(ctx, base, 1);
  const uint32_t name_va = eh::arg_u32(ctx, base, 2);
  const uint32_t namelen_va = eh::arg_u32(ctx, base, 3);
  if (!name_va || !namelen_va || eh::g_ld32(base, namelen_va) < 16u) {
    g_tls_wsa_last_error = kWsaEInval;
    eh::ret_u32(ctx, static_cast<uint32_t>(-1));
    return;
  }
  std::lock_guard<std::mutex> lk(g_vsock_mu);
  auto it = g_vsocks.find(s);
  if (it == g_vsocks.end()) {
    g_tls_wsa_last_error = kWsaENotSock;
    eh::ret_u32(ctx, static_cast<uint32_t>(-1));
    return;
  }
  std::memset(eh::guest_ptr(base, name_va), 0, 16u);
  eh::g_st16(base, name_va + 0u, 2u);
  eh::g_st16(base, name_va + 2u, it->second.bound_port);
  eh::g_st32(base, name_va + 4u, it->second.bound_addr);
  eh::g_st32(base, namelen_va, 16u);
  g_tls_wsa_last_error = 0u;
  eh::ret_u32(ctx, 0u);
}
EH_EXPORT(NetDll_getpeername) {
  g_tls_wsa_last_error = 10057u;
  eh::ret_u32(ctx, static_cast<uint32_t>(-1));
}
EH_EXPORT(NetDll_ioctlsocket) {
  const uint32_t s = eh::arg_u32(ctx, base, 1);
  const uint32_t cmd = eh::arg_u32(ctx, base, 2);
  const uint32_t argp = eh::arg_u32(ctx, base, 3);
  if (cmd == 0x4004667Fu && argp) {
    eh::g_st32(base, argp, 0u);
  } else if (cmd == 0x8004667Eu && argp) {
    std::lock_guard<std::mutex> lk(g_vsock_mu);
    auto it = g_vsocks.find(s);
    if (it != g_vsocks.end()) it->second.nonblocking = (eh::g_ld32(base, argp) != 0u);
  }
  g_tls_wsa_last_error = 0u;
  eh::ret_u32(ctx, 0u);
}
EH_EXPORT(NetDll_inet_addr) { eh::ret_u32(ctx, 0xFFFFFFFFu); }

EH_EXPORT(XamContentCreateDeviceEnumerator) {
  const uint32_t max_count = eh::arg_u32(ctx, base, 2);
  const uint32_t buf_sz_va = eh::arg_u32(ctx, base, 3);
  const uint32_t handle_va = eh::arg_u32(ctx, base, 4);
  if (!handle_va) {
    eh::ret_u32(ctx, eh::kErrorInvalidParameter);
    return;
  }
  if (buf_sz_va) eh::g_st32(base, buf_sz_va, 0x50u * max_count);
  auto obj = std::make_shared<eh::EhObject>();
  obj->type = eh::EhObjType::Enumerator;
  obj->enum_kind = 1;
  obj->enum_item_size = 0x50u;
  const uint32_t h = eh::EhKernel::instance().add_object(obj);
  eh::g_st32(base, handle_va, h);
  eh::ret_u32(ctx, eh::kErrorSuccess);
}
EH_EXPORT(XamNuiGetDeviceSerialNumber) { eh::ret_u32(ctx, eh::kErrorDeviceNotConnected); }
EH_EXPORT(XamUserGetCachedUserFlags) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(XamVoiceGetMicArrayAudioEx) { eh::ret_u32(ctx, eh::kErrorDeviceNotConnected); }
EH_EXPORT(XamVoiceGetMicArrayStatus) { eh::ret_u32(ctx, 0u); }
EH_EXPORT(XamVoiceGetMicArrayUnderrunStatus) { eh::ret_u32(ctx, 0u); }
